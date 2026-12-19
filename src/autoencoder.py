"""
Extension : détection d'ANOMALIES avec un autoencodeur (attaques inconnues).

Idée (pour le rapport) :
  Les 4 modèles précédents sont SUPERVISÉS : ils ne reconnaissent que les
  attaques vues à l'entraînement. Un autoencodeur apprend seulement à
  "recopier" le trafic NORMAL en le faisant passer par un goulot de 8 neurones.
  Il recopie bien ce qui ressemble au normal, mal le reste :
      erreur de reconstruction élevée  ->  flux anormal  ->  alerte
  Il peut donc signaler des attaques qu'il n'a jamais vues.

Protocole :
  - entraînement sur les flux Normal du TRAIN uniquement (scaler existant réutilisé)
  - seuil fixé à l'avance : 99e percentile de l'erreur des flux Normal de la
    VALIDATION (environ 1 % de fausses alertes visé)
  - évaluation sur le TEST (FPR, taux de détection par classe) et sur les
    attaques jamais utilisées par aucun modèle : Infiltration et Heartbleed
    (exclues du prétraitement, relues ici dans les CSV bruts avec le même nettoyage)
  - comparaison : ce que XGBoost (modèle final) fait de ces attaques inconnues

Utilisation :  python src\\autoencoder.py
Sorties : models/autoencoder.keras, reports/metrics/autoencoder_resultats.json,
          reports/metrics/autoencoder_detection.csv, reports/figures/autoencoder_erreurs.png
"""
import json
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import config
import predict
import scaling
from data_loader import load_processed, load_raw

PERCENTILE = 99.0   # seuil = 99e percentile de l'erreur sur le Normal de validation
MODEL_PATH = config.MODELS_DIR / "autoencoder.keras"


def build_autoencoder(n_features):
    """64 -> 32 -> 16 -> 8 (goulot) -> 16 -> 32 -> 64."""
    import keras
    from keras import layers

    model = keras.Sequential([
        keras.Input(shape=(n_features,)),
        layers.Dense(32, activation="relu"),
        layers.Dense(16, activation="relu"),
        layers.Dense(8, activation="relu"),      # résumé compressé du flux
        layers.Dense(16, activation="relu"),
        layers.Dense(32, activation="relu"),
        layers.Dense(n_features, activation="linear"),  # reconstruction
    ])
    model.compile(optimizer=keras.optimizers.Adam(learning_rate=1e-3), loss="mse")
    return model


def reconstruction_error(model, Xs):
    """Erreur quadratique moyenne entre le flux et sa reconstruction."""
    rec = model.predict(Xs, batch_size=8192, verbose=0)
    return np.mean((Xs - rec) ** 2, axis=1)


def load_unknown_attacks():
    """Infiltration et Heartbleed, relues dans les CSV bruts, même nettoyage que l'application."""
    df = pd.concat([load_raw(verbose=False, pattern="Wednesday*.csv"),
                    load_raw(verbose=False, pattern="Thursday-WorkingHours-Afternoon*.csv")],
                   ignore_index=True)
    df = df[df[config.LABEL].isin(config.EXCLUDED_LABELS)].reset_index(drop=True)
    print("Attaques inconnues dans les CSV bruts :",
          df[config.LABEL].value_counts().to_dict())
    X, kept, report = predict.clean_input(df)
    labels = df.loc[kept, config.LABEL].to_numpy()
    # Doublons retirés (comme au prétraitement)
    dup = pd.concat([X, pd.Series(labels, index=X.index, name="lab")], axis=1).duplicated()
    print(f"  nettoyage : {report}, doublons retirés : {int(dup.sum())}")
    return X.loc[~dup.to_numpy()], labels[~dup.to_numpy()]


def detection_table(errors, labels, threshold):
    """Part des flux de chaque classe au-dessus du seuil (= signalés)."""
    t = pd.DataFrame({"classe": labels, "alerte": errors > threshold})
    out = t.groupby("classe")["alerte"].agg(["size", "sum", "mean"])
    out.columns = ["flux", "signales", "taux_signales"]
    return out


def main():
    import keras
    keras.utils.set_random_seed(config.RANDOM_STATE)
    scaler = scaling.load_scaler()

    print("Chargement des données...")
    X_train, y_train = load_processed("train")
    X_val, y_val = load_processed("val")
    Xs_train_normal = scaling.transform(scaler, X_train[y_train == config.NORMAL_CLASS])
    del X_train, y_train
    Xs_val = scaling.transform(scaler, X_val)
    val_normal = y_val == config.NORMAL_CLASS
    print(f"  Normal train : {len(Xs_train_normal):,}   validation : {len(Xs_val):,}\n")

    # --- Entraînement : le modèle apprend à recopier le trafic normal ----------
    model = build_autoencoder(Xs_train_normal.shape[1])
    stop = keras.callbacks.EarlyStopping(monitor="val_loss", patience=3,
                                         restore_best_weights=True)
    t0 = time.time()
    hist = model.fit(Xs_train_normal, Xs_train_normal,
                     validation_data=(Xs_val[val_normal], Xs_val[val_normal]),
                     epochs=30, batch_size=2048, callbacks=[stop], verbose=2)
    fit_s = time.time() - t0
    del Xs_train_normal
    model.save(MODEL_PATH)
    print(f"Entraînement : {fit_s:.0f} s ({len(hist.history['loss'])} époques) -> {MODEL_PATH}\n")

    # --- Seuil choisi sur la VALIDATION (Normal uniquement) --------------------
    err_val = reconstruction_error(model, Xs_val)
    threshold = float(np.percentile(err_val[val_normal], PERCENTILE))
    print(f"Seuil = {PERCENTILE}e percentile de l'erreur Normal (validation) : {threshold:.5f}")
    print("Taux de flux signalés par classe (VALIDATION) :")
    print(detection_table(err_val, y_val, threshold).to_string(), "\n")
    del Xs_val

    # --- Évaluation sur le TEST ------------------------------------------------
    X_test, y_test = load_processed("test")
    err_test = reconstruction_error(model, scaling.transform(scaler, X_test))
    det_test = detection_table(err_test, y_test, threshold)
    test_normal = y_test == config.NORMAL_CLASS
    fpr = float(np.mean(err_test[test_normal] > threshold))
    detect = float(np.mean(err_test[~test_normal] > threshold))
    print("Taux de flux signalés par classe (TEST) :")
    print(det_test.to_string())
    print(f"TEST : FPR = {fpr:.3%}   taux de détection des attaques connues = {detect:.2%}\n")

    # --- Attaques INCONNUES : autoencodeur vs XGBoost -------------------------
    X_unk, y_unk = load_unknown_attacks()
    err_unk = reconstruction_error(model, scaling.transform(scaler, X_unk))
    det_unk = detection_table(err_unk, y_unk, threshold)
    xgb_threshold = predict.load_decision().get("xgb")
    xgb_pred, _ = predict.predict("xgb", X_unk, threshold=xgb_threshold)
    xgb_alert = pd.DataFrame({"classe": y_unk, "alerte": xgb_pred != config.NORMAL_CLASS})
    det_unk["xgb_signales"] = xgb_alert.groupby("classe")["alerte"].sum()
    det_unk["xgb_taux"] = xgb_alert.groupby("classe")["alerte"].mean()
    xgb_classes = (pd.DataFrame({"classe": y_unk, "xgb": xgb_pred})
                   .groupby("classe")["xgb"].value_counts().to_dict())
    print("Attaques INCONNUES (jamais vues par aucun modèle) :")
    print(det_unk.to_string())
    print("Classes données par XGBoost à ces flux :", xgb_classes, "\n")

    # --- Sauvegardes -----------------------------------------------------------
    table = pd.concat([det_test.assign(jeu="test"), det_unk.assign(jeu="inconnues")])
    table.to_csv(config.METRICS_DIR / "autoencoder_detection.csv")
    results = {
        "percentile_seuil": PERCENTILE, "seuil": threshold,
        "train_seconds": fit_s, "epochs": len(hist.history["loss"]),
        "test_FPR": fpr, "test_taux_detection_attaques": detect,
        "test_fausses_alertes": int(np.sum(err_test[test_normal] > threshold)),
        "inconnues": {k: {"flux": int(v["flux"]), "ae_signales": int(v["signales"]),
                          "xgb_signales": int(v["xgb_signales"])}
                      for k, v in det_unk.iterrows()},
        "xgb_classes_inconnues": {f"{a} -> {b}": int(n) for (a, b), n in xgb_classes.items()},
    }
    path = config.METRICS_DIR / "autoencoder_resultats.json"
    path.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Résultats : {path}")

    # Figure : distribution des erreurs (échelle log)
    fig, ax = plt.subplots(figsize=(10, 5))
    bins = np.logspace(np.log10(max(err_test.min(), 1e-6)),
                       np.log10(max(err_test.max(), err_unk.max())), 80)
    ax.hist(err_test[test_normal], bins=bins, alpha=0.6, density=True, label="Normal (test)")
    ax.hist(err_test[~test_normal], bins=bins, alpha=0.6, density=True,
            label="Attaques connues (test)")
    ax.hist(err_unk, bins=bins, alpha=0.8, density=True,
            label="Infiltration + Heartbleed (inconnues)")
    ax.axvline(threshold, color="black", linestyle="--", label=f"seuil ({PERCENTILE}e pct)")
    ax.set_xscale("log")
    ax.set_xlabel("Erreur de reconstruction (échelle log)")
    ax.set_ylabel("Densité")
    ax.set_title("Autoencodeur : erreur de reconstruction")
    ax.legend()
    fig.tight_layout()
    fig_path = config.FIGURES_DIR / "autoencoder_erreurs.png"
    fig.savefig(fig_path, dpi=150)
    plt.close(fig)
    print(f"Figure : {fig_path}")


if __name__ == "__main__":
    main()
