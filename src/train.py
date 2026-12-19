"""
Étape 4 : entraînement des modèles.

Utilisation (depuis le dossier code_source) :
    python src\\train.py rf        -> Random Forest
    python src\\train.py xgb       -> XGBoost
    python src\\train.py scaler    -> mise à l'échelle (ajustée sur le train) pour SVM et ANN
    python src\\train.py svm       -> SVM à noyau RBF (sous-échantillon, quelques minutes)
    python src\\train.py svm --lineaire
                                  -> ajoute le SVM linéaire sur tout le train
                                     (ATTENTION : environ 23 h sur notre machine)
    python src\\train.py ann       -> réseau de neurones (Keras)

Le SVM et l'ANN créent le scaler s'il n'existe pas encore : l'étape "scaler"
n'est donc pas obligatoire, elle permet seulement de la lancer à part.

Principe :
  - on entraîne sur TRAIN
  - on règle / choisit les variantes sur VALIDATION
  - le TEST n'est PAS utilisé ici : il est réservé à la comparaison finale
"""
import json
import sys
import time

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.utils.class_weight import compute_sample_weight
from xgboost import XGBClassifier

import config
from data_loader import load_processed
from evaluate import evaluate_model


# ------------------------------------------------------------------
# Outils communs
# ------------------------------------------------------------------
def save_feature_list(columns):
    """Enregistre la liste et l'ordre des caractéristiques (utile pour l'application)."""
    path = config.MODELS_DIR / "features.json"
    path.write_text(json.dumps(list(columns), indent=2), encoding="utf-8")


def plot_feature_importance(importances, columns, title, path, top=20):
    """Graphique des caractéristiques les plus utilisées par un modèle à arbres."""
    imp = pd.Series(importances, index=columns).nlargest(top)
    fig, ax = plt.subplots(figsize=(9, 7))
    imp.sort_values().plot.barh(ax=ax, color="#4C72B0")
    ax.set_xlabel("Importance relative")
    ax.set_title(title)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def summary_row(name, m, fit_s):
    return {"variante": name, "accuracy": m["accuracy"], "f1_macro": m["f1_macro"],
            "recall_macro": m["recall_macro"], "FPR": m["FPR"], "FNR": m["FNR"],
            "train_s": round(fit_s)}


def print_comparison(summary, prefix, best_name):
    print("=" * 75)
    print("COMPARAISON DES VARIANTES (validation)")
    print("=" * 75)
    table = pd.DataFrame(summary).set_index("variante")
    print(table.to_string(float_format=lambda v: f"{v:.4f}"))
    table.to_csv(config.METRICS_DIR / f"{prefix}_variantes_val.csv")
    print(f"\nVariante retenue (meilleur F1 macro) : {best_name}")


# ------------------------------------------------------------------
# Random Forest
# ------------------------------------------------------------------
def train_random_forest():
    print("Chargement des données...")
    X_train, y_train = load_processed("train")
    X_val, y_val = load_processed("val")
    print(f"  train : {X_train.shape}   validation : {X_val.shape}\n")
    save_feature_list(X_train.columns)

    # Deux variantes comparées sur la validation :
    #  - sans poids : chaque ligne compte autant (Normal domine)
    #  - poids équilibrés : les petites classes (Bot, WebAttack...) comptent plus
    variants = {
        "rf_sans_poids": None,
        "rf_poids_equilibres": "balanced_subsample",
    }

    summary = []
    best_name, best_model, best_f1 = None, None, -1.0
    for name, class_weight in variants.items():
        print(f"--- Entraînement de {name} (peut prendre plusieurs minutes) ---")
        model = RandomForestClassifier(
            n_estimators=100,        # 100 arbres
            min_samples_leaf=2,      # feuilles d'au moins 2 exemples (modèle moins lourd)
            class_weight=class_weight,
            n_jobs=-1,               # utilise tous les cœurs du processeur
            random_state=config.RANDOM_STATE,
        )
        t0 = time.time()
        model.fit(X_train, y_train)
        fit_s = time.time() - t0

        t0 = time.time()
        y_pred = model.predict(X_val)
        pred_s = time.time() - t0
        print(f"Entraînement : {fit_s:.0f} s   |   prédiction validation : {pred_s:.1f} s\n")

        m = evaluate_model(name, "val", y_val, y_pred,
                           extra={"train_seconds": fit_s, "predict_seconds": pred_s})
        summary.append(summary_row(name, m, fit_s))

        # On garde la meilleure variante (critère : F1 macro sur la validation)
        if m["f1_macro"] > best_f1:
            best_name, best_model, best_f1 = name, model, m["f1_macro"]
        else:
            del model

    print_comparison(summary, "rf", best_name)

    path = config.MODELS_DIR / "random_forest.joblib"
    joblib.dump(best_model, path, compress=3)
    print(f"Modèle enregistré : {path}  ({path.stat().st_size / 1e6:.0f} Mo)")
    (config.METRICS_DIR / "rf_choix.json").write_text(
        json.dumps({"variante_retenue": best_name, "f1_macro_val": best_f1}, indent=2),
        encoding="utf-8")

    fig_path = config.FIGURES_DIR / "rf_feature_importance.png"
    plot_feature_importance(best_model.feature_importances_, X_train.columns,
                            "Random Forest : 20 caractéristiques les plus importantes",
                            fig_path)
    print(f"Importance des caractéristiques : {fig_path}")


# ------------------------------------------------------------------
# XGBoost
# ------------------------------------------------------------------
def to_codes(y):
    """XGBoost veut des nombres : Normal -> 0, DoS -> 1, ... (ordre de CLASS_ORDER)."""
    unknown = set(np.unique(y)) - set(config.CLASS_ORDER)
    if unknown:
        raise ValueError(f"Classe(s) inconnue(s) rencontrée(s) : {sorted(unknown)}")
    return pd.Categorical(y, categories=config.CLASS_ORDER).codes


def from_codes(codes):
    """Inverse de to_codes : 0 -> Normal, 1 -> DoS, ..."""
    return np.asarray(config.CLASS_ORDER)[codes]


def train_xgboost():
    print("Chargement des données...")
    X_train, y_train = load_processed("train")
    X_val, y_val = load_processed("val")
    print(f"  train : {X_train.shape}   validation : {X_val.shape}\n")
    save_feature_list(X_train.columns)
    yc_train, yc_val = to_codes(y_train), to_codes(y_val)

    # Même logique que pour le Random Forest : sans poids / poids équilibrés
    variants = {
        "xgb_sans_poids": None,
        "xgb_poids_equilibres": compute_sample_weight("balanced", yc_train),
    }

    summary = []
    best_name, best_model, best_f1 = None, None, -1.0
    for name, sample_weight in variants.items():
        print(f"--- Entraînement de {name} (peut prendre plusieurs minutes) ---")
        model = XGBClassifier(
            n_estimators=500,           # nombre MAXIMUM de tours de boosting
            learning_rate=0.1,          # taille de chaque correction
            max_depth=8,                # profondeur maximale de chaque arbre
            tree_method="hist",         # méthode rapide pour les gros volumes
            objective="multi:softprob",
            eval_metric="mlogloss",
            early_stopping_rounds=30,   # arrêt si la validation ne s'améliore plus
            n_jobs=-1,
            random_state=config.RANDOM_STATE,
        )
        t0 = time.time()
        model.fit(X_train, yc_train, sample_weight=sample_weight,
                  eval_set=[(X_val, yc_val)], verbose=50)
        fit_s = time.time() - t0

        t0 = time.time()
        y_pred = from_codes(model.predict(X_val))
        pred_s = time.time() - t0
        print(f"Entraînement : {fit_s:.0f} s ({model.best_iteration + 1} tours retenus)"
              f"   |   prédiction validation : {pred_s:.1f} s\n")

        m = evaluate_model(name, "val", y_val, y_pred,
                           extra={"train_seconds": fit_s, "predict_seconds": pred_s,
                                  "best_iteration": int(model.best_iteration)})
        summary.append(summary_row(name, m, fit_s))

        if m["f1_macro"] > best_f1:
            best_name, best_model, best_f1 = name, model, m["f1_macro"]
        else:
            del model

    print_comparison(summary, "xgb", best_name)

    # Format natif XGBoost (plus fiable que joblib pour ce modèle)
    path = config.MODELS_DIR / "xgboost.json"
    best_model.save_model(path)
    print(f"Modèle enregistré : {path}  ({path.stat().st_size / 1e6:.0f} Mo)")
    (config.METRICS_DIR / "xgb_choix.json").write_text(
        json.dumps({"variante_retenue": best_name, "f1_macro_val": best_f1,
                    "best_iteration": int(best_model.best_iteration)}, indent=2),
        encoding="utf-8")

    fig_path = config.FIGURES_DIR / "xgb_feature_importance.png"
    plot_feature_importance(best_model.feature_importances_, X_train.columns,
                            "XGBoost : 20 caractéristiques les plus importantes",
                            fig_path)
    print(f"Importance des caractéristiques : {fig_path}")


# ------------------------------------------------------------------
# SVM
# ------------------------------------------------------------------
def capped_sample(X, y, caps, default_cap):
    """
    Sous-échantillon "plafonné" : au plus `cap` lignes par classe.
    Les petites classes sont gardées en entier, les grosses sont réduites.
    """
    rng = np.random.default_rng(config.RANDOM_STATE)
    keep = []
    for cls in config.CLASS_ORDER:
        idx = np.flatnonzero(y == cls)
        cap = caps.get(cls, default_cap)
        if len(idx) > cap:
            idx = rng.choice(idx, cap, replace=False)
        keep.append(idx)
    keep = np.sort(np.concatenate(keep))
    return X[keep], y[keep]


def train_scaler():
    """Ajuste le scaler sur le train seul (aucun modèle entraîné ici)."""
    import scaling

    X_train, _ = load_processed("train")
    scaling.fit_scaler(X_train)


def train_svm(with_linear=False):
    """
    with_linear=False : SVM à noyau RBF seul (la variante retenue).
    with_linear=True  : ajoute d'abord le SVM linéaire sur tout le train,
                        comme dans notre expérience d'origine (~23 h).
    """
    from sklearn.svm import SVC, LinearSVC
    import scaling

    print("Chargement des données...")
    X_train, y_train = load_processed("train")
    X_val, y_val = load_processed("val")
    print(f"  train : {X_train.shape}   validation : {X_val.shape}\n")
    save_feature_list(X_train.columns)

    # Mise à l'échelle : ajustée sur le train SEULEMENT (ou réutilisée)
    scaler = scaling.load_or_fit_scaler(X_train)
    Xs_train = scaling.transform(scaler, X_train)
    Xs_val = scaling.transform(scaler, X_val)
    del X_train, X_val

    summary = []
    best_name, best_model, best_f1 = None, None, -1.0

    # --- Variante 1 (facultative) : SVM linéaire sur TOUT le train --------
    # Frontières droites uniquement. Sur 1,5 M de lignes, il nous a pris
    # 82 559 s (~23 h) pour un F1 macro de 0,8161 : il n'est relancé que
    # si on le demande explicitement (option --lineaire).
    if with_linear:
        name = "svm_lineaire"
        print(f"--- Entraînement de {name} sur {len(y_train):,} lignes ---")
        model = LinearSVC(C=1.0, class_weight="balanced", max_iter=2000,
                          random_state=config.RANDOM_STATE)
        t0 = time.time()
        model.fit(Xs_train, y_train)
        fit_s = time.time() - t0
        t0 = time.time()
        y_pred = model.predict(Xs_val)
        pred_s = time.time() - t0
        print(f"Entraînement : {fit_s:.0f} s   |   prédiction validation : {pred_s:.1f} s\n")
        m = evaluate_model(name, "val", y_val, y_pred,
                           extra={"train_seconds": fit_s, "predict_seconds": pred_s,
                                  "train_rows": int(len(y_train))})
        summary.append(summary_row(name, m, fit_s))
        best_name, best_model, best_f1 = name, model, m["f1_macro"]
    else:
        print("SVM linéaire ignoré (ajouter --lineaire pour le relancer, ~23 h).\n")

    # --- Variante 2 : SVM à noyau RBF sur un SOUS-ÉCHANTILLON ------------
    # Frontières courbes (plus puissant), mais le temps de calcul explose
    # avec le nombre de lignes : impossible sur 1,5 M -> ~50 000 lignes.
    name = "svm_rbf"
    caps = {"Normal": 30_000}           # Normal plafonné à 30 000
    Xs_sub, y_sub = capped_sample(Xs_train, y_train, caps, default_cap=5_000)
    counts = pd.Series(y_sub).value_counts().reindex(config.CLASS_ORDER)
    print(f"--- Entraînement de {name} sur un sous-échantillon de {len(y_sub):,} lignes ---")
    print(counts.to_string(), "\n")
    model = SVC(kernel="rbf", C=10.0, gamma="scale",
                random_state=config.RANDOM_STATE)
    t0 = time.time()
    model.fit(Xs_sub, y_sub)
    fit_s = time.time() - t0
    print(f"Entraînement : {fit_s:.0f} s  ({model.n_support_.sum():,} vecteurs de support)")
    print("Prédiction sur la validation (peut prendre plusieurs minutes)...")
    t0 = time.time()
    y_pred = model.predict(Xs_val)
    pred_s = time.time() - t0
    print(f"Prédiction validation : {pred_s:.0f} s\n")
    m = evaluate_model(name, "val", y_val, y_pred,
                       extra={"train_seconds": fit_s, "predict_seconds": pred_s,
                              "train_rows": int(len(y_sub))})
    summary.append(summary_row(name, m, fit_s))
    if m["f1_macro"] > best_f1:
        best_name, best_model, best_f1 = name, model, m["f1_macro"]

    print_comparison(summary, "svm", best_name)

    path = config.MODELS_DIR / "svm.joblib"
    joblib.dump(best_model, path, compress=3)
    print(f"Modèle enregistré : {path}  ({path.stat().st_size / 1e6:.1f} Mo)")
    (config.METRICS_DIR / "svm_choix.json").write_text(
        json.dumps({"variante_retenue": best_name, "f1_macro_val": best_f1}, indent=2),
        encoding="utf-8")


# ------------------------------------------------------------------
# Réseau de neurones (ANN)
# ------------------------------------------------------------------
def build_ann(n_features, n_classes):
    """
    Réseau dense simple : 64 entrées -> 128 -> 64 -> 32 -> 7 sorties.
      - ReLU : activation standard des couches cachées
      - Dropout : éteint au hasard 20 % des neurones pendant l'apprentissage,
        ce qui limite le sur-apprentissage
      - softmax : transforme les 7 sorties en probabilités (somme = 1)
    """
    import keras
    from keras import layers

    model = keras.Sequential([
        keras.Input(shape=(n_features,)),
        layers.Dense(128, activation="relu"),
        layers.Dropout(0.2),
        layers.Dense(64, activation="relu"),
        layers.Dropout(0.2),
        layers.Dense(32, activation="relu"),
        layers.Dense(n_classes, activation="softmax"),
    ])
    model.compile(optimizer=keras.optimizers.Adam(learning_rate=1e-3),
                  loss="sparse_categorical_crossentropy",  # classes = codes 0..6
                  metrics=["accuracy"])
    return model


def plot_learning_curves(histories, path):
    """Courbes de perte (train / validation) de chaque variante, époque par époque."""
    fig, axes = plt.subplots(1, len(histories), figsize=(6 * len(histories), 4.5),
                             squeeze=False)
    for ax, (name, hist) in zip(axes[0], histories.items()):
        ax.plot(hist["loss"], label="train")
        ax.plot(hist["val_loss"], label="validation")
        ax.set_title(name)
        ax.set_xlabel("Époque")
        ax.set_ylabel("Perte (entropie croisée)")
        ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def train_ann():
    import keras
    import scaling

    # Graine fixe pour numpy, Python et TensorFlow (résultats reproductibles,
    # à de petites différences près dues aux calculs en parallèle sur CPU)
    keras.utils.set_random_seed(config.RANDOM_STATE)

    print("Chargement des données...")
    X_train, y_train = load_processed("train")
    X_val, y_val = load_processed("val")
    print(f"  train : {X_train.shape}   validation : {X_val.shape}\n")

    # Même scaler que pour le SVM : réutilisé s'il existe, sinon ajusté
    # sur le train (jamais sur la validation ni le test).
    scaler = scaling.load_or_fit_scaler(X_train)
    Xs_train = scaling.transform(scaler, X_train)
    Xs_val = scaling.transform(scaler, X_val)
    n_features = X_train.shape[1]
    del X_train, X_val
    yc_train, yc_val = to_codes(y_train), to_codes(y_val)

    # Poids "équilibrés" : n_lignes / (n_classes * n_lignes_de_la_classe)
    # -> Bot pèse environ 1 300 fois plus qu'une ligne Normal.
    counts = np.bincount(yc_train, minlength=len(config.CLASS_ORDER))
    balanced = {i: len(yc_train) / (len(counts) * c) for i, c in enumerate(counts)}
    # Poids "atténués" = racine carrée des poids équilibrés -> Bot pèse ~36 fois
    # une ligne Normal. Ajouté car, avec les poids équilibrés complets, le réseau
    # signale beaucoup trop de flux normaux comme Bot / WebAttack (précision ~0,04).
    softened = {i: float(np.sqrt(w)) for i, w in balanced.items()}
    variants = {"ann_sans_poids": None, "ann_poids_equilibres": balanced,
                "ann_poids_attenues": softened}

    summary, histories = [], {}
    best_name, best_model, best_f1 = None, None, -1.0
    for name, class_weight in variants.items():
        print(f"--- Entraînement de {name} (plusieurs minutes sur processeur) ---")
        keras.utils.set_random_seed(config.RANDOM_STATE)
        model = build_ann(n_features, len(config.CLASS_ORDER))
        # Arrêt anticipé : on s'arrête quand la perte de validation ne baisse
        # plus pendant 5 époques, et on revient aux meilleurs poids.
        stop = keras.callbacks.EarlyStopping(monitor="val_loss", patience=5,
                                             restore_best_weights=True)
        t0 = time.time()
        hist = model.fit(Xs_train, yc_train, validation_data=(Xs_val, yc_val),
                         epochs=50, batch_size=2048, class_weight=class_weight,
                         callbacks=[stop], verbose=2)
        fit_s = time.time() - t0
        n_epochs = len(hist.history["loss"])
        histories[name] = hist.history

        t0 = time.time()
        proba = model.predict(Xs_val, batch_size=8192, verbose=0)
        y_pred = from_codes(proba.argmax(axis=1))
        pred_s = time.time() - t0
        print(f"Entraînement : {fit_s:.0f} s ({n_epochs} époques)"
              f"   |   prédiction validation : {pred_s:.1f} s\n")

        m = evaluate_model(name, "val", y_val, y_pred,
                           extra={"train_seconds": fit_s, "predict_seconds": pred_s,
                                  "epochs": n_epochs})
        summary.append(summary_row(name, m, fit_s))

        if m["f1_macro"] > best_f1:
            best_name, best_model, best_f1 = name, model, m["f1_macro"]
        else:
            del model

    print_comparison(summary, "ann", best_name)

    path = config.MODELS_DIR / "ann.keras"
    best_model.save(path)
    print(f"Modèle enregistré : {path}  ({path.stat().st_size / 1e6:.2f} Mo)")
    (config.METRICS_DIR / "ann_choix.json").write_text(
        json.dumps({"variante_retenue": best_name, "f1_macro_val": best_f1}, indent=2),
        encoding="utf-8")

    fig_path = config.FIGURES_DIR / "ann_learning_curve.png"
    plot_learning_curves(histories, fig_path)
    print(f"Courbes d'apprentissage : {fig_path}")


MODELS = {"scaler": train_scaler, "rf": train_random_forest, "xgb": train_xgboost,
          "svm": train_svm, "ann": train_ann}

if __name__ == "__main__":
    args = sys.argv[1:]
    options = [a for a in args if a.startswith("--")]
    names = [a for a in args if not a.startswith("--")]
    if (len(names) != 1 or names[0] not in MODELS
            or any(o != "--lineaire" for o in options)
            or (options and names[0] != "svm")):
        print(f"Utilisation : python src\\train.py <étape> [--lineaire]\n"
              f"  étapes : {', '.join(MODELS)}  (--lineaire : seulement avec svm)")
        sys.exit(1)
    config.MODELS_DIR.mkdir(parents=True, exist_ok=True)
    config.METRICS_DIR.mkdir(parents=True, exist_ok=True)
    if names[0] == "svm":
        train_svm(with_linear="--lineaire" in options)
    else:
        MODELS[names[0]]()