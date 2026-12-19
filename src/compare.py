"""
Comparaison finale des 4 modèles sur le jeu de TEST.

Le test n'a jamais servi à entraîner ni à régler quoi que ce soit :
c'est l'estimation honnête des performances. Ce script ne doit être lancé
qu'UNE fois, quand tous les choix sont faits (variantes, seuils).
Pour éviter de le relancer par erreur, il refuse si le résultat existe déjà
(option --force pour forcer).

Pour chaque modèle :
  - "brut"  : classe la plus probable (comme sur la validation)
  - "seuil" : règle anti-fausses alertes de threshold.py (si un seuil existe)

Utilisation :  python src\\compare.py            (python src\\compare.py --figure : graphique seul)
Sorties : reports/metrics/comparaison_test.csv, reports/metrics/<modèle>_test.json/.txt,
          reports/figures/cm_<modèle>_test.png, reports/figures/comparaison_test.png
"""
import json
import sys
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

import config
import predict
from data_loader import load_processed
from evaluate import evaluate_model

RESULT_PATH = config.METRICS_DIR / "comparaison_test.csv"
PREFIX = {"rf": "rf", "xgb": "xgb", "svm": "svm", "ann": "ann"}


def train_seconds(name):
    """Temps d'entraînement de la variante retenue (lu dans les fichiers de validation)."""
    choix = json.loads((config.METRICS_DIR / f"{name}_choix.json").read_text(encoding="utf-8"))
    variante = choix["variante_retenue"]
    m = json.loads((config.METRICS_DIR / f"{variante}_val.json").read_text(encoding="utf-8"))
    return variante, m.get("train_seconds"), m.get("train_rows")


SHORT = {"Random Forest": "RF", "XGBoost": "XGBoost", "SVM (RBF)": "SVM RBF",
         "Réseau de neurones (ANN)": "ANN"}


def main():
    # --figure : redessine seulement le graphique à partir du CSV déjà enregistré
    # (aucune nouvelle prédiction sur le test)
    if "--figure" in sys.argv:
        plot_comparison(pd.read_csv(RESULT_PATH))
        return
    if RESULT_PATH.exists() and "--force" not in sys.argv:
        print(f"{RESULT_PATH} existe déjà : le test a déjà été utilisé.\n"
              "Relancer revient à « regarder le test » plusieurs fois. "
              "Ajoute --force seulement si c'est vraiment voulu.")
        sys.exit(1)

    X_test, y_test = load_processed("test")
    print(f"Jeu de test : {X_test.shape[0]:,} lignes\n")
    decision = predict.load_decision()

    rows = []
    for name in predict.available_models():
        variante, fit_s, n_rows = train_seconds(name)
        print(f"===== {predict.MODEL_LABELS[name]} ({variante}) =====")
        predict.load_model(name)  # chargement hors chronomètre

        t0 = time.time()
        proba = predict.predict_proba(name, X_test)
        if proba is None:
            y_pred, _ = predict.predict(name, X_test)
        else:
            y_pred = pd.Categorical.from_codes(proba.argmax(axis=1),
                                               config.CLASS_ORDER).astype(str).to_numpy()
        pred_s = time.time() - t0

        versions = [("brut", y_pred)]
        if proba is not None and name in decision:
            versions.append(("seuil", predict.apply_threshold(proba, decision[name])))

        for version, yp in versions:
            label = f"{name}_{version}"
            m = evaluate_model(label, "test", y_test, yp,
                               extra={"predict_seconds": pred_s})
            rows.append({
                "modele": predict.MODEL_LABELS[name], "version": version,
                "seuil": decision.get(name) if version == "seuil" else None,
                "variante": variante,
                "accuracy": m["accuracy"], "precision_macro": m["precision_macro"],
                "recall_macro": m["recall_macro"], "f1_macro": m["f1_macro"],
                "f1_weighted": m["f1_weighted"],
                "FPR": m["FPR"], "FNR": m["FNR"],
                "fausses_alertes": m["binary_FP"], "attaques_manquees": m["binary_FN"],
                "train_s": round(fit_s) if fit_s else None,
                "lignes_train": n_rows,
                "predict_s": round(pred_s, 1),
                "us_par_flux": round(pred_s / len(X_test) * 1e6, 2),
            })

    table = pd.DataFrame(rows)
    table.to_csv(RESULT_PATH, index=False)
    pd.set_option("display.width", 160)
    print("=" * 100)
    print("COMPARAISON FINALE (TEST)")
    print("=" * 100)
    print(table[["modele", "version", "seuil", "accuracy", "f1_macro", "recall_macro",
                 "FPR", "FNR", "fausses_alertes", "attaques_manquees", "train_s",
                 "predict_s"]].to_string(index=False, formatters={
        "accuracy": "{:.4f}".format, "f1_macro": "{:.4f}".format,
        "recall_macro": "{:.4f}".format, "FPR": "{:.4%}".format, "FNR": "{:.4%}".format}))
    print(f"\nTableau enregistré : {RESULT_PATH}")

    plot_comparison(table)


def plot_comparison(table):
    """4 graphiques : F1 macro, FPR, FNR, temps de prédiction."""
    t = table.copy()
    t["nom"] = (t["modele"].map(SHORT).fillna(t["modele"])
                + t["version"].map({"brut": "", "seuil": "\n+ seuil"}))
    fig, axes = plt.subplots(2, 2, figsize=(14, 9))
    panels = [
        ("f1_macro", "F1 macro (plus haut = mieux)", 1, None),
        ("FPR", "FPR : fausses alertes, en % (plus bas = mieux)", 100, None),
        ("FNR", "FNR : attaques manquées, en % (plus bas = mieux)", 100, None),
        ("predict_s", "Temps de prédiction du test, en s (plus bas = mieux)", 1, None),
    ]
    for ax, (col, title, factor, _) in zip(axes.flat, panels):
        values = t[col] * factor
        bars = ax.bar(t["nom"], values, color="#4C72B0")
        ax.bar_label(bars, fmt="%.4f" if col == "f1_macro" else "%.3f", fontsize=8)
        ax.set_title(title)
        ax.tick_params(axis="x", labelsize=9)
        if col == "f1_macro":
            ax.set_ylim(max(0, values.min() - 0.05), 1)
    fig.suptitle("Comparaison des modèles sur le jeu de TEST")
    fig.tight_layout()
    path = config.FIGURES_DIR / "comparaison_test.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"Figure : {path}")


if __name__ == "__main__":
    main()
