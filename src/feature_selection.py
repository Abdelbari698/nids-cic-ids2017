"""
Expérience : faut-il vraiment les 64 caractéristiques ?

Question : avec moins de caractéristiques, XGBoost garde-t-il le même niveau ?
Un modèle plus petit est plus rapide et plus facile à expliquer.

Deux méthodes de sélection, toutes deux calculées SANS le jeu de test :
  1. « top k » : les k caractéristiques les plus importantes pour le modèle
     XGBoost déjà entraîné (importance = gain moyen apporté par la variable).
  2. « décorrélé » : on parcourt les caractéristiques de la plus à la moins
     importante et on écarte celles corrélées à |r| >= 0,95 avec une
     caractéristique déjà gardée (corrélation mesurée sur le train).

Chaque sous-ensemble est entraîné avec EXACTEMENT les réglages de la variante
retenue (xgb_poids_equilibres) et évalué sur la VALIDATION avec
evaluate_model(). La référence à 64 caractéristiques est relue dans
reports/metrics/xgb_poids_equilibres_val.json (pas réentraînée).

Important : c'est une expérience d'analyse. Le modèle final et les résultats
du test ne changent pas (le test a déjà été utilisé une fois). Aucun modèle
n'est enregistré dans models/.

Utilisation :  python src\\feature_selection.py     (environ 20 à 30 min sur CPU)
Sorties : reports/metrics/selection_caracteristiques_val.csv
          reports/metrics/selection_caracteristiques.json (listes retenues)
          reports/figures/selection_caracteristiques.png
"""
import json
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score
from sklearn.utils.class_weight import compute_sample_weight
from xgboost import XGBClassifier

import config
from data_loader import load_processed
from evaluate import evaluate_model
from train import from_codes, to_codes

TOP_K = [10, 20, 30, 40]
CORR_LIMIT = 0.95
CORR_SAMPLE = 200_000
REFERENCE = "xgb_poids_equilibres"   # variante retenue, 64 caractéristiques


def importance_ranking(columns):
    """Caractéristiques triées de la plus à la moins importante (modèle enregistré)."""
    model = XGBClassifier()
    model.load_model(config.MODELS_DIR / "xgboost.json")
    imp = pd.Series(model.feature_importances_, index=columns)
    return imp.sort_values(ascending=False)


def decorrelated(X_train, ranking):
    """Garde une seule caractéristique par groupe très corrélé (la plus importante)."""
    sample = X_train.sample(n=min(CORR_SAMPLE, len(X_train)),
                            random_state=config.RANDOM_STATE)
    corr = sample.corr().abs().fillna(0)
    kept = []
    for col in ranking.index:
        if all(corr.loc[col, k] < CORR_LIMIT for k in kept):
            kept.append(col)
    return kept


def train_subset(name, cols, X_train, yc_train, weights, X_val, y_val, yc_val):
    """Entraîne XGBoost (mêmes réglages que train.py) sur un sous-ensemble."""
    print(f"\n--- {name} : {len(cols)} caractéristiques ---")
    model = XGBClassifier(
        n_estimators=500, learning_rate=0.1, max_depth=8, tree_method="hist",
        objective="multi:softprob", eval_metric="mlogloss",
        early_stopping_rounds=30, n_jobs=-1, random_state=config.RANDOM_STATE)
    t0 = time.time()
    model.fit(X_train[cols], yc_train, sample_weight=weights,
              eval_set=[(X_val[cols], yc_val)], verbose=False)
    fit_s = time.time() - t0
    y_pred = from_codes(model.predict(X_val[cols]))
    m = evaluate_model(name, "val", y_val, y_pred,
                       extra={"train_seconds": fit_s, "n_features": len(cols),
                              "best_iteration": int(model.best_iteration)})
    f1_bot = f1_score(y_val, y_pred, labels=["Bot"], average="macro", zero_division=0)
    return m, fit_s, f1_bot


def reference_f1_bot():
    """F1 de Bot de la référence, relu dans son rapport texte de validation."""
    txt = (config.METRICS_DIR / f"{REFERENCE}_val.txt").read_text(encoding="utf-8")
    line = next(l for l in txt.splitlines() if l.split()[:1] == ["Bot"])
    return float(line.split()[3])


def main():
    X_train, y_train = load_processed("train")
    X_val, y_val = load_processed("val")
    yc_train, yc_val = to_codes(y_train), to_codes(y_val)
    weights = compute_sample_weight("balanced", yc_train)

    ranking = importance_ranking(X_train.columns)
    subsets = {f"xgb_top{k}": list(ranking.index[:k]) for k in TOP_K}
    subsets["xgb_decorrele"] = decorrelated(X_train, ranking)
    print("Les 10 caractéristiques les plus importantes :")
    print(ranking.head(10).to_string(float_format=lambda v: f"{v:.3f}"))
    print(f"\nMéthode décorrélée : {len(subsets['xgb_decorrele'])} caractéristiques gardées "
          f"sur {X_train.shape[1]}")

    # Référence : la variante retenue, déjà évaluée (64 caractéristiques)
    ref = json.loads((config.METRICS_DIR / f"{REFERENCE}_val.json").read_text(encoding="utf-8"))
    rows = [{"variante": f"{REFERENCE} (référence)", "n_caracteristiques": X_train.shape[1],
             "f1_macro": ref["f1_macro"], "recall_macro": ref["recall_macro"],
             "FPR": ref["FPR"], "FNR": ref["FNR"], "f1_bot": reference_f1_bot(),
             "train_s": round(ref["train_seconds"])}]

    for name, cols in subsets.items():
        m, fit_s, f1_bot = train_subset(name, cols, X_train, yc_train, weights,
                                        X_val, y_val, yc_val)
        rows.append({"variante": name, "n_caracteristiques": len(cols),
                     "f1_macro": m["f1_macro"], "recall_macro": m["recall_macro"],
                     "FPR": m["FPR"], "FNR": m["FNR"], "f1_bot": f1_bot,
                     "train_s": round(fit_s)})

    table = pd.DataFrame(rows)
    table.to_csv(config.METRICS_DIR / "selection_caracteristiques_val.csv", index=False)
    (config.METRICS_DIR / "selection_caracteristiques.json").write_text(
        json.dumps({"classement_importance": ranking.round(5).to_dict(),
                    "sous_ensembles": subsets}, indent=2, ensure_ascii=False),
        encoding="utf-8")

    print("\n" + "=" * 75)
    print("SÉLECTION DE CARACTÉRISTIQUES (validation)")
    print("=" * 75)
    print(table.to_string(index=False, formatters={
        "f1_macro": "{:.4f}".format, "recall_macro": "{:.4f}".format, "f1_bot": "{:.4f}".format,
        "FPR": "{:.3%}".format, "FNR": "{:.3%}".format}))

    # Figure : F1 macro et temps d'entraînement selon le nombre de caractéristiques
    top = table[table["variante"].str.startswith("xgb_top")]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    x = list(top["n_caracteristiques"]) + [X_train.shape[1]]
    axes[0].plot(x, list(top["f1_macro"]) + [ref["f1_macro"]], marker="o",
                 label="top k (importance XGBoost)")
    dec = table[table["variante"] == "xgb_decorrele"].iloc[0]
    axes[0].scatter([dec["n_caracteristiques"]], [dec["f1_macro"]], color="#B5501E",
                    zorder=3, label="décorrélé (|r| < 0,95)")
    axes[0].set_ylabel("F1 macro (validation)")
    axes[1].plot(x, list(top["train_s"]) + [round(ref["train_seconds"])], marker="o")
    axes[1].scatter([dec["n_caracteristiques"]], [dec["train_s"]], color="#B5501E", zorder=3)
    axes[1].set_ylabel("Temps d'entraînement (s)")
    for ax in axes:
        ax.set_xlabel("Nombre de caractéristiques")
        ax.grid(alpha=0.3)
    axes[0].legend()
    fig.suptitle("XGBoost (poids équilibrés) : effet du nombre de caractéristiques")
    fig.tight_layout()
    path = config.FIGURES_DIR / "selection_caracteristiques.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"\nFigure : {path}")


if __name__ == "__main__":
    main()
