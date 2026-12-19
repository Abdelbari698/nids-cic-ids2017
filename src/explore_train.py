"""
Analyse exploratoire des données NETTOYÉES (après preprocessing.py).

explore.py regarde les CSV bruts pour trouver les problèmes de qualité.
Ce script-ci regarde les données telles que les modèles les voient, pour
comprendre ce qui distingue le trafic normal des attaques.

Il travaille sur le TRAIN uniquement : regarder la validation ou le test
pour « comprendre les données » serait déjà une petite fuite d'information.

Utilisation :  python src\\explore_train.py
Sorties :
  reports/eda_resume_par_classe.csv      médianes de quelques caractéristiques par classe
  reports/eda_paires_correlees.csv       paires de caractéristiques très corrélées (|r| >= 0,95)
  reports/figures/eda_boites_par_classe.png
  reports/figures/eda_correlations.png
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import config
from data_loader import load_processed

# Quelques caractéristiques faciles à expliquer à l'oral
KEY_FEATURES = [
    "Flow Duration",            # durée du flux (microsecondes)
    "Total Fwd Packets",        # paquets envoyés par le client
    "Total Backward Packets",   # paquets renvoyés par le serveur
    "Flow Bytes/s",             # débit du flux
    "Packet Length Mean",       # taille moyenne des paquets
    "Init_Win_bytes_forward",   # fenêtre TCP initiale du client (-1 = non observée)
]
CORR_SAMPLE = 200_000   # la corrélation sur 1,5 M de lignes n'apporte rien de plus
CORR_LIMIT = 0.95


def section(title):
    print("\n" + "=" * 70)
    print(title)
    print("=" * 70)


def main():
    config.FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    X, y = load_processed("train")
    y = pd.Series(y, name="classe")

    # 1) Vue d'ensemble
    section("1. VUE D'ENSEMBLE (TRAIN)")
    print(f"{len(X):,} flux, {X.shape[1]} caractéristiques, toutes numériques : "
          f"{all(pd.api.types.is_numeric_dtype(t) for t in X.dtypes)}")
    counts = y.value_counts().reindex(config.CLASS_ORDER)
    print((pd.DataFrame({"flux": counts, "%": (counts / len(y) * 100).round(3)})
           .to_string()))
    zero_share = (X == 0).mean().sort_values(ascending=False)
    print(f"\nCaractéristiques nulles dans plus de 90 % des flux : "
          f"{int((zero_share > 0.9).sum())} sur {X.shape[1]}")

    # 2) Médianes par classe : ce qui « ressemble » à chaque attaque
    section("2. MÉDIANES PAR CLASSE")
    summary = (X[KEY_FEATURES].assign(classe=y.values)
               .groupby("classe").median().reindex(config.CLASS_ORDER))
    print(summary.to_string(float_format=lambda v: f"{v:,.0f}"))
    summary.to_csv(config.REPORTS_DIR / "eda_resume_par_classe.csv")

    # Boîtes à moustaches (échelle log) : écarts d'ordres de grandeur entre classes
    fig, axes = plt.subplots(2, 3, figsize=(15, 8.5))
    for ax, col in zip(axes.ravel(), KEY_FEATURES):
        data = [np.log10(1 + X.loc[(y == c).values, col].clip(lower=0))
                for c in config.CLASS_ORDER]
        ax.boxplot(data, showfliers=False)
        ax.set_xticks(range(1, len(config.CLASS_ORDER) + 1),
                      config.CLASS_ORDER, rotation=35)
        ax.set_title(col)
        ax.set_ylabel("log10(1 + valeur)")
        ax.grid(axis="y", alpha=0.3)
    fig.suptitle("Train : distribution de 6 caractéristiques par classe "
                 "(sans valeurs extrêmes)")
    fig.tight_layout()
    path = config.FIGURES_DIR / "eda_boites_par_classe.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"\nFigure : {path}")

    # 3) Corrélations entre caractéristiques
    section("3. CORRÉLATIONS ENTRE CARACTÉRISTIQUES")
    sample = X.sample(n=min(CORR_SAMPLE, len(X)), random_state=config.RANDOM_STATE)
    corr = sample.corr()   # Pearson ; NaN si une colonne est constante dans l'échantillon
    upper = corr.where(np.triu(np.ones(corr.shape, dtype=bool), k=1))
    pairs = (upper.stack().rename("r").reset_index()
             .rename(columns={"level_0": "caracteristique_1", "level_1": "caracteristique_2"}))
    strong = pairs[pairs["r"].abs() >= CORR_LIMIT].sort_values("r", key=abs, ascending=False)
    strong.to_csv(config.REPORTS_DIR / "eda_paires_correlees.csv", index=False)
    involved = pd.unique(strong[["caracteristique_1", "caracteristique_2"]].values.ravel())
    print(f"Échantillon de {len(sample):,} flux du train.")
    print(f"{len(strong)} paires avec |r| >= {CORR_LIMIT}, impliquant "
          f"{len(involved)} caractéristiques sur {X.shape[1]}.")
    print(strong.head(10).to_string(index=False, float_format=lambda v: f"{v:.3f}"))

    fig, ax = plt.subplots(figsize=(13, 11))
    im = ax.imshow(corr.fillna(0).values, cmap="RdBu_r", vmin=-1, vmax=1)
    ax.set_xticks(range(len(corr)), corr.columns, rotation=90, fontsize=6)
    ax.set_yticks(range(len(corr)), corr.columns, fontsize=6)
    fig.colorbar(im, ax=ax, shrink=0.8, label="corrélation de Pearson")
    ax.set_title(f"Train : corrélations entre les {X.shape[1]} caractéristiques "
                 f"({len(sample):,} flux)")
    fig.tight_layout()
    path = config.FIGURES_DIR / "eda_correlations.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"\nFigure : {path}")
    print("\nAnalyse exploratoire terminée.")


if __name__ == "__main__":
    main()
