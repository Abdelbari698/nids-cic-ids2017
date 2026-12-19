"""
Étape 3 : nettoyage des données et découpage train / validation / test.

Entrée  : data/raw/*.csv
Sorties : data/processed/train.parquet, val.parquet, test.parquet
          reports/preprocessing_report.txt (trace de chaque étape, pour le rapport)

Ordre des opérations (décisions A à H validées à l'étape 2) :
  0. Exclusion d'Infiltration et Heartbleed
  A. Lignes avec NaN / inf
  B. Lignes avec valeurs négatives impossibles
  C+G. Colonnes inutiles + Destination Port
  E. Regroupement des étiquettes en 7 classes
  D. Doublons puis lignes ambiguës (AVANT le découpage -> pas de fuite)
  H. Découpage stratifié 70 / 15 / 15

Remarque : pas de normalisation ici. Elle sera faite à l'étape 4,
ajustée sur le train uniquement, pour les modèles qui en ont besoin.
"""
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

import config
from data_loader import load_raw

# ------------------------------------------------------------------
# Petit journal : tout ce qui est affiché est aussi écrit dans un fichier
# ------------------------------------------------------------------
_log_lines = []


def log(message=""):
    print(message)
    _log_lines.append(str(message))


def keep_rows(df, mask_keep, description):
    """Garde les lignes où mask_keep est vrai et affiche combien ont été retirées."""
    removed = int((~mask_keep).sum())
    df = df.loc[mask_keep].reset_index(drop=True)
    log(f"{description:<52} -{removed:>9,}   reste {len(df):>10,}")
    return df


# ------------------------------------------------------------------
# Nettoyage
# ------------------------------------------------------------------
def clean(df):
    L = config.LABEL
    log(f"{'Départ':<52} {'':>10}   reste {len(df):>10,}")

    # 0. Classes trop rares (décision F)
    df = keep_rows(df, ~df[L].isin(config.EXCLUDED_LABELS),
                   "0. Exclusion Infiltration + Heartbleed")

    # A. NaN et valeurs infinies
    values = df.drop(columns=L)
    invalid = values.isna().any(axis=1) | np.isinf(values).any(axis=1)
    del values
    df = keep_rows(df, ~invalid, "A. Lignes avec NaN ou inf")

    # B. Valeurs négatives impossibles (sauf Init_Win_bytes où -1 est normal)
    check_cols = [c for c in df.columns
                  if c != L and c not in config.NEGATIVE_ALLOWED]
    negative = (df[check_cols] < 0).any(axis=1)
    df = keep_rows(df, ~negative, "B. Lignes avec valeurs négatives impossibles")

    # C + G. Colonnes inutiles et Destination Port
    df = df.drop(columns=config.DROP_COLUMNS)
    log(f"C. {len(config.DROP_COLUMNS)} colonnes supprimées -> "
        f"{df.shape[1] - 1} caractéristiques conservées")

    # E. Regroupement des étiquettes
    df[config.TARGET] = df[L].map(config.CLASS_MAPPING)
    unknown = df[config.TARGET].isna()
    if unknown.any():
        raise ValueError(f"Étiquettes non prévues dans CLASS_MAPPING : "
                         f"{df.loc[unknown, L].unique()}")
    df = df.drop(columns=L)
    log("E. Étiquettes regroupées en "
        f"{df[config.TARGET].nunique()} classes")

    # D1. Doublons exacts (caractéristiques + classe)
    #     Fait APRÈS la suppression des colonnes : ce sont les colonnes
    #     que le modèle verra réellement qui comptent.
    df = keep_rows(df, ~df.duplicated(), "D1. Doublons")

    # D2. Lignes ambiguës : mêmes caractéristiques mais classes différentes.
    #     Après D1, tout doublon restant sur les caractéristiques a forcément
    #     une classe différente -> on retire toutes les versions.
    features = [c for c in df.columns if c != config.TARGET]
    ambiguous = df.duplicated(subset=features, keep=False)
    df = keep_rows(df, ~ambiguous, "D2. Lignes ambiguës (classes contradictoires)")
    return df


# ------------------------------------------------------------------
# Découpage
# ------------------------------------------------------------------
def split(df):
    """Découpage stratifié : chaque partie garde les mêmes proportions de classes."""
    y = df[config.TARGET]
    temp_size = config.VAL_SIZE + config.TEST_SIZE  # 0.30
    train, temp = train_test_split(df, test_size=temp_size, stratify=y,
                                   random_state=config.RANDOM_STATE)
    # On coupe les 30 % restants en deux moitiés : validation et test
    test_share = config.TEST_SIZE / temp_size        # 0.5
    val, test = train_test_split(temp, test_size=test_share,
                                 stratify=temp[config.TARGET],
                                 random_state=config.RANDOM_STATE)
    return (train.reset_index(drop=True),
            val.reset_index(drop=True),
            test.reset_index(drop=True))


def main():
    config.DATA_PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    config.REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    log("=" * 75)
    log("CHARGEMENT")
    log("=" * 75)
    df = load_raw()
    log(f"Mémoire après chargement (float32) : "
        f"{df.memory_usage(deep=True).sum() / 1e9:.2f} Go")

    log("\n" + "=" * 75)
    log("NETTOYAGE")
    log("=" * 75)
    df = clean(df)

    log("\n" + "=" * 75)
    log("DÉCOUPAGE 70 / 15 / 15 (stratifié)")
    log("=" * 75)
    train, val, test = split(df)
    del df

    # Tableau récapitulatif des classes dans chaque partie
    summary = pd.DataFrame({
        "train": train[config.TARGET].value_counts(),
        "val": val[config.TARGET].value_counts(),
        "test": test[config.TARGET].value_counts(),
    }).fillna(0).astype(int)
    summary.loc["TOTAL"] = summary.sum()
    summary["% du total"] = (summary.sum(axis=1)
                             / summary.loc["TOTAL"].sum() * 100).round(3)
    log(summary.to_string())

    # Sauvegarde au format parquet (rapide à relire, garde les types)
    for name, part in [("train", train), ("val", val), ("test", test)]:
        path = config.DATA_PROCESSED_DIR / f"{name}.parquet"
        part.to_parquet(path, index=False)
        log(f"Enregistré : {path}  ({len(part):,} lignes)")

    features = [c for c in train.columns if c != config.TARGET]
    log(f"\nCaractéristiques utilisées ({len(features)}) :")
    for c in features:
        log(f"  - {c}")

    report = config.REPORTS_DIR / "preprocessing_report.txt"
    report.write_text("\n".join(_log_lines), encoding="utf-8")
    print(f"\nRapport écrit : {report}")
    print("Prétraitement terminé.")


if __name__ == "__main__":
    main()