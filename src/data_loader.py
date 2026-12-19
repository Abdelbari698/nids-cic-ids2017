"""
Chargement des 8 fichiers CSV bruts de CIC-IDS2017.

Rôle unique de ce fichier : lire les données et les remettre en forme
(noms de colonnes, étiquettes, type float32). Aucun nettoyage ici.
"""
import numpy as np
import pandas as pd

import config


def load_raw(verbose=True, pattern="*.csv"):
    """Lit les CSV de data/raw (tous par défaut, ou ceux qui correspondent à
    `pattern`) et renvoie un seul tableau (DataFrame)."""
    files = sorted(config.DATA_RAW_DIR.rglob(pattern))
    if not files:
        raise FileNotFoundError(f"Aucun fichier CSV trouvé dans {config.DATA_RAW_DIR}")

    frames = []
    for f in files:
        # cp1252 = encodage Windows d'origine (caractère spécial des Web Attack)
        df = pd.read_csv(f, encoding="cp1252", encoding_errors="replace",
                         low_memory=False)
        df.columns = df.columns.str.strip()  # " Label" -> "Label"

        # float32 au lieu de int64/float64 : divise la mémoire par deux.
        # La précision reste largement suffisante pour l'apprentissage.
        feature_cols = [c for c in df.columns if c != config.LABEL]
        df = df.astype({c: np.float32 for c in feature_cols})

        frames.append(df)
        if verbose:
            print(f"  lu : {f.name:<62} {len(df):>10,} lignes")

    data = pd.concat(frames, ignore_index=True)

    # Étiquette : espaces retirés, caractère spécial remplacé par "-"
    data[config.LABEL] = (data[config.LABEL].astype(str)
                          .str.replace(r"[^\x00-\x7F]+", "-", regex=True)
                          .str.strip())
    return data


def load_processed(split):
    """
    Lit une partie prétraitée (split = "train", "val" ou "test").
    Renvoie X (tableau des 64 caractéristiques) et y (classes, en texte).
    """
    path = config.DATA_PROCESSED_DIR / f"{split}.parquet"
    if not path.exists():
        raise FileNotFoundError(f"{path} introuvable : lance d'abord preprocessing.py")
    X = pd.read_parquet(path)
    y = X.pop(config.TARGET).astype(str).to_numpy()
    return X, y