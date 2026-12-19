"""
Fabrique les fichiers de démonstration de l'application (data/demo/).

  demo_flux.csv     : ~500 flux tirés du jeu de TEST (jamais vus à l'entraînement),
                      toutes les classes représentées, colonne Label = vraie classe.
                      3 lignes abîmées (NaN / inf / négatif) sont ajoutées exprès
                      pour montrer que l'application les ignore proprement.
  demo_invalide.csv : le même fichier sans 3 colonnes obligatoires
                      (l'application doit afficher un message d'erreur clair).

Utilisation :  python src\\make_demo.py
"""
import numpy as np
import pandas as pd

import config

PER_CLASS = {"Normal": 300}   # nombre de flux par classe dans la démo
DEFAULT = 30


def main():
    test = pd.read_parquet(config.DATA_PROCESSED_DIR / "test.parquet")
    rng = np.random.default_rng(config.RANDOM_STATE)
    parts = []
    for cls in config.CLASS_ORDER:
        idx = np.flatnonzero(test[config.TARGET].to_numpy() == cls)
        n = min(PER_CLASS.get(cls, DEFAULT), len(idx))
        parts.append(test.iloc[rng.choice(idx, n, replace=False)])
    demo = pd.concat(parts).sample(frac=1, random_state=config.RANDOM_STATE)
    demo = demo.rename(columns={config.TARGET: config.LABEL}).reset_index(drop=True)

    # 3 lignes abîmées volontairement (copies de flux normaux)
    bad = demo[demo[config.LABEL] == "Normal"].head(3).copy()
    bad.iloc[0, bad.columns.get_loc("Flow Bytes/s")] = np.nan
    bad.iloc[1, bad.columns.get_loc("Flow Packets/s")] = np.inf
    bad.iloc[2, bad.columns.get_loc("Flow Duration")] = -1
    demo = pd.concat([demo, bad], ignore_index=True)

    config.DEMO_DIR.mkdir(parents=True, exist_ok=True)
    path = config.DEMO_DIR / "demo_flux.csv"
    demo.to_csv(path, index=False)
    print(f"{path} : {len(demo)} lignes")
    print(demo[config.LABEL].value_counts().to_string())

    invalid = demo.drop(columns=["Flow Duration", "Flow Bytes/s", "Flow IAT Mean"])
    path = config.DEMO_DIR / "demo_invalide.csv"
    invalid.to_csv(path, index=False)
    print(f"{path} : {invalid.shape[1]} colonnes (3 colonnes obligatoires retirées)")


if __name__ == "__main__":
    main()
