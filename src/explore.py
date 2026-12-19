"""
Étape 2 : exploration du dataset CIC-IDS2017 (MachineLearningCSV).

Ce script LIT les 8 fichiers CSV et affiche un diagnostic de qualité.
Il ne modifie AUCUN fichier dans data/raw.
Il enregistre :
  - reports/label_distribution.csv          (nombre de lignes par classe)
  - reports/figures/class_distribution.png  (graphique pour le rapport)
"""
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")  # crée les images sans ouvrir de fenêtre
import matplotlib.pyplot as plt

import config

LABEL = "Label"
config.FIGURES_DIR.mkdir(parents=True, exist_ok=True)


def section(title):
    """Affiche un titre de section bien visible."""
    print("\n" + "=" * 70)
    print(title)
    print("=" * 70)


# ------------------------------------------------------------------
# 1) Chargement des 8 fichiers
# ------------------------------------------------------------------
section("1. FICHIERS")
files = sorted(config.DATA_RAW_DIR.rglob("*.csv"))
frames = []
for f in files:
    # cp1252 = encodage Windows d'origine des fichiers. Certaines étiquettes
    # (Web Attack) contiennent un caractère spécial qui ferait échouer l'UTF-8.
    df = pd.read_csv(f, encoding="cp1252", encoding_errors="replace",
                     low_memory=False)
    df.columns = df.columns.str.strip()  # " Label" -> "Label"
    df["source_file"] = f.name           # on garde la trace du fichier d'origine
    print(f"{f.name:<62} {len(df):>10,} lignes  {df.shape[1] - 1} colonnes")
    frames.append(df)

reference = list(frames[0].columns)
print("\nMêmes colonnes dans les 8 fichiers :",
      all(list(d.columns) == reference for d in frames))

data = pd.concat(frames, ignore_index=True)
del frames  # libère la mémoire

# Étiquette : on retire les espaces et on remplace le caractère spécial par "-"
data[LABEL] = (data[LABEL].astype(str)
               .str.replace(r"[^\x00-\x7F]+", "-", regex=True)
               .str.strip())

feature_cols = [c for c in data.columns if c not in (LABEL, "source_file")]

# ------------------------------------------------------------------
# 2) Dimensions et types
# ------------------------------------------------------------------
section("2. DIMENSIONS ET TYPES")
print(f"Lignes totales        : {len(data):,}")
print(f"Caractéristiques      : {len(feature_cols)} (+ la colonne '{LABEL}')")
print(f"Mémoire utilisée      : {data.memory_usage(deep=True).sum() / 1e9:.2f} Go")
print("\nTypes des caractéristiques :")
print(data[feature_cols].dtypes.value_counts().to_string())
non_numeric = [c for c in feature_cols
               if not pd.api.types.is_numeric_dtype(data[c])]
print("\nCaractéristiques non numériques :", non_numeric or "aucune")

# ------------------------------------------------------------------
# 3) Répartition des classes
# ------------------------------------------------------------------
section("3. RÉPARTITION DES CLASSES")
counts = data[LABEL].value_counts()
dist = pd.DataFrame({"lignes": counts,
                     "pourcentage": (counts / len(data) * 100).round(4)})
print(dist.to_string())
dist.to_csv(config.REPORTS_DIR / "label_distribution.csv")

print("\nClasses présentes dans chaque fichier :")
for name, group in data.groupby("source_file"):
    print(f"- {name}")
    for lab, n in group[LABEL].value_counts().items():
        print(f"      {lab:<32} {n:>10,}")

# ------------------------------------------------------------------
# 4) Valeurs manquantes et infinies
# ------------------------------------------------------------------
section("4. VALEURS MANQUANTES (NaN) ET INFINIES (inf)")
numeric = data[feature_cols].select_dtypes(include="number")

nan_counts = numeric.isna().sum()
print("Colonnes avec des NaN :")
print(nan_counts[nan_counts > 0].to_string() if nan_counts.any() else "  aucune")

inf_mask = numeric.apply(np.isinf)
inf_counts = inf_mask.sum()
print("\nColonnes avec des valeurs infinies :")
print(inf_counts[inf_counts > 0].to_string() if inf_counts.any() else "  aucune")

bad_rows = numeric.isna().any(axis=1) | inf_mask.any(axis=1)
print(f"\nLignes concernées (NaN ou inf) : {bad_rows.sum():,}")
if bad_rows.any():
    print("Répartition de ces lignes par classe :")
    print(data.loc[bad_rows, LABEL].value_counts().to_string())
del inf_mask

# ------------------------------------------------------------------
# 5) Colonnes problématiques
# ------------------------------------------------------------------
section("5. COLONNES PROBLÉMATIQUES")
nunique = numeric.nunique()
constant = nunique[nunique <= 1].index.tolist()
print(f"Colonnes constantes (une seule valeur) : {len(constant)}")
for c in constant:
    print("  -", c)

# Colonnes en double : on calcule une "empreinte" de chaque colonne,
# puis on vérifie exactement celles qui ont la même empreinte.
by_hash = {}
for c in numeric.columns:
    if c in constant:
        continue
    h = pd.util.hash_pandas_object(numeric[c], index=False).sum()
    by_hash.setdefault(h, []).append(c)
print("\nColonnes strictement identiques entre elles :")
found = False
for cols in by_hash.values():
    if len(cols) > 1:
        same = [c for c in cols[1:] if numeric[cols[0]].equals(numeric[c])]
        if same:
            found = True
            print("  -", " == ".join([cols[0]] + same))
if not found:
    print("  aucune")

neg = (numeric < 0).sum()
print("\nColonnes contenant des valeurs négatives (nombre de lignes) :")
print(neg[neg > 0].to_string() if neg.any() else "  aucune")

# ------------------------------------------------------------------
# 6) Doublons
# ------------------------------------------------------------------
section("6. DOUBLONS")
dup_full = data.duplicated(subset=feature_cols + [LABEL])
dup_feat = data.duplicated(subset=feature_cols)
print(f"Lignes en double (caractéristiques + étiquette) : {dup_full.sum():,} "
      f"({dup_full.mean() * 100:.2f} %)")
print(f"Lignes dont les caractéristiques existent déjà avec une AUTRE étiquette : "
      f"{(dup_feat & ~dup_full).sum():,}")
print("\nDoublons par classe :")
print(data.loc[dup_full, LABEL].value_counts().to_string())
print("\nRépartition des classes APRÈS suppression des doublons :")
print(data.loc[~dup_full, LABEL].value_counts().to_string())

# ------------------------------------------------------------------
# 7) Graphique de la répartition des classes
# ------------------------------------------------------------------
section("7. GRAPHIQUE")
fig, ax = plt.subplots(figsize=(10, 6))
counts.sort_values().plot.barh(ax=ax, color="#4C72B0")
ax.set_xscale("log")  # échelle log : sinon les petites classes sont invisibles
ax.set_xlabel("Nombre de lignes (échelle logarithmique)")
ax.set_title("CIC-IDS2017 : répartition des classes (données brutes)")
fig.tight_layout()
out = config.FIGURES_DIR / "class_distribution.png"
fig.savefig(out, dpi=150)
print("Graphique enregistré :", out)
print("\nExploration terminée.")