"""
Étape 0 : vérifie que l'environnement est prêt.
- Les bibliothèques s'importent correctement.
- La machine a assez de mémoire.
- Les fichiers CSV du dataset sont présents.
"""
import sys
import importlib

import config

# 1) Version de Python
print("=" * 60)
print(f"Python : {sys.version.split()[0]}")

# 2) Bibliothèques : on essaie de les importer une par une
print("-" * 60)
libs = ["pandas", "numpy", "pyarrow", "sklearn", "xgboost", "imblearn",
        "tensorflow", "joblib", "matplotlib", "seaborn", "plotly",
        "streamlit", "psutil"]
all_ok = True
for name in libs:
    try:
        module = importlib.import_module(name)
        print(f"[OK]     {name:<12} {getattr(module, '__version__', '?')}")
    except ImportError as e:
        all_ok = False
        print(f"[ERREUR] {name:<12} -> {e}")

# 3) Mémoire de la machine
print("-" * 60)
import psutil
ram = psutil.virtual_memory()
print(f"RAM totale     : {ram.total / 1e9:.1f} Go")
print(f"RAM disponible : {ram.available / 1e9:.1f} Go")

# 4) Fichiers du dataset (recherche dans data/raw et ses sous-dossiers)
print("-" * 60)
csv_files = sorted(config.DATA_RAW_DIR.rglob("*.csv"))
print(f"Fichiers CSV trouvés dans data/raw : {len(csv_files)}")
for f in csv_files:
    print(f"  {f.name:<62} {f.stat().st_size / 1e6:8.1f} Mo")

# 5) Bilan
print("=" * 60)
if all_ok and len(csv_files) == 8:
    print("Environnement prêt : toutes les bibliothèques et les 8 CSV sont présents.")
else:
    if not all_ok:
        print("Problème : au moins une bibliothèque ne s'importe pas.")
    if len(csv_files) != 8:
        print(f"Problème : 8 CSV attendus, {len(csv_files)} trouvés.")