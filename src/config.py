"""
Configuration centrale du projet.
Tous les chemins et toutes les décisions de prétraitement sont définis ici,
pour être réutilisés par les autres scripts (et faciles à justifier).
"""
from pathlib import Path

# ------------------------------------------------------------------
# Chemins
# ------------------------------------------------------------------
# Racine du projet = dossier parent de src/
ROOT_DIR = Path(__file__).resolve().parent.parent

DATA_RAW_DIR = ROOT_DIR / "data" / "raw"
DATA_PROCESSED_DIR = ROOT_DIR / "data" / "processed"

MODELS_DIR = ROOT_DIR / "models"
REPORTS_DIR = ROOT_DIR / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"

# Graine aléatoire fixe : rend les résultats reproductibles
RANDOM_STATE = 42

# ------------------------------------------------------------------
# Colonnes
# ------------------------------------------------------------------
LABEL = "Label"    # étiquette d'origine du dataset (15 valeurs)
TARGET = "target"  # notre étiquette regroupée (7 classes)

# Décision B : -1 dans ces colonnes = "valeur non observée" -> on garde
NEGATIVE_ALLOWED = ["Init_Win_bytes_forward", "Init_Win_bytes_backward"]

# Décisions C et G : colonnes retirées
DROP_COLUMNS = [
    # 8 colonnes constantes (une seule valeur dans tout le dataset)
    "Bwd PSH Flags", "Bwd URG Flags",
    "Fwd Avg Bytes/Bulk", "Fwd Avg Packets/Bulk", "Fwd Avg Bulk Rate",
    "Bwd Avg Bytes/Bulk", "Bwd Avg Packets/Bulk", "Bwd Avg Bulk Rate",
    # 5 colonnes strictement identiques à une autre colonne
    "Subflow Fwd Packets",    # == Total Fwd Packets
    "Subflow Bwd Packets",    # == Total Backward Packets
    "SYN Flag Count",         # == Fwd PSH Flags
    "CWE Flag Count",         # == Fwd URG Flags
    "Fwd Header Length.1",    # == Fwd Header Length
    # Port de destination : permettrait au modèle de "tricher"
    "Destination Port",
]

# ------------------------------------------------------------------
# Classes
# ------------------------------------------------------------------
# Décision F : trop peu d'exemples pour un apprentissage supervisé fiable
EXCLUDED_LABELS = ["Infiltration", "Heartbleed"]

# Décision E : regroupement des 13 étiquettes restantes en 7 classes
CLASS_MAPPING = {
    "BENIGN": "Normal",
    "DoS Hulk": "DoS",
    "DoS GoldenEye": "DoS",
    "DoS slowloris": "DoS",
    "DoS Slowhttptest": "DoS",
    "DDoS": "DDoS",
    "PortScan": "PortScan",
    "FTP-Patator": "BruteForce",
    "SSH-Patator": "BruteForce",
    "Web Attack - Brute Force": "WebAttack",
    "Web Attack - XSS": "WebAttack",
    "Web Attack - Sql Injection": "WebAttack",
    "Bot": "Bot",
}

# ------------------------------------------------------------------
# Découpage (décision H) : 70 % train / 15 % validation / 15 % test
# ------------------------------------------------------------------
VAL_SIZE = 0.15
TEST_SIZE = 0.15

# Ordre d'affichage des classes (Normal en premier) et classe "trafic normal"
CLASS_ORDER = ["Normal", "DoS", "DDoS", "PortScan", "BruteForce", "WebAttack", "Bot"]
NORMAL_CLASS = "Normal"

# Dossier des métriques (fichiers JSON / TXT pour le rapport)
METRICS_DIR = REPORTS_DIR / "metrics"

# ------------------------------------------------------------------
# Application
# ------------------------------------------------------------------
APP_DIR = ROOT_DIR / "app"
ALERTS_DB = APP_DIR / "alerts.db"             # historique des alertes (SQLite)
DEMO_DIR = ROOT_DIR / "data" / "demo"         # petits CSV de démonstration

# Gravité de chaque type d'attaque (affichage des alertes)
SEVERITY = {
    "DoS": "élevée", "DDoS": "élevée", "BruteForce": "élevée",
    "WebAttack": "élevée", "Bot": "élevée", "PortScan": "moyenne",
}