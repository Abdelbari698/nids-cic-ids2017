"""
Prédiction : un seul point d'entrée pour les 4 modèles.

Utilisé par la comparaison finale (compare.py), l'application Streamlit
et les tests. Il cache les différences entre les modèles :
  - Random Forest et SVM renvoient du texte, XGBoost et l'ANN des codes 0..6
  - SVM et ANN ont besoin du scaler, RF et XGBoost non
  - l'ordre des 64 colonnes doit être celui de l'entraînement (features.json)

Il sait aussi nettoyer un CSV brut au format CIC-IDS2017 avec les MÊMES
règles que preprocessing.py (espaces dans les noms, NaN, inf, négatifs).
"""
import json

import joblib
import numpy as np
import pandas as pd

import config

# Nom court -> fichier du modèle retenu
MODEL_FILES = {
    "rf": "random_forest.joblib",
    "xgb": "xgboost.json",
    "svm": "svm.joblib",
    "ann": "ann.keras",
}
MODEL_LABELS = {
    "rf": "Random Forest",
    "xgb": "XGBoost",
    "svm": "SVM (RBF)",
    "ann": "Réseau de neurones (ANN)",
}
NEEDS_SCALER = {"svm", "ann"}
DECISION_PATH = config.MODELS_DIR / "decision.json"

_cache = {}  # modèles déjà chargés (évite de relire les fichiers à chaque appel)


# ------------------------------------------------------------------
# Chargement
# ------------------------------------------------------------------
def load_features():
    """Liste ordonnée des 64 caractéristiques vues à l'entraînement."""
    path = config.MODELS_DIR / "features.json"
    return json.loads(path.read_text(encoding="utf-8"))


def available_models():
    """Modèles dont le fichier existe dans models/."""
    return [n for n, f in MODEL_FILES.items() if (config.MODELS_DIR / f).exists()]


def load_model(name):
    if name in _cache:
        return _cache[name]
    if name not in MODEL_FILES:
        raise ValueError(f"Modèle inconnu : {name} (choix : {', '.join(MODEL_FILES)})")
    path = config.MODELS_DIR / MODEL_FILES[name]
    if not path.exists():
        raise FileNotFoundError(f"{path} introuvable : entraîne d'abord ce modèle")

    if name == "xgb":
        from xgboost import XGBClassifier
        model = XGBClassifier()
        model.load_model(path)
    elif name == "ann":
        import keras
        model = keras.models.load_model(path)
    else:
        model = joblib.load(path)

    scaler = None
    if name in NEEDS_SCALER:
        import scaling  # le scaler enregistré fait référence à ce module
        scaler = scaling.load_scaler()
    _cache[name] = (model, scaler)
    return _cache[name]


def load_decision():
    """Seuils de décision choisis sur la validation (fichier écrit par threshold.py)."""
    if DECISION_PATH.exists():
        return json.loads(DECISION_PATH.read_text(encoding="utf-8"))
    return {}


# ------------------------------------------------------------------
# Prédiction
# ------------------------------------------------------------------
def _prepare(name, X, scaler):
    """Remet les colonnes dans l'ordre d'entraînement et applique le scaler si besoin."""
    X = X[load_features()].astype(np.float32)
    if scaler is not None:
        import scaling
        return scaling.transform(scaler, X)
    return X


def predict_proba(name, X):
    """
    Probabilités (n_lignes x 7), colonnes dans l'ordre de config.CLASS_ORDER.
    Renvoie None pour le SVM (entraîné sans estimation de probabilités).
    """
    if name == "svm":
        return None
    model, scaler = load_model(name)
    Xp = _prepare(name, X, scaler)
    if name == "ann":
        return model.predict(Xp, batch_size=8192, verbose=0)
    if name == "xgb":
        return model.predict_proba(Xp)
    # Random Forest : ses colonnes sont dans l'ordre alphabétique des classes
    proba = model.predict_proba(Xp)
    order = [list(model.classes_).index(c) for c in config.CLASS_ORDER]
    return proba[:, order]


def apply_threshold(proba, threshold):
    """
    Règle anti-fausses alertes :
      P(attaque) = 1 - P(Normal)
      - si P(attaque) >= seuil : la classe est l'attaque la plus probable
      - sinon                  : Normal
    Un seuil élevé = moins d'alertes (moins de faux positifs),
    mais davantage d'attaques manquées (faux négatifs).
    """
    p_attack = 1.0 - proba[:, 0]               # colonne 0 = Normal
    best_attack = proba[:, 1:].argmax(axis=1) + 1
    codes = np.where(p_attack >= threshold, best_attack, 0)
    return np.asarray(config.CLASS_ORDER)[codes]


def predict(name, X, threshold=None):
    """
    Prédit la classe (texte) de chaque ligne de X.
    Renvoie (classes, confiance) ; confiance = probabilité de la classe prédite,
    ou None pour le SVM. Si un seuil est donné, la règle apply_threshold est utilisée,
    sinon la classe la plus probable (argmax).
    """
    proba = predict_proba(name, X)
    if proba is None:  # SVM : prédiction directe, sans probabilité
        model, scaler = load_model(name)
        return np.asarray(model.predict(_prepare(name, X, scaler))).astype(str), None

    if threshold is None:
        classes = np.asarray(config.CLASS_ORDER)[proba.argmax(axis=1)]
    else:
        classes = apply_threshold(proba, threshold)
    idx = pd.Categorical(classes, categories=config.CLASS_ORDER).codes
    confidence = proba[np.arange(len(proba)), idx]
    return classes, confidence


# ------------------------------------------------------------------
# Nettoyage d'un CSV brut (même règles que preprocessing.py)
# ------------------------------------------------------------------
def clean_input(df):
    """
    Prépare un tableau au format CIC-IDS2017 pour la prédiction.
    Renvoie (X, kept, report) :
      X      : les 64 caractéristiques des lignes valides
      kept   : index (dans df) des lignes gardées
      report : nombre de lignes retirées par motif
    Lève ValueError avec un message clair si des colonnes manquent.
    """
    df = df.copy()
    df.columns = df.columns.astype(str).str.strip()   # " Label" -> "Label"
    features = load_features()

    missing = [c for c in features if c not in df.columns]
    if missing:
        raise ValueError(
            f"{len(missing)} colonne(s) obligatoire(s) absente(s) du fichier, par exemple : "
            f"{', '.join(missing[:5])}. Le fichier doit être au format CIC-IDS2017 "
            f"(CICFlowMeter) avec les {len(features)} caractéristiques de models/features.json.")

    # Valeurs non numériques -> NaN, puis float32 comme à l'entraînement
    X = df[features].apply(pd.to_numeric, errors="coerce").astype(np.float32)
    report = {"lignes_recues": len(df)}

    invalid = X.isna().any(axis=1) | np.isinf(X).any(axis=1)
    report["retirees_nan_inf"] = int(invalid.sum())

    check_cols = [c for c in features if c not in config.NEGATIVE_ALLOWED]
    negative = (X[check_cols] < 0).any(axis=1) & ~invalid
    report["retirees_negatifs"] = int(negative.sum())

    keep = ~(invalid | negative)
    X = X.loc[keep]
    report["lignes_analysees"] = len(X)
    return X, X.index, report


def true_classes(df, kept):
    """Vraie classe (7 classes) si le fichier contient la colonne Label, sinon None."""
    cols = {c.strip(): c for c in df.columns.astype(str)}
    if config.LABEL not in cols:
        return None
    labels = (df.loc[kept, cols[config.LABEL]].astype(str)
              .str.replace(r"[^\x00-\x7F]+", "-", regex=True).str.strip())
    # Étiquettes d'origine ("DoS Hulk"...) regroupées ; celles déjà regroupées
    # ("DoS", "Bot"...) gardées telles quelles ; NaN si étiquette exclue/inconnue
    grouped = labels.map(config.CLASS_MAPPING)
    already = labels.where(labels.isin(config.CLASS_ORDER))
    return grouped.fillna(already).to_numpy()
