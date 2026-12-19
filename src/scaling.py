"""
Mise à l'échelle des caractéristiques (pour le SVM et le réseau de neurones).

Pourquoi ?
  Le SVM et l'ANN calculent des distances / des sommes pondérées.
  Sans mise à l'échelle, une colonne comme "Flow Bytes/s" (jusqu'à des
  milliards) écraserait complètement une colonne comme "FIN Flag Count" (0 ou 1).
  Les modèles à arbres (Random Forest, XGBoost) n'en ont PAS besoin.

Deux opérations, dans cet ordre :
  1. log signé : sign(x) * log(1 + |x|)
     -> compresse les très grandes valeurs ; garde -1 (Init_Win_bytes) négatif
  2. StandardScaler : chaque colonne aura une moyenne 0 et un écart-type 1

RÈGLE ANTI-FUITE : le scaler est ajusté (fit) UNIQUEMENT sur le train,
puis simplement appliqué (transform) sur validation, test et application.
"""
import joblib
import numpy as np
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler

import config

SCALER_PATH = config.MODELS_DIR / "scaler.joblib"


def signed_log(X):
    X = np.asarray(X, dtype=np.float64)
    return np.sign(X) * np.log1p(np.abs(X))


def build_scaler():
    return make_pipeline(
        FunctionTransformer(signed_log, feature_names_out="one-to-one"),
        StandardScaler(),
    )


def fit_scaler(X_train):
    """Ajuste le scaler sur le TRAIN uniquement et l'enregistre."""
    scaler = build_scaler()
    scaler.fit(X_train)
    joblib.dump(scaler, SCALER_PATH)
    print(f"Scaler ajusté sur le train et enregistré : {SCALER_PATH}")
    return scaler


def transform(scaler, X):
    """Applique le scaler (float32 pour économiser la mémoire)."""
    return scaler.transform(X).astype(np.float32)


def load_scaler():
    return joblib.load(SCALER_PATH)


def load_or_fit_scaler(X_train):
    """
    Réutilise models/scaler.joblib s'il existe, sinon l'ajuste sur le train.
    Le SVM et l'ANN partagent ainsi exactement la même transformation,
    quel que soit l'ordre dans lequel on les entraîne.
    """
    if SCALER_PATH.exists():
        print(f"Scaler existant réutilisé (pas de nouvel ajustement) : {SCALER_PATH}")
        return load_scaler()
    return fit_scaler(X_train)