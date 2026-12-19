"""
Évaluation des modèles : calcule les métriques et produit les figures.

Ce fichier est commun à TOUS les modèles (Random Forest, XGBoost, SVM, ANN),
pour qu'ils soient comparés exactement de la même façon.

Métriques :
  - Accuracy           : % de prédictions correctes (trompeuse si classes déséquilibrées)
  - Precision          : quand le modèle dit "classe X", a-t-il raison ?
  - Recall             : parmi les vrais "classe X", combien sont retrouvés ?
  - F1-score           : moyenne harmonique precision / recall
  - "macro"            : moyenne simple sur les 7 classes (chaque classe compte autant)
  - "weighted"         : moyenne pondérée par le nombre d'exemples de chaque classe
  - FPR (faux positifs): % de trafic NORMAL signalé à tort comme attaque
  - FNR (faux négatifs): % d'ATTAQUES laissées passer comme trafic normal
"""
import json

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (accuracy_score, classification_report,
                             confusion_matrix, precision_recall_fscore_support)

import config


def compute_metrics(y_true, y_pred):
    """Calcule toutes les métriques et les renvoie dans un dictionnaire."""
    labels = config.CLASS_ORDER
    metrics = {"accuracy": accuracy_score(y_true, y_pred)}

    for avg in ("macro", "weighted"):
        p, r, f, _ = precision_recall_fscore_support(
            y_true, y_pred, labels=labels, average=avg, zero_division=0)
        metrics[f"precision_{avg}"] = p
        metrics[f"recall_{avg}"] = r
        metrics[f"f1_{avg}"] = f

    # Vue binaire : Normal (négatif) contre Attaque (positif)
    true_attack = y_true != config.NORMAL_CLASS
    pred_attack = y_pred != config.NORMAL_CLASS
    tn = int(np.sum(~true_attack & ~pred_attack))  # normal reconnu comme normal
    fp = int(np.sum(~true_attack & pred_attack))   # FAUSSE ALERTE
    fn = int(np.sum(true_attack & ~pred_attack))   # ATTAQUE MANQUÉE
    tp = int(np.sum(true_attack & pred_attack))    # attaque détectée
    metrics.update({
        "binary_TN": tn, "binary_FP": fp, "binary_FN": fn, "binary_TP": tp,
        "FPR": fp / (fp + tn) if (fp + tn) else 0.0,
        "FNR": fn / (fn + tp) if (fn + tp) else 0.0,
        "detection_rate": tp / (tp + fn) if (tp + fn) else 0.0,
    })
    return {k: float(v) if isinstance(v, (np.floating, float)) else v
            for k, v in metrics.items()}


def plot_confusion_matrix(y_true, y_pred, title, path):
    """Matrice de confusion normalisée par ligne (en % de chaque vraie classe)."""
    labels = config.CLASS_ORDER
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    with np.errstate(invalid="ignore", divide="ignore"):
        cm_pct = cm / cm.sum(axis=1, keepdims=True)
    cm_pct = np.nan_to_num(cm_pct)

    fig, ax = plt.subplots(figsize=(9, 7))
    sns.heatmap(cm_pct, annot=True, fmt=".2%", cmap="Blues", vmin=0, vmax=1,
                xticklabels=labels, yticklabels=labels, cbar=False, ax=ax)
    ax.set_xlabel("Classe prédite")
    ax.set_ylabel("Vraie classe")
    ax.set_title(title)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return cm


def evaluate_model(model_name, split_name, y_true, y_pred, extra=None):
    """
    Évalue un modèle, affiche le résultat et enregistre :
      reports/metrics/<modèle>_<split>.json   (métriques)
      reports/metrics/<modèle>_<split>.txt    (rapport détaillé par classe)
      reports/figures/cm_<modèle>_<split>.png (matrice de confusion)
    """
    config.METRICS_DIR.mkdir(parents=True, exist_ok=True)
    config.FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    metrics = compute_metrics(y_true, y_pred)
    if extra:
        metrics.update(extra)

    report = classification_report(y_true, y_pred, labels=config.CLASS_ORDER,
                                   digits=4, zero_division=0)
    cm = plot_confusion_matrix(
        y_true, y_pred, f"{model_name} - matrice de confusion ({split_name})",
        config.FIGURES_DIR / f"cm_{model_name}_{split_name}.png")
    cm_table = pd.DataFrame(cm, index=config.CLASS_ORDER,
                            columns=config.CLASS_ORDER)

    text = (f"===== {model_name} | {split_name} =====\n"
            f"Accuracy          : {metrics['accuracy']:.4f}\n"
            f"F1 macro          : {metrics['f1_macro']:.4f}\n"
            f"Recall macro      : {metrics['recall_macro']:.4f}\n"
            f"Precision macro   : {metrics['precision_macro']:.4f}\n"
            f"FPR (fausses alertes)      : {metrics['FPR']:.4%}  "
            f"({metrics['binary_FP']:,} flux normaux signalés)\n"
            f"FNR (attaques manquées)    : {metrics['FNR']:.4%}  "
            f"({metrics['binary_FN']:,} attaques non détectées)\n\n"
            f"Rapport par classe :\n{report}\n"
            f"Matrice de confusion (nombres ; lignes = vraie classe) :\n"
            f"{cm_table.to_string()}\n")
    print(text)

    base = config.METRICS_DIR / f"{model_name}_{split_name}"
    base.with_suffix(".json").write_text(json.dumps(metrics, indent=2),
                                         encoding="utf-8")
    base.with_suffix(".txt").write_text(text, encoding="utf-8")
    return metrics