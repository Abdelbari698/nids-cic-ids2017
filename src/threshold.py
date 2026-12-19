"""
Réglage du seuil d'alerte pour réduire les faux positifs (VALIDATION uniquement).

Idée :
  Par défaut, un modèle choisit la classe la plus probable (argmax).
  Ici, on ne déclenche une alerte que si le modèle est assez sûr que le flux
  n'est PAS normal : P(attaque) = 1 - P(Normal) >= seuil.
  Seuil haut  -> moins de fausses alertes (FPR baisse), plus d'attaques manquées (FNR monte).

Règle de choix (fixée à l'avance, appliquée à chaque modèle) :
  on garde le seuil qui MINIMISE le nombre total d'erreurs Normal/Attaque
  (fausses alertes + attaques manquées) sur la validation ;
  en cas d'égalité, le seuil le plus haut (moins d'alertes).

Le SVM n'est pas concerné : il a été entraîné sans probabilités.

Utilisation :  python src\\threshold.py
Sorties : models/decision.json, reports/metrics/seuils_val.csv,
          reports/figures/seuil_fpr_fnr_val.png
"""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

import config
import predict
from data_loader import load_processed
from evaluate import compute_metrics

THRESHOLDS = [0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 0.98, 0.99, 0.995, 0.998, 0.999]


def main():
    X_val, y_val = load_processed("val")
    models = [n for n in predict.available_models() if n != "svm"]
    rows = []
    for name in models:
        print(f"--- {predict.MODEL_LABELS[name]} : probabilités sur la validation ---")
        proba = predict.predict_proba(name, X_val)

        # Référence : argmax (comportement par défaut du modèle)
        m = compute_metrics(y_val, predict.predict(name, X_val)[0])
        rows.append({"modele": name, "seuil": "argmax", "f1_macro": m["f1_macro"],
                     "FPR": m["FPR"], "FNR": m["FNR"], "FP": m["binary_FP"],
                     "FN": m["binary_FN"]})
        for t in THRESHOLDS:
            m = compute_metrics(y_val, predict.apply_threshold(proba, t))
            rows.append({"modele": name, "seuil": t, "f1_macro": m["f1_macro"],
                         "FPR": m["FPR"], "FNR": m["FNR"], "FP": m["binary_FP"],
                         "FN": m["binary_FN"]})

    table = pd.DataFrame(rows)
    table["erreurs"] = table["FP"] + table["FN"]
    config.METRICS_DIR.mkdir(parents=True, exist_ok=True)
    table.to_csv(config.METRICS_DIR / "seuils_val.csv", index=False)
    pd.set_option("display.width", 120)
    print(table.to_string(index=False, formatters={
        "f1_macro": "{:.4f}".format, "FPR": "{:.4%}".format, "FNR": "{:.4%}".format}))

    # Choix du seuil pour chaque modèle
    decision = {}
    for name in models:
        t = table[(table["modele"] == name) & (table["seuil"] != "argmax")].copy()
        t["seuil"] = t["seuil"].astype(float)
        best = t.sort_values(["erreurs", "seuil"], ascending=[True, False]).iloc[0]
        decision[name] = float(best["seuil"])
        print(f"\n{predict.MODEL_LABELS[name]} : seuil retenu = {best['seuil']}  "
              f"(FP = {best['FP']}, FN = {best['FN']}, FPR = {best['FPR']:.4%}, "
              f"FNR = {best['FNR']:.4%}, F1 macro = {best['f1_macro']:.4f})")
    predict.DECISION_PATH.write_text(json.dumps(decision, indent=2), encoding="utf-8")
    print(f"\nSeuils enregistrés : {predict.DECISION_PATH}")

    # Figure : FPR et FNR en fonction du seuil
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    for name in models:
        t = table[(table["modele"] == name) & (table["seuil"] != "argmax")]
        x = t["seuil"].astype(float)
        axes[0].plot(x, t["FPR"] * 100, marker="o", label=predict.MODEL_LABELS[name])
        axes[1].plot(x, t["FNR"] * 100, marker="o", label=predict.MODEL_LABELS[name])
    axes[0].set_title("Fausses alertes (FPR) selon le seuil")
    axes[1].set_title("Attaques manquées (FNR) selon le seuil")
    for ax in axes:
        ax.set_xlabel("Seuil sur P(attaque)")
        ax.set_ylabel("%")
        ax.legend()
        ax.grid(alpha=0.3)
    fig.tight_layout()
    path = config.FIGURES_DIR / "seuil_fpr_fnr_val.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"Figure : {path}")


if __name__ == "__main__":
    main()
