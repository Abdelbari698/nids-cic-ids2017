"""
Application Streamlit : tableau de bord du système de détection d'intrusions.

Lancement (depuis le dossier code_source) :
    streamlit run app\\app.py

Pages (menu de la barre latérale) :
  1. Analyse                 : envoi d'un CSV de flux, prédiction, alertes, export
  2. Simulation temps réel   : rejoue les flux d'un fichier par paquets
  3. Historique              : analyses et alertes enregistrées (base SQLite)
  4. Comparaison des modèles : résultats lus dans reports/ (aucun recalcul)
  5. À propos                : le projet, les données, les limites

L'apparence (couleurs, bannière, cartes, icônes) est dans app/ui.py.
"""
import io
import sys
import time
from datetime import datetime
from pathlib import Path

# Les modules du projet sont dans src/ (nécessaire aussi pour recharger scaler.joblib)
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import json

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

import alerts
import config
import predict
import ui

st.set_page_config(page_title="Intrusion Detector - IDS", page_icon="🛡️",
                   layout="wide", initial_sidebar_state="expanded")

# Phrase affichée pour chaque type d'alerte (simulation)
ALERT_TEXT = {"DoS": "Attaque DoS détectée", "DDoS": "Attaque DDoS détectée",
              "PortScan": "Scan de ports détecté", "BruteForce": "Force brute détectée",
              "WebAttack": "Attaque web détectée", "Bot": "Botnet détecté"}
SEVERITY_COLOR = {"élevée": ui.RED, "moyenne": ui.ORANGE}


# ------------------------------------------------------------------
# Outils
# ------------------------------------------------------------------
@st.cache_resource(show_spinner="Chargement du modèle...")
def get_model(name):
    return predict.load_model(name)


@st.cache_data(show_spinner="Lecture du fichier...")
def read_csv(data, name):
    # cp1252 : encodage des CSV d'origine de CIC-IDS2017 (lit aussi l'ASCII pur)
    try:
        return pd.read_csv(io.BytesIO(data), low_memory=False)
    except UnicodeDecodeError:
        return pd.read_csv(io.BytesIO(data), encoding="cp1252",
                           low_memory=False)


def choose_file(key):
    """Fichier envoyé par l'utilisateur, ou fichier de démonstration."""
    demo_files = sorted(config.DEMO_DIR.glob("*.csv")) if config.DEMO_DIR.exists() else []
    source = st.radio("Source des flux", ["Fichier de démonstration", "Envoyer un CSV"],
                      horizontal=True, key=f"src_{key}")
    if source == "Envoyer un CSV":
        up = st.file_uploader("Fichier CSV au format CIC-IDS2017 (CICFlowMeter)",
                              type="csv", key=f"up_{key}")
        if up is None:
            return None, None
        return read_csv(up.getvalue(), up.name), up.name
    if not demo_files:
        st.warning("Aucun fichier de démonstration : lance `python src\\make_demo.py`.")
        return None, None
    path = st.selectbox("Fichier", demo_files, format_func=lambda p: p.name,
                        key=f"demo_{key}")
    return read_csv(path.read_bytes(), path.name), path.name


def choose_model(key):
    models = predict.available_models()
    if not models:
        st.error("Aucun modèle dans models/ : entraîne d'abord les modèles.")
        return None, None
    default = models.index("xgb") if "xgb" in models else 0
    name = st.selectbox("Modèle", models, index=default,
                        format_func=lambda n: predict.MODEL_LABELS[n], key=f"m_{key}")
    threshold = None
    decision = predict.load_decision()
    if name in decision:
        if st.checkbox(f"Règle anti-fausses alertes (seuil {decision[name]})", value=True,
                       key=f"t_{key}", help=f"Alerte seulement si P(attaque) ≥ {decision[name]}, "
                       "seuil choisi sur la validation."):
            threshold = decision[name]
    elif name == "svm":
        st.caption("Le SVM ne donne pas de probabilités : pas de seuil ni de confiance.")
    return name, threshold


def clean_or_none(df):
    """Nettoyage avec message clair si le fichier n'a pas le bon format."""
    try:
        X, kept, report = predict.clean_input(df)
    except ValueError as e:
        st.error(f"Fichier invalide : {e}")
        return None, None
    ignored = report["retirees_nan_inf"] + report["retirees_negatifs"]
    if ignored:
        st.info(f"{ignored} ligne(s) ignorée(s) sur {report['lignes_recues']} : "
                f"{report['retirees_nan_inf']} avec valeur manquante ou infinie, "
                f"{report['retirees_negatifs']} avec valeur négative impossible.")
    if report["lignes_analysees"] == 0:
        st.error("Aucune ligne valide à analyser.")
        return None, None
    return X, kept


def fmt(n):
    """Nombre entier avec espace des milliers (affichage français)."""
    return f"{int(n):,}".replace(",", " ")


def class_chart(classes, title=""):
    counts = (pd.Series(classes).value_counts()
              .reindex(config.CLASS_ORDER).dropna().astype(int).reset_index())
    counts.columns = ["classe", "flux"]
    fig = px.bar(counts, x="classe", y="flux", color="classe", text="flux",
                 color_discrete_map=ui.CLASS_COLORS, title=title)
    fig.update_traces(marker_line_width=0, textposition="outside", cliponaxis=False)
    return ui.style_fig(fig, 340, legend=False)


def donut(values, title=""):
    s = pd.Series(values).value_counts().reset_index()
    s.columns = ["type", "flux"]
    fig = px.pie(s, names="type", values="flux", hole=0.62, title=title,
                 color="type", color_discrete_map=ui.BINARY_COLORS)
    fig.update_traces(textinfo="percent", textfont_size=14, marker_line_color="#fff",
                      marker_line_width=3)
    return ui.style_fig(fig, 340)


def binary(classes):
    return ["Normal" if c == config.NORMAL_CLASS else "Malveillant" for c in classes]


# ------------------------------------------------------------------
# Page 1 : analyse d'un fichier
# ------------------------------------------------------------------
def page_analysis():
    ui.hero("Détection d'intrusions réseau par Machine Learning",
            "Analysez un fichier de flux réseau et obtenez les alertes en quelques secondes.")
    ui.section("Analyse d'un fichier", "chart")
    with st.container(border=True, key="card_an_form"):
        c1, c2 = st.columns(2)
        with c1:
            df, filename = choose_file("analyse")
        with c2:
            name, threshold = choose_model("analyse")
        if df is None or name is None:
            return
        X, kept = clean_or_none(df)
        if X is None:
            return
        go_ = st.button("Lancer l'analyse", type="primary")
        if not go_:
            st.caption(f"{fmt(len(X))} flux prêts à être analysés.")
            return

    get_model(name)
    with st.spinner(f"Prédiction de {fmt(len(X))} flux avec {predict.MODEL_LABELS[name]}..."):
        t0 = time.time()
        classes, confidence = predict.predict(name, X, threshold=threshold)
        elapsed = time.time() - t0

    lines = kept + 1  # numéro de ligne "humain" (1 = première ligne de données)
    analysis_id = alerts.save_analysis(filename, name, lines, classes, confidence)
    n_attacks = int((classes != config.NORMAL_CLASS).sum())

    st.markdown(ui.kpis([
        ("box", "Flux analysés", fmt(len(classes)), ui.BLUE, None),
        ("shield_check", "Trafic normal", fmt(len(classes) - n_attacks), ui.GREEN, None),
        ("alert", "Alertes", fmt(n_attacks), ui.RED,
         f"{n_attacks / len(classes):.1%} du trafic".replace(".", ",")),
        ("clock", "Prédiction", f"{elapsed:.2f} s".replace(".", ","), ui.ORANGE, None),
    ]), unsafe_allow_html=True)

    c1, c2 = st.columns([3, 2])
    with c1, st.container(border=True, key="card_an_classes"):
        ui.section("Répartition par classe prédite", "chart", small=True)
        st.plotly_chart(class_chart(classes), width="stretch")
    with c2, st.container(border=True, key="card_an_donut"):
        ui.section("Normal / malveillant", "target", small=True)
        st.plotly_chart(donut(binary(classes)), width="stretch")

    results = pd.DataFrame({"ligne": lines, "classe_predite": classes})
    if confidence is not None:
        results["confiance"] = confidence.round(4)
    results["gravite"] = results["classe_predite"].map(config.SEVERITY).fillna("-")

    # Si le fichier contient la vraie classe : on peut mesurer les erreurs
    truth = predict.true_classes(df, kept)
    if truth is not None:
        results["vraie_classe"] = truth
        show_errors(results)

    with st.container(border=True, key="card_an_alerts"):
        ui.section(f"Alertes générées (analyse n° {analysis_id}, enregistrées dans "
                   f"l'historique)", "alert", small=True)
        alert_table = results[results["classe_predite"] != config.NORMAL_CLASS]
        st.dataframe(alert_table, width="stretch", hide_index=True, height=300)
        st.download_button("Télécharger toutes les prédictions (CSV)",
                           results.to_csv(index=False).encode("utf-8"),
                           file_name=f"predictions_{Path(filename).stem}.csv",
                           mime="text/csv")


def show_errors(results):
    known = results.dropna(subset=["vraie_classe"])
    if known.empty:
        return
    true_attack = known["vraie_classe"] != config.NORMAL_CLASS
    pred_attack = known["classe_predite"] != config.NORMAL_CLASS
    fp = int((~true_attack & pred_attack).sum())
    fn = int((true_attack & ~pred_attack).sum())
    acc = (known["vraie_classe"] == known["classe_predite"]).mean()
    with st.container(border=True, key="card_an_check"):
        ui.section("Vérification : le fichier contient la vraie classe (colonne Label)",
                   "check", small=True)
        st.markdown(ui.kpis([
            ("target", "Exactitude (7 classes)", f"{acc:.2%}".replace(".", ","), ui.BLUE, None),
            ("alert", "Fausses alertes", fmt(fp), ui.ORANGE, None),
            ("shield", "Attaques manquées", fmt(fn), ui.RED, None),
        ]), unsafe_allow_html=True)
        cm = pd.crosstab(known["vraie_classe"], known["classe_predite"])
        cm = cm.reindex(index=[c for c in config.CLASS_ORDER if c in cm.index],
                        columns=[c for c in config.CLASS_ORDER if c in cm.columns],
                        fill_value=0)
        fig = px.imshow(cm, text_auto=True, color_continuous_scale="Blues", aspect="auto",
                        labels={"x": "Classe prédite", "y": "Vraie classe", "color": "flux"},
                        title="Matrice de confusion (nombre de flux)")
        st.plotly_chart(ui.style_fig(fig, 380, legend=False), width="stretch")


# ------------------------------------------------------------------
# Page 2 : simulation temps réel
# ------------------------------------------------------------------
def page_simulation():
    ui.hero("Détection d'intrusions réseau par Machine Learning",
            "Rejouez un fichier de flux comme s'il arrivait du réseau et suivez les détections.")
    ui.section("Simulation temps réel", "activity")
    with st.container(border=True, key="card_sim_form"):
        c1, c2, c3 = st.columns([1.1, 1, 1])
        with c1:
            df, filename = choose_file("simu")
        with c2:
            name, threshold = choose_model("simu")
        with c3:
            batch = st.slider("Flux par paquet", 1, 50, 10)
            pause = st.slider("Pause entre deux paquets (s)", 0.0, 2.0, 0.3, 0.1)
        st.caption("Simulation : les flux d'un fichier déjà extrait sont rejoués par paquets. "
                   "Ce n'est pas une capture réelle du trafic.")
        if df is None or name is None:
            return
        X, kept = clean_or_none(df)
        if X is None:
            return
        max_flows = (st.slider("Nombre de flux à rejouer", 1, min(len(X), 5000),
                               min(len(X), 300)) if len(X) > 1 else 1)
        if not st.button("Démarrer la simulation", type="primary"):
            return

    get_model(name)
    X = X.iloc[:max_flows]
    lines = kept[:max_flows] + 1

    with st.container(border=True, key="card_sim_progress"):
        status = st.empty()
        progress = st.progress(0.0)
        counters = st.empty()
    c1, c2 = st.columns([3, 2])
    with c1, st.container(border=True, key="card_sim_chart"):
        ui.section("Flux en temps réel", "chart", small=True)
        chart_box = st.empty()
    with c2, st.container(border=True, key="card_sim_feed"):
        ui.section("Alertes en direct", "alert", small=True)
        feed_box = st.empty()
    with st.container(border=True, key="card_sim_details"):
        ui.section("Détails des derniers flux", "list", small=True)
        details_box = st.empty()
        st.markdown('<div class="note">Les fichiers CIC-IDS2017 utilisés (MachineLearningCSV) ne '
                    'contiennent ni adresses IP ni protocole : on affiche donc quelques '
                    'statistiques du flux.</div>', unsafe_allow_html=True)

    all_classes, all_conf, timeline, feed = [], [], [], []
    t_start = time.time()
    for start in range(0, len(X), batch):
        part = X.iloc[start:start + batch]
        classes, conf = predict.predict(name, part, threshold=threshold)
        conf_list = list(conf) if conf is not None else [None] * len(classes)
        all_classes.extend(classes)
        all_conf.extend(conf_list)
        n_bad = int((classes != config.NORMAL_CLASS).sum())
        timeline.append({"paquet": len(timeline) + 1, "Normal": len(classes) - n_bad,
                         "Malveillant": n_bad})
        now = datetime.now().strftime("%H:%M:%S")
        for c, p in zip(classes, conf_list):
            if c != config.NORMAL_CLASS:
                feed.append((now, c, p))

        done = len(all_classes)
        n_alerts = sum(c != config.NORMAL_CLASS for c in all_classes)
        elapsed = time.time() - t_start
        status.markdown(f'<div class="sec small">{ui.icon("refresh", ui.BLUE, 22)}<span>'
                        f'{"Simulation en cours..." if done < len(X) else "Simulation terminée"}'
                        f' ({done / len(X):.0%})</span></div>', unsafe_allow_html=True)
        progress.progress(done / len(X))
        counters.markdown(ui.kpis([
            ("box", "Flux traités", fmt(done), ui.BLUE, None),
            ("shield_check", "Attaques détectées", fmt(n_alerts), ui.GREEN, None),
            ("clock", "Temps écoulé", time.strftime("%H:%M:%S", time.gmtime(elapsed)), ui.BLUE, None),
            ("gauge", "Débit", f"{done / max(elapsed, 1e-9):.1f} flux/s".replace(".", ","), ui.BLUE, None),
        ]), unsafe_allow_html=True)

        tl = pd.DataFrame(timeline)
        fig = go.Figure()
        for col, color in ui.BINARY_COLORS.items():
            fig.add_trace(go.Scatter(x=tl["paquet"], y=tl[col], name=col, mode="lines",
                                     line=dict(color=color, width=2.6),
                                     fill="tozeroy", fillcolor=color + "1F"))
        fig.update_layout(xaxis_title="paquet de flux", yaxis_title="flux")
        chart_box.plotly_chart(ui.style_fig(fig, 300), width="stretch", key=f"tl_{start}")

        items = []
        for t, c, p in feed[-7:][::-1]:
            color = SEVERITY_COLOR.get(config.SEVERITY.get(c, "moyenne"), ui.ORANGE)
            score = f" ({p:.2f})" if p is not None else ""
            items.append(f'<li><span class="dot" style="background:{color}"></span>'
                         f'<span class="t">{t}</span>{ALERT_TEXT.get(c, c)}{score}</li>')
        feed_box.markdown(f'<ul class="feed">{"".join(items)}</ul>' if items else
                          '<div class="note">Aucune alerte pour l\'instant.</div>',
                          unsafe_allow_html=True)

        last = slice(max(0, done - 6), done)
        rows = X.iloc[last]
        det = pd.DataFrame({
            "Ligne": lines[last],
            "Durée (µs)": rows["Flow Duration"].map(fmt).values,
            "Paquets aller": rows["Total Fwd Packets"].map(fmt).values,
            "Paquets retour": rows["Total Backward Packets"].map(fmt).values,
            "Octets/s": rows["Flow Bytes/s"].map(fmt).values,
            "Classe prédite": all_classes[last],
            "Statut": ['<span class="pill ok">Normal</span>' if c == config.NORMAL_CLASS
                       else '<span class="pill ko">Attaque</span>' for c in all_classes[last]],
            "Confiance": [f"{p:.2f}" if p is not None else "-" for p in all_conf[last]],
        }).iloc[::-1]
        details_box.markdown(ui.table(det, raw_cols=("Statut",)), unsafe_allow_html=True)
        time.sleep(pause)

    alerts.save_analysis(f"{filename} (simulation)", name, lines, all_classes,
                         None if all(c is None for c in all_conf) else all_conf)
    st.success(f"Simulation terminée : {fmt(len(all_classes))} flux, "
               f"{fmt(sum(c != config.NORMAL_CLASS for c in all_classes))} alertes "
               f"enregistrées dans l'historique.")


# ------------------------------------------------------------------
# Page 3 : historique
# ------------------------------------------------------------------
def page_history():
    ui.hero("Historique des alertes",
            "Toutes les analyses et alertes enregistrées par l'application (base SQLite locale).")
    analyses = alerts.read_analyses()
    if analyses.empty:
        st.info("Aucune analyse enregistrée pour l'instant.")
        return
    hist = alerts.read_alerts(limit=10_000)
    high = int((hist["gravite"] == "élevée").sum()) if not hist.empty else 0
    st.markdown(ui.kpis([
        ("database", "Analyses enregistrées", fmt(len(analyses)), ui.BLUE, None),
        ("alert", "Alertes (10 000 dernières)", fmt(len(hist)), ui.RED, None),
        ("shield", "Gravité élevée", fmt(high), ui.ORANGE, None),
    ]), unsafe_allow_html=True)

    with st.container(border=True, key="card_hist_analyses"):
        ui.section("Analyses", "list", small=True)
        st.dataframe(analyses, hide_index=True, width="stretch")

    if not hist.empty:
        c1, c2 = st.columns([3, 2])
        with c1, st.container(border=True, key="card_hist_types"):
            ui.section("Alertes par type d'attaque", "chart", small=True)
            st.plotly_chart(class_chart(hist["classe"]), width="stretch")
        with c2, st.container(border=True, key="card_hist_sev"):
            ui.section("Alertes par gravité", "target", small=True)
            by_sev = hist["gravite"].value_counts().reset_index()
            by_sev.columns = ["gravité", "alertes"]
            fig = px.pie(by_sev, names="gravité", values="alertes", hole=0.62, color="gravité",
                         color_discrete_map={"élevée": ui.RED, "moyenne": ui.ORANGE})
            st.plotly_chart(ui.style_fig(fig, 340), width="stretch")
        with st.container(border=True, key="card_hist_table"):
            ui.section("Liste des alertes", "alert", small=True)
            classes = st.multiselect("Filtrer par type", sorted(hist["classe"].unique()))
            if classes:
                hist = hist[hist["classe"].isin(classes)]
            st.dataframe(hist, hide_index=True, width="stretch", height=350)

    if st.button("Effacer tout l'historique"):
        alerts.clear_history()
        st.rerun()


# ------------------------------------------------------------------
# Page 4 : comparaison des modèles (lecture seule de reports/)
# ------------------------------------------------------------------
TEST_FILES = {"XGBoost + seuil 0,95": "xgb_seuil", "XGBoost": "xgb_brut",
              "Random Forest": "rf_brut", "SVM RBF": "svm_brut", "Réseau de neurones": "ann_brut"}


def read_confusion(stem):
    """Matrice de confusion écrite par evaluate.py dans reports/metrics/<stem>_test.txt."""
    txt = (config.METRICS_DIR / f"{stem}_test.txt").read_text(encoding="utf-8")
    block = txt.split("Matrice de confusion")[1].splitlines()[1:]
    header = block[0].split()
    rows = [l.split() for l in block[1:] if l.strip()]
    return pd.DataFrame([[int(v) for v in r[1:]] for r in rows],
                        index=[r[0] for r in rows], columns=header)


def page_comparison():
    ui.hero("Comparaison des modèles",
            "Résultats enregistrés dans reports/ : aucun chiffre n'est recalculé ici.")
    test_csv = config.METRICS_DIR / "comparaison_test.csv"
    if not test_csv.exists():
        st.info("La comparaison sur le test n'a pas encore été faite (`python src\\compare.py`).")
        return
    t = pd.read_csv(test_csv)
    t = t[~((t["version"] == "seuil") & (t["modele"] != "XGBoost"))]  # seuil 0,5 = argmax
    label = {"Random Forest": "Random Forest", "XGBoost": "XGBoost", "SVM (RBF)": "SVM RBF",
             "Réseau de neurones (ANN)": "Réseau de neurones"}
    t["Modèle"] = [label[m] + (" + seuil 0,95" if v == "seuil" else "")
                   for m, v in zip(t["modele"], t["version"])]
    order = ["Random Forest", "XGBoost", "XGBoost + seuil 0,95", "SVM RBF", "Réseau de neurones"]
    t = t.set_index("Modèle").loc[order].reset_index()

    ui.section("Résultats sur le jeu de test (329 327 flux, évaluation faite une seule fois)", "scale")
    with st.container(border=True, key="card_cmp_table"):
        show = pd.DataFrame({
            "Modèle": t["Modèle"],
            "Exactitude": t["accuracy"].map(lambda v: f"{v:.4f}".replace(".", ",")),
            "F1 macro": t["f1_macro"].map(lambda v: f"{v:.4f}".replace(".", ",")),
            "Rappel macro": t["recall_macro"].map(lambda v: f"{v:.4f}".replace(".", ",")),
            "Fausses alertes": [f"{fmt(n)} ({v * 100:.3f} %)".replace(".", ",")
                                  for n, v in zip(t["fausses_alertes"], t["FPR"])],
            "Attaques manquées": [f"{fmt(n)} ({v * 100:.3f} %)".replace(".", ",")
                                    for n, v in zip(t["attaques_manquees"], t["FNR"])],
            "Prédiction": t["predict_s"].map(lambda v: f"{v:.1f} s".replace(".", ",")),
        })
        st.markdown(ui.table(show, best_row=order.index("XGBoost + seuil 0,95")),
                    unsafe_allow_html=True)
        st.markdown('<div class="note">Ligne surlignée : le modèle retenu (meilleur F1 macro). '
                    'Scores : plus haut = mieux ; erreurs et temps : plus bas = mieux. '
                    'L\'exactitude est trompeuse ici : environ 85 % des flux sont normaux.</div>',
                    unsafe_allow_html=True)

    c1, c2 = st.columns(2)
    short = ["RF", "XGBoost", "XGB + seuil", "SVM RBF", "ANN"]
    with c1, st.container(border=True, key="card_cmp_perf"):
        ui.section("Performances globales (test)", "chart", small=True)
        fig = go.Figure([
            go.Bar(x=short, y=t["f1_macro"], name="F1 macro", marker_color=ui.BLUE,
                   text=[f"{v:.3f}" for v in t["f1_macro"]], textposition="outside"),
            go.Bar(x=short, y=t["recall_macro"], name="Rappel macro", marker_color="#8B5CF6",
                   text=[f"{v:.3f}" for v in t["recall_macro"]], textposition="outside"),
        ])
        fig.update_layout(barmode="group", yaxis_range=[0.8, 1.02])
        st.plotly_chart(ui.style_fig(fig, 340), width="stretch")
        st.markdown('<div class="note">Axe vertical à partir de 0,8 pour rendre les écarts '
                    'visibles.</div>', unsafe_allow_html=True)
    with c2, st.container(border=True, key="card_cmp_errors"):
        ui.section("Fausses alertes et attaques manquées (test)", "alert", small=True)
        fig = go.Figure([
            go.Bar(x=short, y=t["fausses_alertes"], name="Fausses alertes", marker_color=ui.ORANGE,
                   text=t["fausses_alertes"], textposition="outside"),
            go.Bar(x=short, y=t["attaques_manquees"], name="Attaques manquées", marker_color=ui.RED,
                   text=t["attaques_manquees"], textposition="outside"),
        ])
        fig.update_layout(barmode="group")
        st.plotly_chart(ui.style_fig(fig, 340), width="stretch")
        st.markdown('<div class="note">Nombre de flux sur 329 327 ; moins, c\'est mieux.</div>',
                    unsafe_allow_html=True)

    c1, c2 = st.columns([3, 2])
    with c1, st.container(border=True, key="card_cmp_cm"):
        ui.section("Matrice de confusion (test, proportions par vraie classe)", "grid", small=True)
        choice = st.selectbox("Modèle", list(TEST_FILES), label_visibility="collapsed")
        cm = read_confusion(TEST_FILES[choice])
        norm = cm.div(cm.sum(axis=1), axis=0)
        fig = px.imshow(norm, text_auto=".2f", color_continuous_scale="Blues", aspect="auto",
                        zmin=0, zmax=1, labels={"x": "Classe prédite", "y": "Vraie classe",
                                                "color": "part"})
        fig.update_traces(customdata=cm.values,
                          hovertemplate="vraie %{y} → prédite %{x}<br>%{z:.2%} (%{customdata} flux)<extra></extra>")
        st.plotly_chart(ui.style_fig(fig, 400, legend=False), width="stretch")
    with c2, st.container(border=True, key="card_cmp_variants"):
        ui.section("Variantes testées (validation)", "list", small=True)
        kept = {json.loads(p.read_text(encoding="utf-8"))["variante_retenue"]
                for p in config.METRICS_DIR.glob("*_choix.json")}
        frames = [pd.read_csv(p) for p in sorted(config.METRICS_DIR.glob("*_variantes_val.csv"))]
        if frames:
            v = pd.concat(frames)
            show = pd.DataFrame({
                "Variante": v["variante"],
                "F1 macro": v["f1_macro"].map(lambda x: f"{x:.4f}".replace(".", ",")),
                "FPR": v["FPR"].map(lambda x: f"{x * 100:.3f} %".replace(".", ",")),
                "Retenue": ["✓" if n in kept else "" for n in v["variante"]],
            })
            st.markdown(ui.table(show), unsafe_allow_html=True)
            st.markdown('<div class="note">Choix fait sur la validation, critère : F1 macro.</div>',
                        unsafe_allow_html=True)


# ------------------------------------------------------------------
# Page 5 : à propos
# ------------------------------------------------------------------
def page_about():
    ui.hero("À propos du projet",
            "Système intelligent de détection des cyberattaques dans un réseau (NIDS).")
    c1, c2 = st.columns(2)
    with c1, st.container(border=True, key="card_about_project"):
        ui.section("Le projet", "info", small=True)
        st.markdown(
            "Projet de module **IA**. Classement de flux réseau en trafic normal ou en "
            "6 familles d'attaques (DoS, DDoS, PortScan, BruteForce, WebAttack, Bot), "
            "avec le dataset public **CIC-IDS2017**.\n\n"
            "Quatre algorithmes comparés : Random Forest, XGBoost, SVM et réseau de neurones. "
            "Modèle retenu : **XGBoost avec un seuil de 0,95** sur la probabilité d'attaque.")
    with c2, st.container(border=True, key="card_about_team"):
        ui.section("L'équipe", "users", small=True)
        st.markdown("Réalisé par **ZAGHDOUDI Abdelbari, OTMANI Zohir, BRAKCHI Moussaab, "
                    "HERIZI Rafik**.\n\nEncadré par **Mme BELKALEM Mahdia**.")
    with st.container(border=True, key="card_about_limits"):
        ui.section("À savoir avant d'utiliser les résultats", "alert", small=True)
        st.markdown(
            "- L'application analyse des **flux déjà extraits** au format CICFlowMeter ; "
            "elle ne capture pas le trafic en direct.\n"
            "- Les scores viennent d'un seul dataset, capturé sur un réseau simulé.\n"
            "- La classe **Bot** reste la plus difficile (F1 de 0,72 sur le test).\n"
            "- Les attaques jamais vues (Infiltration, Heartbleed) ne sont pas reconnues par "
            "XGBoost.")


# ------------------------------------------------------------------
ui.inject_css()
pages = [
    st.Page(page_analysis, title="Analyse", icon=":material/bar_chart:", default=True),
    st.Page(page_simulation, title="Simulation temps réel", icon=":material/monitor_heart:",
            url_path="simulation"),
    st.Page(page_history, title="Historique", icon=":material/history:", url_path="historique"),
    st.Page(page_comparison, title="Comparaison des modèles", icon=":material/balance:",
            url_path="comparaison"),
    st.Page(page_about, title="À propos", icon=":material/info:", url_path="a-propos"),
]
st.navigation(pages, position="sidebar").run()
