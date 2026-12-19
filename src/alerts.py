"""
Alertes et historique, enregistrés dans une base SQLite (app/alerts.db).

Pourquoi SQLite ?
  C'est une base de données contenue dans un seul fichier, fournie avec Python
  (module sqlite3) : rien à installer, et l'historique survit à la fermeture
  de l'application.

Deux tables :
  analyses : une ligne par analyse (date, fichier, modèle, nombre de flux / d'alertes)
  alertes  : une ligne par flux classé comme attaque
"""
import sqlite3
from contextlib import contextmanager
from datetime import datetime

import pandas as pd

import config

SCHEMA = """
CREATE TABLE IF NOT EXISTS analyses (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    horodatage  TEXT NOT NULL,
    fichier     TEXT NOT NULL,
    modele      TEXT NOT NULL,
    nb_flux     INTEGER NOT NULL,
    nb_alertes  INTEGER NOT NULL
);
CREATE TABLE IF NOT EXISTS alertes (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    analyse_id  INTEGER NOT NULL REFERENCES analyses(id),
    horodatage  TEXT NOT NULL,
    ligne       INTEGER NOT NULL,      -- numéro de la ligne dans le fichier analysé
    classe      TEXT NOT NULL,         -- type d'attaque prédit
    confiance   REAL,                  -- probabilité donnée par le modèle (vide pour le SVM)
    gravite     TEXT NOT NULL
);
"""


@contextmanager
def connect(db_path=None):
    """Ouvre la base (la crée si besoin), valide les écritures puis la FERME
    (sous Windows, une connexion restée ouverte bloque le fichier)."""
    db_path = db_path or config.ALERTS_DB
    db_path.parent.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(db_path)
    try:
        con.executescript(SCHEMA)
        yield con
        con.commit()
    finally:
        con.close()


def save_analysis(source, model, lines, classes, confidence=None, db_path=None):
    """
    Enregistre une analyse et ses alertes (les flux qui ne sont pas "Normal").
    lines      : numéros des lignes analysées
    classes    : classe prédite pour chaque ligne
    confidence : probabilité de la classe prédite (ou None)
    Renvoie l'identifiant de l'analyse.
    """
    now = datetime.now().isoformat(timespec="seconds")
    df = pd.DataFrame({"ligne": list(lines), "classe": list(classes)})
    df["confiance"] = list(confidence) if confidence is not None else None
    df = df[df["classe"] != config.NORMAL_CLASS]

    with connect(db_path) as con:
        cur = con.execute(
            "INSERT INTO analyses (horodatage, fichier, modele, nb_flux, nb_alertes) "
            "VALUES (?, ?, ?, ?, ?)", (now, source, model, len(lines), len(df)))
        analysis_id = cur.lastrowid
        con.executemany(
            "INSERT INTO alertes (analyse_id, horodatage, ligne, classe, confiance, gravite) "
            "VALUES (?, ?, ?, ?, ?, ?)",
            [(analysis_id, now, int(r.ligne), r.classe,
              None if pd.isna(r.confiance) else float(r.confiance),
              config.SEVERITY.get(r.classe, "moyenne"))
             for r in df.itertuples()])
    return analysis_id


def read_analyses(db_path=None):
    with connect(db_path) as con:
        return pd.read_sql("SELECT * FROM analyses ORDER BY id DESC", con)


def read_alerts(analysis_id=None, limit=1000, db_path=None):
    """Alertes les plus récentes (toutes, ou celles d'une analyse)."""
    query = ("SELECT a.id, a.horodatage, n.fichier, n.modele, a.ligne, a.classe, "
             "a.confiance, a.gravite FROM alertes a JOIN analyses n ON a.analyse_id = n.id")
    params = []
    if analysis_id is not None:
        query += " WHERE a.analyse_id = ?"
        params.append(int(analysis_id))
    query += " ORDER BY a.id DESC LIMIT ?"
    params.append(int(limit))
    with connect(db_path) as con:
        return pd.read_sql(query, con, params=params)


def clear_history(db_path=None):
    with connect(db_path) as con:
        con.execute("DELETE FROM alertes")
        con.execute("DELETE FROM analyses")
