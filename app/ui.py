"""
Habillage visuel de l'application : couleurs, CSS, icônes, bannière, cartes.

Tout ce qui concerne l'apparence est ici, pour que app.py ne contienne que la
logique (lecture du fichier, prédiction, alertes). Aucun chiffre n'est calculé
dans ce module : il ne fait qu'afficher ce qu'on lui donne.
"""
import base64
import html
import random

import streamlit as st

# ------------------------------------------------------------------ couleurs
NAVY = "#0B1F5C"
BLUE = "#2563EB"
BLUE_LIGHT = "#E8F0FF"
RED = "#E5484D"
ORANGE = "#F59E0B"
GREEN = "#16A34A"
TEXT = "#0F1B3D"
MUTED = "#5B6B8C"
BG = "#EEF3FB"
FONT = "Segoe UI, Inter, Arial, sans-serif"

# Une couleur fixe par classe, identique dans tous les graphiques
CLASS_COLORS = {"Normal": "#2F6BFF", "DoS": "#E5484D", "DDoS": "#B42318",
                "PortScan": "#F59E0B", "BruteForce": "#8B5CF6",
                "WebAttack": "#06B6D4", "Bot": "#EC4899"}
BINARY_COLORS = {"Normal": "#2F6BFF", "Malveillant": RED}

# ------------------------------------------------------------------ icônes
# Tracés simples (style « trait »), dessinés en SVG : aucun fichier externe.
_PATHS = {
    "shield": '<path d="M12 22s8-4 8-10V5l-8-3-8 3v7c0 6 8 10 8 10z"/>',
    "shield_check": '<path d="M12 22s8-4 8-10V5l-8-3-8 3v7c0 6 8 10 8 10z"/><polyline points="9 12 11 14 15 10"/>',
    "activity": '<polyline points="22 12 18 12 15 21 9 3 6 12 2 12"/>',
    "chart": '<line x1="18" y1="20" x2="18" y2="10"/><line x1="12" y1="20" x2="12" y2="4"/><line x1="6" y1="20" x2="6" y2="14"/>',
    "clock": '<circle cx="12" cy="12" r="10"/><polyline points="12 6 12 12 16 14"/>',
    "alert": '<path d="M10.29 3.86L1.82 18a2 2 0 0 0 1.71 3h16.94a2 2 0 0 0 1.71-3L13.71 3.86a2 2 0 0 0-3.42 0z"/><line x1="12" y1="9" x2="12" y2="13"/><line x1="12" y1="17" x2="12.01" y2="17"/>',
    "box": '<path d="M21 16V8a2 2 0 0 0-1-1.73l-7-4a2 2 0 0 0-2 0l-7 4A2 2 0 0 0 3 8v8a2 2 0 0 0 1 1.73l7 4a2 2 0 0 0 2 0l7-4A2 2 0 0 0 21 16z"/><polyline points="3.27 6.96 12 12.01 20.73 6.96"/><line x1="12" y1="22.08" x2="12" y2="12"/>',
    "gauge": '<path d="M12 14l4-4"/><path d="M3.34 19a10 10 0 1 1 17.32 0"/>',
    "scale": '<path d="M12 3v18"/><path d="M5 7h14"/><path d="M5 7l-3 7a4 4 0 0 0 6 0z"/><path d="M19 7l-3 7a4 4 0 0 0 6 0z"/><path d="M8 21h8"/>',
    "grid": '<rect x="3" y="3" width="7" height="7"/><rect x="14" y="3" width="7" height="7"/><rect x="14" y="14" width="7" height="7"/><rect x="3" y="14" width="7" height="7"/>',
    "list": '<line x1="8" y1="6" x2="21" y2="6"/><line x1="8" y1="12" x2="21" y2="12"/><line x1="8" y1="18" x2="21" y2="18"/><line x1="3" y1="6" x2="3.01" y2="6"/><line x1="3" y1="12" x2="3.01" y2="12"/><line x1="3" y1="18" x2="3.01" y2="18"/>',
    "file": '<path d="M14 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V8z"/><polyline points="14 2 14 8 20 8"/>',
    "refresh": '<polyline points="23 4 23 10 17 10"/><path d="M20.49 15a9 9 0 1 1-2.12-9.36L23 10"/>',
    "check": '<circle cx="12" cy="12" r="10"/><polyline points="8 12 11 15 16 9"/>',
    "target": '<circle cx="12" cy="12" r="10"/><circle cx="12" cy="12" r="6"/><circle cx="12" cy="12" r="2"/>',
    "info": '<circle cx="12" cy="12" r="10"/><line x1="12" y1="16" x2="12" y2="12"/><line x1="12" y1="8" x2="12.01" y2="8"/>',
    "users": '<path d="M17 21v-2a4 4 0 0 0-4-4H5a4 4 0 0 0-4 4v2"/><circle cx="9" cy="7" r="4"/><path d="M23 21v-2a4 4 0 0 0-3-3.87"/><path d="M16 3.13a4 4 0 0 1 0 7.75"/>',
    "database": '<ellipse cx="12" cy="5" rx="9" ry="3"/><path d="M21 12c0 1.66-4 3-9 3s-9-1.34-9-3"/><path d="M3 5v14c0 1.66 4 3 9 3s9-1.34 9-3V5"/>',
}


def icon(name, color=BLUE, size=22, width=2):
    return (f'<svg xmlns="http://www.w3.org/2000/svg" width="{size}" height="{size}" '
            f'viewBox="0 0 24 24" fill="none" stroke="{color}" stroke-width="{width}" '
            f'stroke-linecap="round" stroke-linejoin="round">{_PATHS[name]}</svg>')


def _data_uri(svg):
    return "data:image/svg+xml;base64," + base64.b64encode(svg.encode("utf-8")).decode()


# ------------------------------------------------------------------ dessins fixes
def _logo_svg():
    """Logo de la barre latérale : bouclier avec cadenas et nom de l'application."""
    return f"""<svg xmlns="http://www.w3.org/2000/svg" width="220" height="150" viewBox="0 0 220 150">
<defs><linearGradient id="g" x1="0" y1="0" x2="0" y2="1">
<stop offset="0" stop-color="#5B9BFF"/><stop offset="1" stop-color="#1D4ED8"/></linearGradient></defs>
<path d="M110 10 l34 12 v26 c0 22 -15 36 -34 44 c-19 -8 -34 -22 -34 -44 v-26z" fill="url(#g)" stroke="#BFD6FF" stroke-width="3"/>
<rect x="98" y="47" width="24" height="20" rx="3" fill="#fff"/>
<path d="M102 47 v-6 a8 8 0 0 1 16 0 v6" fill="none" stroke="#fff" stroke-width="4"/>
<circle cx="110" cy="56" r="3" fill="#1D4ED8"/>
<text x="110" y="118" text-anchor="middle" font-family="{FONT}" font-size="17" font-weight="700" fill="#fff">Intrusion Detector</text>
<text x="110" y="138" text-anchor="middle" font-family="{FONT}" font-size="12.5" fill="#BFD6FF">Security &amp; AI</text>
</svg>"""


def _hero_art():
    """Décor de la bannière : un globe et un réseau de points reliés (dessin fixe)."""
    rng = random.Random(7)
    pts = [(rng.uniform(250, 600), rng.uniform(8, 132)) for _ in range(34)]
    lines = []
    for i, (x1, y1) in enumerate(pts):
        for x2, y2 in pts[i + 1:]:
            if (x1 - x2) ** 2 + (y1 - y2) ** 2 < 75 ** 2:
                lines.append(f'<line x1="{x1:.0f}" y1="{y1:.0f}" x2="{x2:.0f}" y2="{y2:.0f}"/>')
    dots = "".join(f'<circle cx="{x:.0f}" cy="{y:.0f}" r="{rng.choice([1.5, 2, 2.6])}"/>' for x, y in pts)
    globe = ('<g fill="none" stroke="#DCE8FF" stroke-opacity=".75" stroke-width="1.2">'
             '<circle cx="520" cy="70" r="58"/><ellipse cx="520" cy="70" rx="24" ry="58"/>'
             '<ellipse cx="520" cy="70" rx="45" ry="58"/><ellipse cx="520" cy="70" rx="58" ry="20"/>'
             '<ellipse cx="520" cy="70" rx="58" ry="42"/><line x1="462" y1="70" x2="578" y2="70"/></g>')
    return (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 600 140" preserveAspectRatio="xMaxYMid slice">'
            f'<defs><radialGradient id="h" cx="0.87" cy="0.5" r="0.5"><stop offset="0" stop-color="#7FB0FF" stop-opacity=".9"/>'
            f'<stop offset="1" stop-color="#7FB0FF" stop-opacity="0"/></radialGradient></defs>'
            f'<rect width="600" height="140" fill="url(#h)"/>'
            f'<g stroke="#FFFFFF" stroke-opacity=".35" stroke-width=".8">{"".join(lines)}</g>'
            f'<g fill="#FFFFFF" fill-opacity=".85">{dots}</g>{globe}</svg>')


_SHIELD_ALERT = ('<svg xmlns="http://www.w3.org/2000/svg" width="64" height="64" viewBox="0 0 24 24">'
                 '<path d="M12 1.5l8.5 3.2v7.2c0 5.3-3.6 9-8.5 10.6C7.1 20.9 3.5 17.2 3.5 11.9V4.7z" fill="#E5484D"/>'
                 '<path d="M12 1.5l8.5 3.2v7.2c0 5.3-3.6 9-8.5 10.6z" fill="#C93439"/>'
                 '<rect x="10.8" y="6.3" width="2.4" height="8" rx="1.2" fill="#fff"/>'
                 '<circle cx="12" cy="17.3" r="1.4" fill="#fff"/></svg>')


# ------------------------------------------------------------------ CSS global
def inject_css():
    logo = _data_uri(_logo_svg())
    st.markdown(f"""<style>
html, body, [class*="css"] {{ font-family: {FONT}; }}
.stApp {{ background: {BG}; }}
.block-container {{ padding-top: 1.6rem; padding-bottom: 2rem; max-width: 1400px; }}
header[data-testid="stHeader"] {{ background: transparent; }}

/* Barre latérale bleu nuit, comme une console de sécurité */
section[data-testid="stSidebar"] {{
  background: linear-gradient(180deg, #0B1F5C 0%, #11307F 55%, #1D4ED8 100%);
}}
section[data-testid="stSidebar"] * {{ color: #E6EEFF; }}
[data-testid="stSidebarHeader"] {{ height: 0; min-height: 0; padding: 0; }}
[data-testid="stSidebarNav"]::before {{
  content: ""; display: block; height: 160px; margin: 6px 0 14px 0;
  background: url("{logo}") center / 200px auto no-repeat;
}}
[data-testid="stSidebarNavLink"] {{ border-radius: 12px; padding: .55rem .8rem; margin: 3px 8px; }}
[data-testid="stSidebarNavLink"]:hover {{ background: rgba(255,255,255,.10); }}
[data-testid="stSidebarNavLink"][aria-current="page"] {{
  background: {BLUE}; box-shadow: 0 6px 16px rgba(37,99,235,.45);
}}
[data-testid="stSidebarNavLink"] span {{ color: #E6EEFF !important; font-size: 0.97rem; }}
[data-testid="stSidebarNavSeparator"] {{ display: none; }}
.side-motto {{ text-align: center; margin-top: 2.2rem; opacity: .85; font-style: italic;
  font-size: .86rem; line-height: 1.35; }}

/* Bannière d'en-tête */
.hero {{ position: relative; overflow: hidden; border-radius: 18px; padding: 22px 28px;
  min-height: 118px; display: flex; align-items: center; gap: 22px;
  background: linear-gradient(100deg, #F4F8FF 0%, #DCE8FF 38%, #6E9CFF 72%, #1D4ED8 100%);
  box-shadow: 0 10px 28px rgba(15, 40, 110, .14); margin-bottom: 1.1rem; }}
.hero .art {{ position: absolute; right: 0; top: 0; height: 100%; width: 62%;
  background: url("{_data_uri(_hero_art())}") right center / cover no-repeat; }}
.hero .txt {{ position: relative; z-index: 1; }}
.hero h1 {{ font-size: 1.85rem; font-weight: 800; color: {NAVY}; margin: 0; padding: 0; line-height: 1.2; }}
.hero p {{ margin: .35rem 0 0 0; color: #23345E; font-size: 1rem; }}
.hero .badge {{ position: relative; z-index: 1; filter: drop-shadow(0 6px 10px rgba(229,72,77,.35)); }}

/* Titres de section avec icône */
.sec {{ display: flex; align-items: center; gap: 10px; margin: .2rem 0 .6rem 0; }}
.sec span {{ font-size: 1.2rem; font-weight: 750; color: {NAVY}; }}
.sec.small span {{ font-size: 1.02rem; }}

/* Cartes blanches (conteneurs à bordure de Streamlit) */
div[data-testid="stVerticalBlockBorderWrapper"]:has(> div > div[data-testid="stVerticalBlock"]) ,
div[data-testid="stVerticalBlock"][class*="st-key-card"] {{
  background: #FFFFFF; border: 1px solid #E3EAF7 !important; border-radius: 16px;
  box-shadow: 0 6px 20px rgba(15, 40, 110, .06);
}}

/* Tuiles de chiffres clés */
.kpis {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(170px, 1fr)); gap: 14px; margin: .2rem 0 .6rem 0; }}
.kpi {{ background: #fff; border: 1px solid #E3EAF7; border-radius: 14px; padding: 14px 16px;
  display: flex; gap: 14px; align-items: center; box-shadow: 0 4px 14px rgba(15,40,110,.05); }}
.kpi .ic {{ width: 46px; height: 46px; border-radius: 12px; display: flex; align-items: center;
  justify-content: center; flex: none; }}
.kpi > div:last-child {{ min-width: 0; }}
.kpi .lb {{ font-size: .86rem; color: {MUTED}; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }}
.kpi .vl {{ font-size: 1.45rem; font-weight: 800; color: {TEXT}; line-height: 1.15; white-space: nowrap; }}
.kpi .sub {{ font-size: .78rem; color: {MUTED}; }}

/* Tableaux maison */
table.tbl {{ width: 100%; border-collapse: collapse; font-size: .92rem; background: #fff; }}
table.tbl th {{ background: {BLUE_LIGHT}; color: {NAVY}; text-align: right; font-weight: 700;
  padding: 9px 10px; border-bottom: 1px solid #D5E1F7; }}
table.tbl th:first-child, table.tbl td:first-child {{ text-align: left; }}
table.tbl td {{ padding: 8px 10px; border-bottom: 1px solid #EEF2FA; text-align: right; color: {TEXT}; white-space: nowrap; }}
table.tbl td:first-child {{ white-space: normal; min-width: 120px; }}
.tblwrap {{ overflow-x: auto; }}
table.tbl tr.best td {{ background: #F1F6FF; font-weight: 700; }}
.pill {{ display: inline-block; padding: 2px 10px; border-radius: 999px; font-size: .78rem;
  font-weight: 700; color: #fff; }}
.pill.ok {{ background: {GREEN}; }} .pill.ko {{ background: {RED}; }}

/* Alertes en direct */
.feed {{ list-style: none; margin: 0; padding: 0; }}
.feed li {{ display: flex; align-items: center; gap: 10px; padding: 7px 2px;
  border-bottom: 1px dashed #E6ECF7; font-size: .92rem; color: {TEXT}; }}
.feed .dot {{ width: 10px; height: 10px; border-radius: 50%; flex: none; }}
.feed .t {{ color: {MUTED}; font-variant-numeric: tabular-nums; min-width: 64px; }}
.note {{ color: {MUTED}; font-size: .82rem; }}

/* Graphiques sans barre d'outils Plotly ; menu Streamlit discret */
.modebar-container {{ display: none !important; }}
/* Boutons et barre de progression */
.stButton > button[kind="primary"], .stDownloadButton > button {{
  border-radius: 10px; font-weight: 700; }}
.stProgress > div > div > div > div {{
  background-image: repeating-linear-gradient(135deg, #2563EB 0 14px, #4F86FF 14px 28px); }}
</style>""", unsafe_allow_html=True)
    st.sidebar.markdown(f'<div class="side-motto">{icon("shield_check", "#BFD6FF", 34, 1.6)}'
                        f'<br>Protéger votre réseau,<br>notre priorité</div>',
                        unsafe_allow_html=True)


# ------------------------------------------------------------------ composants
def hero(title, subtitle):
    st.markdown(f'<div class="hero"><div class="art"></div><div class="badge">{_SHIELD_ALERT}</div>'
                f'<div class="txt"><h1>{html.escape(title)}</h1><p>{html.escape(subtitle)}</p></div></div>',
                unsafe_allow_html=True)


def section(title, icon_name, small=False):
    cls = "sec small" if small else "sec"
    st.markdown(f'<div class="{cls}">{icon(icon_name, BLUE, 22 if small else 26)}'
                f'<span>{html.escape(title)}</span></div>', unsafe_allow_html=True)


def kpis(items):
    """items : liste de (icône, libellé, valeur, couleur, sous-titre ou None)."""
    tiles = []
    for name, label, value, color, sub in items:
        sub_html = f'<div class="sub">{html.escape(sub)}</div>' if sub else ""
        tiles.append(f'<div class="kpi"><div class="ic" style="background:{color}1A">'
                     f'{icon(name, color, 24)}</div><div><div class="lb">{html.escape(label)}</div>'
                     f'<div class="vl">{html.escape(str(value))}</div>{sub_html}</div></div>')
    return f'<div class="kpis">{"".join(tiles)}</div>'


def table(df, best_row=None, raw_cols=()):
    """Tableau HTML simple. raw_cols : colonnes déjà en HTML (pastilles)."""
    head = "".join(f"<th>{html.escape(str(c))}</th>" for c in df.columns)
    rows = []
    for i, (_, r) in enumerate(df.iterrows()):
        cells = "".join(f"<td>{v if c in raw_cols else html.escape(str(v))}</td>"
                        for c, v in r.items())
        rows.append(f'<tr class="{"best" if i == best_row else ""}">{cells}</tr>')
    return (f'<div class="tblwrap"><table class="tbl"><thead><tr>{head}</tr></thead>'
            f'<tbody>{"".join(rows)}</tbody></table></div>')


def style_fig(fig, height=340, legend=True):
    """Même style pour tous les graphiques Plotly."""
    fig.update_layout(template="plotly_white", height=height, font=dict(family=FONT, color=TEXT, size=13),
                      margin=dict(l=10, r=10, t=40 if fig.layout.title.text else 16, b=10),
                      paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                      showlegend=legend,
                      legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
                      title_font=dict(size=15, color=NAVY))
    fig.update_xaxes(showgrid=False, linecolor="#C9D5EC")
    fig.update_yaxes(gridcolor="#E6ECF7", zeroline=False)
    return fig
