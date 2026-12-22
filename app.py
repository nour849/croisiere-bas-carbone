"""
SEAVIEW · Croisière bas carbone en Méditerranée occidentale — tableau de bord (Streamlit).

Onglets : Vue d'ensemble · Replay (course S0 contre l'optimum) · Battez le solveur · Mode crise ·
Scénarios · Graphe de connaissances · Navire · Conformité · Hypothèses.
Données : Neo4j (requêtes Cypher de neo4j_vers_modele.py) ou les CSV de datasets/.
Solveur : PLNE de modele_croisiere.py (PuLP + HiGHS), relancé à la demande.

Installation :  pip install -r requirements.txt
Lancer      :  streamlit run app.py      (thème : .streamlit/config.toml)
"""
import json
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import streamlit.components.v1 as components

import modele_croisiere as mc
import trajectoire as tj

ICI = Path(__file__).resolve().parent
DATA = mc.DATA
RES = ICI / "resultats"
HS_MAX = 2.5

# ------------------------------------------------------------------ palette (thème maritime sombre)
BG, TXT, MUTED = "#071A1F", "#E3F2F3", "#8FB3B8"
CYAN, AMBER, CORAL, GREEN, VIOLET, GREY = "#3FE0D0", "#F2B84B", "#FF7A66", "#7BE495", "#B39DFF", "#9AA9AE"
COUL_SC = {"S0": GREY, "S1": CYAN, "S2": AMBER, "S3": GREEN, "Perso": VIOLET}
FONT = dict(family="Inter, Segoe UI, sans-serif", color=TXT)

st.set_page_config(page_title="Seaview · croisière bas carbone", page_icon="⚓", layout="wide")

st.markdown("""
<style>
.stApp {background: radial-gradient(1400px 700px at 75% -15%, #12434A 0%, #0A262C 38%, #071A1F 70%) fixed;}
[data-testid="stHeader"] {background: transparent;}
[data-testid="stSidebar"] {background: #06161A; border-right: 1px solid rgba(94,234,212,.12);}
.block-container {padding-top: 1.2rem; max-width: 1500px;}
h1, h2, h3, h4 {color: #E3F2F3; letter-spacing: .01em;}
.stTabs [data-baseweb="tab-list"] {gap: 4px; background: rgba(10,35,41,.65); padding: 5px; border-radius: 999px;
  border: 1px solid rgba(94,234,212,.14); width: fit-content; flex-wrap: wrap;}
.stTabs [data-baseweb="tab"] {border-radius: 999px; padding: 6px 15px; color: #9CC3C7; height: auto; background: transparent;}
.stTabs [aria-selected="true"] {background: rgba(63,224,208,.18) !important; color: #E3F2F3 !important;}
.stTabs [data-baseweb="tab-highlight"], .stTabs [data-baseweb="tab-border"] {display: none;}
[data-testid="stVerticalBlockBorderWrapper"] {background: rgba(14,44,52,.55); border: 1px solid rgba(94,234,212,.14) !important;
  border-radius: 18px; backdrop-filter: blur(10px);}
.topbar {display:flex; justify-content:space-between; align-items:center; margin-bottom:.6rem;}
.brand {font-weight:700; letter-spacing:.18em; font-size:.85rem; color:#9CC3C7;}
.brand b {color:#3FE0D0;}
.pill {display:inline-block; padding:4px 12px; border-radius:999px; border:1px solid rgba(94,234,212,.22);
  background: rgba(10,35,41,.6); font-size:.78rem; color:#CFE6E8; margin-left:6px;}
.hero-title {font-size:2.2rem; font-weight:750; line-height:1.15; margin:.2rem 0 .1rem 0; color:#E9F6F7;}
.hero-sub {color:#8FB3B8; font-size:1rem; margin-bottom:.4rem;}
.kpi-label {font-size:.7rem; letter-spacing:.14em; text-transform:uppercase; color:#8FB3B8;}
.kpi-value {font-size:1.95rem; font-weight:680; color:#E9F6F7; line-height:1.15;}
.kpi-unit {font-size:.95rem; color:#8FB3B8; font-weight:400;}
.kpi-delta {font-size:.85rem; margin-top:2px;}
.good {color:#7BE495;} .bad {color:#FF8A7A;} .neutral {color:#8FB3B8;}
.chain {font-size:.95rem; color:#CFE6E8;} .chain b {color:#3FE0D0;}
.verdict {font-size:1.35rem; font-weight:700;}
.small {color:#8FB3B8; font-size:.85rem;}
</style>
""", unsafe_allow_html=True)


# ------------------------------------------------------------------ données fixes
regles = pd.read_csv(DATA / "regulations.csv")
zones = pd.read_csv(DATA / "weather_zones.csv").set_index("zone_id")
leg_zones = pd.read_csv(DATA / "leg_zones.csv")
mrv = pd.read_csv(DATA / "mrv.csv").iloc[0]
GEO = {}
_geo = next(iter(sorted(DATA.glob("legs_routes*.geojson*")) + sorted(ICI.glob("legs_routes*.geojson*"))), None)
if _geo is not None:
    for f in json.load(open(_geo, encoding="utf-8"))["features"]:
        GEO[(f["properties"]["from"], f["properties"]["to"])] = f["geometry"]["coordinates"]

POS_ETIQ = {"FRMRS": "top center", "ITGOA": "top left", "ITSPE": "middle right", "ITCVV": "middle right",
            "ITNAP": "bottom right", "FRAJA": "middle left", "ITCAG": "middle left", "TNLGN": "bottom center",
            "ITPMO": "top center", "ESBCN": "top left", "ESVLC": "middle left", "ESPMI": "top center",
            "ESIBZ": "bottom center"}


def nom(p):
    return mc.ports.loc[p, "name"]


def trace(i, j):
    if (i, j) in GEO:
        return GEO[(i, j)]
    if (j, i) in GEO:
        return GEO[(j, i)][::-1]
    return [[mc.ports.loc[i, "lon"], mc.ports.loc[i, "lat"]], [mc.ports.loc[j, "lon"], mc.ports.loc[j, "lat"]]]


def coords_route(route):
    pts = []
    for i, j in zip(route[:-1], route[1:]):
        pts += trace(i, j)
    return pts


def lire_csv(nom_fichier):
    racine = nom_fichier.removesuffix(".csv")
    for d in (RES, ICI / "resultat", DATA, ICI):
        trouves = sorted(d.glob(racine + "*.csv")) if d.exists() else []
        if trouves:
            return pd.read_csv(trouves[0])
    return None


def fmt(x, dec=0):
    return f"{x:,.{dec}f}".replace(",", " ").replace(".", ",")


def pct(x, ref):
    return 100 * (x / ref - 1)


JOURS = ["lundi", "mardi", "mercredi", "jeudi", "vendredi", "samedi", "dimanche"]
TICKS = [mc.T0.normalize() + pd.Timedelta(days=k) for k in range(1, 8)]
TICKTXT = [f"{JOURS[t.weekday()][:3]}. {t:%d/%m}" for t in TICKS]


def date_fr(ts, heure=True):
    return f"{JOURS[ts.weekday()]} {ts:%d/%m}" + (f" · {ts:%H:%M}" if heure else "")


def axe_jours(fig):
    fig.update_xaxes(tickvals=TICKS, ticktext=TICKTXT)
    return fig


# ------------------------------------------------------------------ mise en forme des figures
def style(fig, h=320, legend=True):
    fig.update_layout(height=h, paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", font=FONT,
                      margin=dict(l=10, r=10, t=30, b=10), showlegend=legend,
                      legend=dict(bgcolor="rgba(0,0,0,0)", font=dict(color=TXT)),
                      hoverlabel=dict(bgcolor="#0E2C34", font=dict(color=TXT)))
    fig.update_xaxes(gridcolor="rgba(255,255,255,.07)", zerolinecolor="rgba(255,255,255,.12)", color=MUTED)
    fig.update_yaxes(gridcolor="rgba(255,255,255,.07)", zerolinecolor="rgba(255,255,255,.12)", color=MUTED)
    return fig


def style_carte(fig, h=560, lon=(-2.5, 19.0), lat=(35.6, 45.2)):
    fig.update_geos(projection_type="mercator", lonaxis_range=list(lon), lataxis_range=list(lat), resolution=50,
                    showland=True, landcolor="#123239", showocean=True, oceancolor="#0A2026",
                    showcountries=True, countrycolor="#2B4D55", coastlinecolor="#3E6C75", showlakes=False,
                    showframe=False, bgcolor="rgba(0,0,0,0)")
    fig.update_layout(height=h, margin=dict(l=0, r=0, t=0, b=0), paper_bgcolor="rgba(0,0,0,0)", font=FONT,
                      legend=dict(yanchor="bottom", y=0.02, xanchor="right", x=0.99, bgcolor="rgba(7,26,31,.75)",
                                  bordercolor="rgba(94,234,212,.25)", borderwidth=1, font=dict(color=TXT, size=12)),
                      hoverlabel=dict(bgcolor="#0E2C34", font=dict(color=TXT)))
    return fig


def ajouter_route(fig, r, couleur, nom_trace, lueur=True, pointilles=False, largeur=3.2):
    pts = coords_route(r["route"])
    lon, lat = [p[0] for p in pts], [p[1] for p in pts]
    if lueur:                                                    # halo lumineux sous la route
        fig.add_trace(go.Scattergeo(lon=lon, lat=lat, mode="lines", line=dict(width=11, color=couleur),
                                    opacity=0.13, hoverinfo="skip", showlegend=False))
    fig.add_trace(go.Scattergeo(lon=lon, lat=lat, mode="lines", name=nom_trace, hoverinfo="skip",
                                line=dict(width=largeur, color=couleur, dash="dash" if pointilles else "solid")))


def ajouter_ports(fig, routes_vues=(), tous=True):
    escales = {}
    for r in routes_vues:
        for k, p in enumerate(r["route"][:-1]):
            escales.setdefault(p, k)
    P = mc.ports
    autres = [p for p in P.index if p not in escales] if tous else []
    if autres:
        fig.add_trace(go.Scattergeo(lon=P.loc[autres, "lon"], lat=P.loc[autres, "lat"], mode="markers+text",
                                    marker=dict(size=6, color="#4D7880"), text=[nom(p) for p in autres],
                                    textposition=[POS_ETIQ.get(p, "top right") for p in autres],
                                    textfont=dict(size=10, color="#6E9399"), hoverinfo="text", showlegend=False))
    vus = list(escales)
    if vus:
        fig.add_trace(go.Scattergeo(
            lon=P.loc[vus, "lon"], lat=P.loc[vus, "lat"], mode="markers+text", showlegend=False,
            marker=dict(size=11, color="#E9F6F7", line=dict(width=2, color=CYAN)),
            text=[f"<b>{nom(p)}</b>" for p in vus], textposition=[POS_ETIQ.get(p, "top right") for p in vus],
            textfont=dict(size=13, color=TXT), hoverinfo="text",
            hovertext=[f"{nom(p)} ({P.loc[p, 'country']}) · {P.loc[p, 'acces']} · "
                       f"{'UE' if mc.eu[p] else 'hors UE'}" for p in vus]))


def banniere_bateau(titre, sous_titre, chips):
    """Bandeau animé : paquebot de nuit et son reflet miroitant dans l'eau (SVG + CSS, dessin original)."""
    puces = "".join(f'<span class="chip">{c}</span>' for c in chips)
    html = f"""
<html><head><style>
  body {{margin:0; background:transparent; font-family: Inter, 'Segoe UI', sans-serif;}}
  .wrap {{position:relative; height:250px; border-radius:20px; overflow:hidden;
          border:1px solid rgba(94,234,212,.18); box-shadow: 0 10px 40px rgba(0,0,0,.35);}}
  svg {{position:absolute; inset:0; width:100%; height:100%;}}
  .txt {{position:absolute; left:34px; top:30px; color:#E9F6F7; max-width:46%;}}
  .brand {{font-size:12px; letter-spacing:.22em; color:#8FD9D2; font-weight:700;}}
  .t {{font-size:34px; font-weight:750; margin:8px 0 4px; line-height:1.1;}}
  .s {{font-size:14px; color:#9CC3C7;}}
  .chips {{margin-top:16px;}}
  .chip {{display:inline-block; margin:0 8px 8px 0; padding:6px 12px; border-radius:999px; font-size:13px;
          background:rgba(7,26,31,.55); border:1px solid rgba(94,234,212,.28); color:#E3F2F3; backdrop-filter:blur(6px);}}
  .bob {{animation: bob 5s ease-in-out infinite; transform-origin: 1020px 172px;}}
  .bob2 {{animation: bob2 5s ease-in-out infinite; transform-origin: 1020px 172px;}}
  @keyframes bob {{0%,100% {{transform: translateY(0) rotate(0deg);}} 50% {{transform: translateY(2.5px) rotate(.25deg);}}}}
  @keyframes bob2 {{0%,100% {{transform: translateY(0) rotate(0deg);}} 50% {{transform: translateY(-2.5px) rotate(-.25deg);}}}}
  .glint {{animation: glint 3.2s ease-in-out infinite;}}
  .glint:nth-child(2n) {{animation-duration: 4.1s; animation-delay: -1.3s;}}
  .glint:nth-child(3n) {{animation-duration: 2.7s; animation-delay: -.6s;}}
  @keyframes glint {{0%,100% {{opacity:.05; transform: translateX(0);}} 50% {{opacity:.75; transform: translateX(14px);}}}}
  .smoke {{animation: smoke 7s linear infinite; opacity:0; transform-box: fill-box; transform-origin: center;}}
  .smoke:nth-of-type(2) {{animation-delay: -2.3s;}} .smoke:nth-of-type(3) {{animation-delay: -4.6s;}}
  @keyframes smoke {{0% {{opacity:0; transform: translate(0,0) scale(.6);}} 20% {{opacity:.28;}}
                    100% {{opacity:0; transform: translate(-70px,-26px) scale(2.2);}}}}
</style></head><body><div class="wrap">
<svg viewBox="0 0 1400 250" preserveAspectRatio="xMidYMid slice" xmlns="http://www.w3.org/2000/svg">
  <defs>
    <linearGradient id="ciel" x1="0" y1="0" x2="0" y2="1">
      <stop offset="0" stop-color="#061418"/><stop offset=".55" stop-color="#0D3238"/><stop offset="1" stop-color="#1A5A60"/>
    </linearGradient>
    <linearGradient id="mer" x1="0" y1="0" x2="0" y2="1">
      <stop offset="0" stop-color="#0E3C42"/><stop offset="1" stop-color="#04161A"/>
    </linearGradient>
    <radialGradient id="lune" cx=".5" cy=".5" r=".5">
      <stop offset="0" stop-color="#E9FBF8" stop-opacity=".95"/><stop offset=".35" stop-color="#9FE8DF" stop-opacity=".35"/>
      <stop offset="1" stop-color="#3FE0D0" stop-opacity="0"/>
    </radialGradient>
    <linearGradient id="fondu" x1="0" y1="0" x2="0" y2="1">
      <stop offset="0" stop-color="#fff" stop-opacity=".55"/><stop offset=".75" stop-color="#fff" stop-opacity=".08"/>
      <stop offset="1" stop-color="#fff" stop-opacity="0"/>
    </linearGradient>
    <mask id="masque"><rect x="0" y="172" width="1400" height="80" fill="url(#fondu)"/></mask>
    <pattern id="hublots" width="9" height="7" patternUnits="userSpaceOnUse">
      <rect x="1.5" y="2" width="4.5" height="2.6" rx="1" fill="#FFD98A"/>
    </pattern>
    <pattern id="hublots2" width="12" height="7" patternUnits="userSpaceOnUse">
      <rect x="2" y="2" width="6" height="2.6" rx="1" fill="#BFF3EC"/>
    </pattern>
    <filter id="miroir" x="-5%" y="-20%" width="110%" height="140%">
      <feTurbulence type="fractalNoise" baseFrequency="0.006 0.11" numOctaves="2" seed="7" result="bruit">
        <animate attributeName="baseFrequency" dur="7s" repeatCount="indefinite"
                 values="0.006 0.11;0.009 0.15;0.006 0.11"/>
      </feTurbulence>
      <feDisplacementMap in="SourceGraphic" in2="bruit" scale="16" xChannelSelector="R" yChannelSelector="G"/>
      <feGaussianBlur stdDeviation="0.6"/>
    </filter>
    <g id="paquebot">
      <path d="M770 147 L1262 147 L1246 160 L1226 174 L812 174 L786 162 Z" fill="#0A1E24" stroke="#2D6C73" stroke-width="1.2"/>
      <rect x="790" y="154" width="452" height="3" fill="#3FE0D0" opacity=".85"/>
      <path d="M792 126 L1228 126 L1244 147 L788 147 Z" fill="#E8F1F1"/>
      <rect x="800" y="131" width="420" height="10" fill="url(#hublots)"/>
      <path d="M812 106 L1196 106 L1214 126 L806 126 Z" fill="#DCE8E8"/>
      <rect x="820" y="111" width="380" height="10" fill="url(#hublots)"/>
      <path d="M842 88 L1168 88 L1184 106 L836 106 Z" fill="#CFDFE0"/>
      <rect x="850" y="92" width="320" height="10" fill="url(#hublots2)"/>
      <path d="M896 72 L1130 72 L1150 88 L890 88 Z" fill="#C2D6D8"/>
      <rect x="904" y="76" width="230" height="8" fill="url(#hublots)"/>
      <path d="M1150 88 L1196 88 L1204 98 L1150 98 Z" fill="#26525A"/>
      <path d="M990 72 L996 44 L1046 44 L1052 72 Z" fill="#3B6E75" stroke="#8FC9C9" stroke-width="1"/>
      <rect x="994" y="52" width="54" height="6" fill="#3FE0D0"/>
      <rect x="930" y="60" width="4" height="12" fill="#9FBFC2"/><rect x="1080" y="62" width="4" height="10" fill="#9FBFC2"/>
      <circle cx="1252" cy="150" r="2.2" fill="#7BE495"/><circle cx="784" cy="150" r="2.2" fill="#FF7A66"/>
    </g>
  </defs>
  <rect width="1400" height="172" fill="url(#ciel)"/>
  <g fill="#E9FBF8" opacity=".6">
    <circle cx="640" cy="28" r=".9"/><circle cx="720" cy="52" r=".7"/><circle cx="1320" cy="34" r="1"/>
    <circle cx="1190" cy="20" r=".8"/><circle cx="880" cy="24" r=".7"/><circle cx="560" cy="64" r=".6"/>
    <circle cx="1360" cy="78" r=".7"/><circle cx="760" cy="16" r="1"/>
  </g>
  <circle cx="690" cy="58" r="70" fill="url(#lune)"/><circle cx="690" cy="58" r="13" fill="#F2FFFC"/>
  <path d="M0 160 Q120 150 240 158 T480 156 T700 160 L700 172 L0 172 Z" fill="#0A2A2F" opacity=".7"/>
  <rect y="172" width="1400" height="78" fill="url(#mer)"/>
  <g class="smoke-g">
    <circle class="smoke" cx="1010" cy="40" r="9" fill="#CFE6E8"/>
    <circle class="smoke" cx="1016" cy="38" r="8" fill="#CFE6E8"/>
    <circle class="smoke" cx="1022" cy="40" r="7" fill="#CFE6E8"/>
  </g>
  <g class="bob"><use href="#paquebot"/></g>
  <g mask="url(#masque)"><g filter="url(#miroir)"><g transform="translate(0 344) scale(1 -1)"><g class="bob2"><use href="#paquebot"/></g></g></g></g>
  <g stroke="#BFF3EC" stroke-linecap="round">
    <line class="glint" x1="645" y1="182" x2="735" y2="182" stroke-width="1.6"/>
    <line class="glint" x1="665" y1="192" x2="713" y2="192" stroke-width="1.2"/>
    <line class="glint" x1="632" y1="203" x2="746" y2="203" stroke-width="1.4"/>
    <line class="glint" x1="678" y1="216" x2="700" y2="216" stroke-width="1"/>
    <line class="glint" x1="660" y1="229" x2="722" y2="229" stroke-width="1"/>
    <line class="glint" x1="860" y1="186" x2="910" y2="186" stroke-width="1"/>
    <line class="glint" x1="1040" y1="198" x2="1120" y2="198" stroke-width="1"/>
    <line class="glint" x1="930" y1="212" x2="980" y2="212" stroke-width="1"/>
    <line class="glint" x1="420" y1="190" x2="470" y2="190" stroke-width="1"/>
    <line class="glint" x1="210" y1="206" x2="250" y2="206" stroke-width="1"/>
  </g>
  <path d="M1262 172 Q1300 176 1360 174" stroke="#BFF3EC" stroke-width="1" fill="none" opacity=".35"/>
</svg>
<div class="txt"><div class="brand">⚓ SEAVIEW · RECHERCHE OPÉRATIONNELLE</div>
<div class="t">{titre}</div><div class="s">{sous_titre}</div><div class="chips">{puces}</div></div>
</div></body></html>"""
    if hasattr(st, "iframe"):                 # Streamlit récent
        st.iframe(html, height=262)
    else:
        components.html(html, height=262)


def kpi(label, valeur, unite="", delta=None, sens_bon=-1, note=None):
    """Carte chiffre clé ; sens_bon = -1 si une baisse est bonne."""
    d = ""
    if delta is not None:
        cl = "neutral" if abs(delta) < 0.05 else ("good" if delta * sens_bon > 0 else "bad")
        d = f'<div class="kpi-delta {cl}">{"▼" if delta < 0 else "▲"} {fmt(abs(delta), 1)} % vs itinéraire réel</div>'
    n = f'<div class="small">{note}</div>' if note else ""
    st.markdown(f'<div class="kpi-label">{label}</div><div class="kpi-value">{valeur} '
                f'<span class="kpi-unit">{unite}</span></div>{d}{n}', unsafe_allow_html=True)


def sparkline(series, couleurs, h=70):
    fig = go.Figure()
    for (x, y, nm), c in zip(series, couleurs):
        fig.add_trace(go.Scatter(x=x, y=y, mode="lines", line=dict(width=2, color=c), name=nm, hoverinfo="skip",
                                 fill="tozeroy" if c == CYAN else None, fillcolor="rgba(63,224,208,.10)"))
    fig.update_layout(height=h, margin=dict(l=0, r=0, t=0, b=0), showlegend=False,
                      paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)")
    fig.update_xaxes(visible=False)
    fig.update_yaxes(visible=False)
    st.plotly_chart(fig, width="stretch", config={"displayModeBar": False})


# ------------------------------------------------------------------ météo en direct (Open-Meteo Marine, sans clé)
def points_par_zone(n=4):
    """Points en mer de chaque zone, pris sur les tracés searoute (donc jamais à terre)."""
    pts = {z: set() for z in zones.index}
    for coords in GEO.values():
        for lon, lat in coords[::2]:
            for z, b in zones.iterrows():
                if b.lon_min <= lon <= b.lon_max and b.lat_min <= lat <= b.lat_max:
                    pts[z].add((round(lat, 2), round(lon, 2)))
    out = []
    for z, l in pts.items():
        l = sorted(l)
        if l:
            for i in sorted(set(np.linspace(0, len(l) - 1, min(n, len(l))).round().astype(int))):
                out.append((z, l[i]))
    return tuple(out)


@st.cache_data(ttl=3600, show_spinner=False)
def houle_prevue(pts, annee=None):
    """Houle maximale (m) par zone et par jour, une seule requête pour tous les points :
    prévision des 7 prochains jours, ou (annee) semaine du 7 au 14 août de cette année (réanalyse ERA5-Ocean)."""
    url = ("https://marine-api.open-meteo.com/v1/marine?latitude=" + ",".join(str(p[1][0]) for p in pts)
           + "&longitude=" + ",".join(str(p[1][1]) for p in pts) + "&daily=wave_height_max&timezone=Europe%2FParis"
           + (f"&models=era5_ocean&start_date={annee}-08-07&end_date={annee}-08-14" if annee else "&forecast_days=7"))
    with urllib.request.urlopen(url, timeout=20) as f:
        data = json.load(f)
    if isinstance(data, dict):
        data = [data]
    jours = data[0]["daily"]["time"]
    tab = {}
    for (z, _), d in zip(pts, data):
        for k, v in enumerate(d["daily"]["wave_height_max"]):
            if v is not None:
                tab[(z, k)] = max(tab.get((z, k), 0.0), float(v))
    hs = pd.DataFrame([[tab.get((z, k), np.nan) for k in range(len(jours))] for z in zones.index],
                      index=zones.index, columns=jours)
    return hs.dropna(how="all").dropna(axis=1, how="all")


# ------------------------------------------------------------------ barre latérale : données et scénario
with st.sidebar:
    st.markdown('<div class="brand">⚓ <b>SEAVIEW</b> · RO</div>', unsafe_allow_html=True)
    st.caption("MSC Seaview · 7–14 août 2026 · départ Marseille")
    st.subheader("Données")
    avec_neo4j = st.toggle("Lire les données dans Neo4j", value=False,
                           help="Sans Neo4j, l'application lit les mêmes données dans les CSV.")
    session_neo4j = None
    if avec_neo4j:
        uri = st.text_input("Adresse", "bolt://localhost:7687")
        mdp = st.text_input("Mot de passe Neo4j", type="password")
        if mdp:
            try:
                from neo4j import GraphDatabase
                import neo4j_vers_modele as nv

                @st.cache_resource(show_spinner=False)
                def connecter(uri_, mdp_):
                    drv = GraphDatabase.driver(uri_, auth=("neo4j", mdp_))
                    drv.verify_connectivity()
                    return drv

                session_neo4j = connecter(uri, mdp).session()
                if st.session_state.get("charge") != uri:
                    nv.charger_depuis_neo4j(session_neo4j)
                    st.session_state["charge"] = uri
                st.success("Connecté : données lues par Cypher (Q1 à Q5).")
            except Exception as e:
                st.error(f"Connexion impossible ({type(e).__name__}). Données lues dans les CSV.")
                session_neo4j = None
    SOURCE = "Neo4j" if session_neo4j else "CSV"

    st.subheader("Météo")
    choix_meteo = st.radio("Houle utilisée par le modèle", ["Août 2026 (données du projet)",
                                                          "Août d’une autre année (archives ERA5)",
                                                          "Prévision en direct (Open-Meteo)"])
    annee_meteo = st.selectbox("Année", list(range(2025, 2015, -1))) if choix_meteo.startswith("Août d’une") else None
    meteo_live = not choix_meteo.startswith("Août 2026")
    seuil = st.slider("Seuil de houle (m)", 1.0, 5.0, HS_MAX, 0.1,
                      help="Un trajet qui traverse une zone où la houle dépasse ce seuil est interdit (contrainte C9).")

    st.subheader("Itinéraire")
    with st.form("scenario"):
        choix = st.radio("Scénario", ["S0 – réel", "S1 – optimisé 2026", "S2 – carbone cher",
                                      "S3 – horizon 2030", "Personnalisé"], index=1)
        s0_ref = mc.evaluer_s0()
        eps = st.slider("Temps à quai minimal ε (h)", 40.0, 70.0, float(round(s0_ref["berth"], 1)), 0.5)
        n_esc = st.select_slider("Nombre d'escales", options=[4, 5, 6], value=5)
        st.markdown("**Personnalisé**")
        prix_perso = st.slider("Prix du carbone (€/t CO₂)", 50, 300, 82, 1)
        branch_perso = st.checkbox("Branchement électrique à quai (ports UE à quai)")
        st.form_submit_button("Calculer l'itinéraire", type="primary", width="stretch")


@st.cache_data(show_spinner=False)
def _resoudre(scen, eps_, n_, eua, source, ordre=None, interdits=None, sans_ports=None, attrait=None, score_min=None):
    return mc.resoudre(scen, eps=eps_, N=n_, eua=eua, ordre=list(ordre) if ordre else None,
                       arcs_interdits=set(interdits or ()), interdire=tuple(sans_ports or ()),
                       attrait=dict(attrait) if attrait else None, score_min=score_min)


# ---------------- météo : houle par zone (août 2026 ou prévision) -> trajets interdits -> tous les calculs
HS_ZONE, METEO_TXT, HS_PREV, METEO_SRC = zones.hs_max_m.to_dict(), "août 2026", None, "CSV"
if meteo_live:
    try:
        HS_PREV = houle_prevue(points_par_zone(), annee_meteo)
        HS_ZONE = {**HS_ZONE, **HS_PREV.max(axis=1).to_dict()}
        j0, j1 = pd.Timestamp(HS_PREV.columns[0]), pd.Timestamp(HS_PREV.columns[-1])
        METEO_TXT = f"août {annee_meteo} (ERA5)" if annee_meteo else f"en direct ({j0:%d/%m}–{j1:%d/%m})"
    except Exception as e:
        st.sidebar.warning(f"Open-Meteo injoignable ({type(e).__name__}) : houle d’août 2026 utilisée.")
        meteo_live = False
if session_neo4j:                                   # chaîne réelle : API -> nœuds WeatherZone -> requête Q3
    etat = ("live", METEO_TXT, round(sum(HS_ZONE.values()), 2)) if meteo_live else ("aout",)
    if st.session_state.get("meteo_neo4j") != etat:
        if meteo_live:
            nv.ecrire_meteo(session_neo4j, HS_ZONE, pd.Timestamp.now().strftime("%Y-%m-%d %H:%M"),
                            source=f"Open-Meteo Marine, {METEO_TXT}")
        else:
            nv.retablir_meteo(session_neo4j)
        st.session_state["meteo_neo4j"] = etat
    METEO_INTERDITS = nv.trajets_houle(session_neo4j, seuil)
    METEO_SRC = "Neo4j (Q3)"
else:
    lz_ = leg_zones[leg_zones.zone_id.map(lambda z: HS_ZONE.get(z, 0) > seuil)]
    METEO_INTERDITS = set(zip(lz_.from_locode, lz_.to_locode))
Z_FERMEES_METEO = [z for z in zones.index if HS_ZONE.get(z, 0) > seuil]


def carte_houle():
    """Carte de chaleur : houle maximale prévue par zone et par jour (Open-Meteo)."""
    hs = HS_PREV
    jours_fr = [f"{JOURS[pd.Timestamp(j).weekday()][:3]}. {pd.Timestamp(j):%d/%m}" for j in hs.columns]
    fig = go.Figure(go.Heatmap(
        z=hs.values, x=jours_fr, y=[zones.loc[z, "name"].split(",")[0] for z in hs.index],
        zmin=0, zmax=5.0, text=[["" if np.isnan(v) else f"{v:.1f} m".replace(".", ",") for v in row]
                                for row in hs.values],
        texttemplate="%{text}", textfont=dict(size=12),
        colorscale=[[0, "#0A2A30"], [min(seuil / 5, .98) * 0.7, "#1F7A7A"], [min(seuil / 5, .98), "#F2B84B"], [1, CORAL]],
        colorbar=dict(title="m", tickfont=dict(color=MUTED)),
        hovertemplate="%{y} · %{x} : %{z:.1f} m<extra></extra>"))
    style(fig, 230, legend=False)
    fig.update_yaxes(autorange="reversed", showgrid=False)
    fig.update_xaxes(showgrid=False)
    st.plotly_chart(fig, width="stretch", config={"displayModeBar": False})


def resoudre(scen, eps_, n_, eua, source, ordre=None, interdits=None, sans_ports=None, attrait=None, score_min=None):
    """Toujours avec les trajets fermés par la météo (en plus de ceux de la crise)."""
    tout = tuple(sorted(set(interdits or ()) | METEO_INTERDITS))
    return _resoudre(scen, eps_, n_, eua, source, ordre=ordre, interdits=tout, sans_ports=sans_ports,
                     attrait=attrait, score_min=score_min)


@st.cache_data(show_spinner=False)
def evaluer_s0(source):
    return mc.evaluer_s0()


@st.cache_data(show_spinner=False)
def cumuls(r_key, _r):
    return tj.cumuls(_r)


s0 = evaluer_s0(SOURCE)
cle = choix.split(" ")[0]
if cle == "S0":
    r, scen, eua, etiquette = s0, "S0", None, "Itinéraire réel (S0)"
else:
    if cle == "Personnalisé":
        scen, eua, cle = ("S3" if branch_perso else "S1"), float(prix_perso), "Perso"
        etiquette = f"Personnalisé · {prix_perso} €/t" + (" · branchement à quai" if branch_perso else "")
    else:
        scen, eua = cle, None
        etiquette = {"S1": "Optimisé · règles 2026", "S2": "Optimisé · carbone cher (138 €/t)",
                     "S3": "Optimisé · horizon 2030"}[cle]
    with st.spinner("Le solveur cherche le meilleur itinéraire (HiGHS, ≈ 10 s)…"):
        r = resoudre(scen, eps, n_esc, eua, SOURCE)
COUL = COUL_SC.get(cle, VIOLET)

# ------------------------------------------------------------------ en-tête
st.markdown(f"""
<div class="topbar"><div class="brand">⚓ <b>SEAVIEW</b> · CROISIÈRE BAS CARBONE</div>
<div><span class="pill">7–14 août 2026</span><span class="pill">Départ Marseille</span>
<span class="pill">Données : {SOURCE}</span><span class="pill">Météo : {METEO_TXT}</span>
<span class="pill">Carbone : {fmt(r['eua'], 1)} €/t</span></div></div>
""", unsafe_allow_html=True)

if r["status"] == "Optimal":
    banniere_bateau("Croisière bas carbone", f"MSC Seaview · 7–14 août 2026 · Marseille · {etiquette}",
                    [f"CO₂ {fmt(r['co2'])} t ({fmt(pct(r['co2'], s0['co2']), 1)} %)",
                     f"Coût {fmt(r['cost'] / 1000)} k€", f"{len(r['route']) - 2} escales · {fmt(r['dist'])} milles"])

if Z_FERMEES_METEO:
    st.warning("Météo " + METEO_TXT + " : houle au-dessus de " + fmt(seuil, 1) + " m dans "
               + ", ".join(zones.loc[z, "name"] for z in Z_FERMEES_METEO)
               + f" → {len(METEO_INTERDITS)} trajets interdits dans tous les calculs (source : {METEO_SRC}).")
s0_bloques = [e for e in zip(s0["route"][:-1], s0["route"][1:]) if e in METEO_INTERDITS]
if s0_bloques:
    st.info("L’itinéraire réel (S0) traverse une zone fermée : " + ", ".join(f"{nom(i)} → {nom(j)}" for i, j in s0_bloques) + ".")

if r["status"] != "Optimal":
    if "Z1" in Z_FERMEES_METEO:
        st.error("Aucune croisière possible : la houle ferme le golfe du Lion, que traversent tous les départs de "
                 "Marseille. Il faudrait décaler le départ. Relevez le seuil de houle ou repassez en « Août 2026 ».")
    else:
        st.error(f"Aucun itinéraire possible ({r['status']}) avec ε = {eps} h et {n_esc} escales"
                 + (" et la météo actuelle" if Z_FERMEES_METEO else "")
                 + ". Baissez ε, le nombre d'escales, ou relevez le seuil de houle.")
    if HS_PREV is not None:
        with st.container(border=True):
            st.markdown("**🛰️ Houle prévue (Open-Meteo Marine)**")
            carte_houle()
    st.stop()

def emissions_df(res):
    """CO₂ (t) par étape : chaque trajet (navigation + attente) et chaque escale."""
    lignes = {}
    for (h0, h1, e, det, f, *_x) in tj.segments(res):
        lab = f"🏙️ {nom(det[0])}" if e == "escale" else f"{nom(det[0])} → {nom(det[1])}"
        typ = "escale" if e == "escale" else "mer"
        lignes.setdefault((lab, typ), 0.0)
        lignes[(lab, typ)] += mc.CF * f * (h1 - h0)
    return pd.DataFrame([dict(etape=k[0], type=k[1], co2_t=v) for k, v in lignes.items()])


def programme_df(res):
    """Programme exportable : une ligne par trajet et par escale."""
    rows = []
    for (h0, h1, e, det, f, kap, el) in tj.segments(res):
        rows.append({"debut": (mc.T0 + pd.Timedelta(hours=h0)).strftime("%Y-%m-%d %H:%M"),
                     "fin": (mc.T0 + pd.Timedelta(hours=h1)).strftime("%Y-%m-%d %H:%M"),
                     "etat": e, "lieu": nom(det[0]) if e == "escale" else f"{nom(det[0])} → {nom(det[1])}",
                     "vitesse_noeuds": round(det[2], 1) if e != "escale" else "", "duree_h": round(h1 - h0, 2),
                     "carburant_t": round(f * (h1 - h0), 2), "co2_t": round(mc.CF * f * (h1 - h0), 2),
                     "part_ets": kap})
    return pd.DataFrame(rows)


c_r, c_0 = cumuls(("r", cle, eps, n_esc, r["eua"]), r), cumuls(("s0",), s0)

onglets = st.tabs(["🧭 Vue d'ensemble", "▶️ Replay", "🎮 Battez le solveur", "🌪️ Mode crise", "🏛️ Attrait",
                   "🔀 Scénarios", "🕸️ Graphe", "🚢 Navire", "⚠️ Conformité", "📝 Hypothèses"])

# ================================================================== 1. VUE D'ENSEMBLE
with onglets[0]:
    gauche, droite = st.columns([2.15, 1])
    with gauche:
        st.markdown(f'<div class="hero-title">{etiquette}</div>'
                    f'<div class="hero-sub">{len(r["route"]) - 2} escales · {fmt(r["dist"])} milles · '
                    f'{fmt(r["berth"], 1)} h à quai · la route réelle de MSC en pointillés</div>', unsafe_allow_html=True)
        fig = go.Figure()
        for zid, z in zones.iterrows():
            ferme = zid in Z_FERMEES_METEO
            hz = HS_ZONE.get(zid, z.hs_max_m)
            fig.add_trace(go.Scattergeo(lon=[z.lon_min, z.lon_max, z.lon_max, z.lon_min, z.lon_min],
                                        lat=[z.lat_min, z.lat_min, z.lat_max, z.lat_max, z.lat_min], mode="lines",
                                        fill="toself",
                                        fillcolor="rgba(255,122,102,.16)" if ferme else "rgba(63,224,208,.035)",
                                        line=dict(width=1.3 if ferme else 1, dash="dot",
                                                  color=CORAL if ferme else "rgba(63,224,208,.18)"),
                                        hoverinfo="text", showlegend=False,
                                        text=f"{z['name']} · houle max {fmt(hz, 1)} m ({METEO_TXT})"
                                             + (" · FERMÉE" if ferme else "")))
            if meteo_live:
                fig.add_trace(go.Scattergeo(lon=[(z.lon_min + z.lon_max) / 2], lat=[z.lat_max - 0.35], mode="text",
                                            text=[f"🌊 {fmt(hz, 1)} m"], showlegend=False, hoverinfo="skip",
                                            textfont=dict(size=12, color=CORAL if ferme else "#8FD9D2")))
        if cle != "S0":
            ajouter_route(fig, s0, GREY, "Réel MSC (S0)", lueur=False, pointilles=True, largeur=2)
        ajouter_route(fig, r, COUL, etiquette)
        ajouter_ports(fig, [r])
        st.plotly_chart(style_carte(fig, 560), width="stretch", config={"displayModeBar": False})
    with droite:
        st.markdown('<div class="hero-sub" style="margin-top:.9rem">La semaine en chiffres</div>', unsafe_allow_html=True)
        with st.container(border=True):
            kpi("CO₂ émis", fmt(r["co2"]), "t", pct(r["co2"], s0["co2"]))
            sparkline([(c_0.date, c_0.co2, "S0"), (c_r.date, c_r.co2, "itinéraire")], [GREY, CYAN])
        with st.container(border=True):
            kpi("Coût carburant + carbone", fmt(r["cost"] / 1000), "k€", pct(r["cost"], s0["cost"]))
            sparkline([(c_0.date, c_0.cout, "S0"), (c_r.date, c_r.cout, "itinéraire")], [GREY, CYAN])
        a1, a2 = st.columns(2)
        with a1:
            with st.container(border=True):
                kpi("Temps à quai", fmt(r["berth"], 1), "h", note=f"réel : {fmt(s0['berth'], 1)} h")
        with a2:
            with st.container(border=True):
                kpi("Distance", fmt(r["dist"]), "milles", note=f"réel : {fmt(s0['dist'])}")

    st.markdown('<div class="chain">' + " → ".join(f"<b>{nom(p)}</b>" if k not in (0, len(r["route"]) - 1)
                                                   else nom(p) for k, p in enumerate(r["route"])) + "</div>",
                unsafe_allow_html=True)
    b1, b2 = st.columns([2.15, 1])
    with b1:
        with st.container(border=True):
            st.markdown("**La semaine heure par heure**")
            couleurs_etat = {"mer": CYAN, "attente": "#2E6F78", "escale": AMBER}
            libelle = {"mer": "en mer", "attente": "attente (charge hôtel seule)", "escale": "escale"}
            fig = go.Figure()
            for nom_r, rr, y in [("Réel (S0)", s0, "Réel"), (etiquette, r, "Affiché")]:
                for (h0, h1, e, det, *_x) in tj.segments(rr):
                    txt = nom(det[0]) if e == "escale" else f"{nom(det[0])} → {nom(det[1])}, {det[2]:.1f} nd"
                    fig.add_trace(go.Bar(y=[y], x=[(h1 - h0) * 3.6e6], base=[(mc.T0 + pd.Timedelta(hours=h0))],
                                         orientation="h", marker=dict(color=couleurs_etat[e],
                                                                      line=dict(width=1, color=BG)),
                                         name=libelle[e], legendgroup=e, showlegend=False,
                                         text=nom(det[0])[:10] if e == "escale" and h1 - h0 >= 9.5 else "",
                                         textposition="inside", insidetextanchor="middle", textangle=0,
                                         constraintext="none",
                                         textfont=dict(color="#1B1B1B", size=11),
                                         hovertext=f"{libelle[e]} · {txt} · {h1 - h0:.1f} h", hoverinfo="text"))
            for e, c in couleurs_etat.items():
                fig.add_trace(go.Bar(y=[None], x=[None], marker_color=c, name=libelle[e], showlegend=True))
            fig.update_layout(barmode="overlay", bargap=0.35, xaxis=dict(type="date"),
                              legend=dict(orientation="h", y=1.18, x=0))
            st.plotly_chart(axe_jours(style(fig, 230)), width="stretch", config={"displayModeBar": False})
    with b2:
        with st.container(border=True):
            st.markdown("**Où partent les euros**")
            parts = [("Carburant", r["cost_fuel"], CYAN), ("Quotas ETS", r["cost_ets"], AMBER),
                     ("Électricité à quai", r["cost_elec"], GREEN)]
            parts = [p for p in parts if p[1] > 0]
            fig = go.Figure(go.Pie(labels=[p[0] for p in parts], values=[p[1] / 1000 for p in parts], hole=0.68,
                                   marker=dict(colors=[p[2] for p in parts], line=dict(color=BG, width=3)),
                                   textinfo="percent", hovertemplate="%{label} : %{value:.0f} k€<extra></extra>"))
            fig.add_annotation(text=f"<b>{fmt(r['cost'] / 1000)}</b><br>k€", showarrow=False,
                               font=dict(size=20, color=TXT))
            st.plotly_chart(style(fig, 230), width="stretch", config={"displayModeBar": False})

    e1, e2 = st.columns([1, 2.15])
    with e1:
        with st.container(border=True):
            pax = int(mc.ship["pax_double"])
            kg = r["co2"] * 1000 / (pax * 7)
            kpi("CO₂ par passager et par nuit", fmt(kg), "kg", pct(r["co2"], s0["co2"]),
                note=f"réel : {fmt(s0['co2'] * 1000 / (pax * 7))} kg · {fmt(pax)} passagers (occupation double), 7 nuits")
        with st.container(border=True):
            st.markdown("**Télécharger la fiche itinéraire**")
            prog = programme_df(r)
            st.download_button("⬇️ Programme et émissions (CSV)", prog.to_csv(index=False, sep=";").encode("utf-8-sig"),
                               file_name=f"itineraire_{cle}.csv", mime="text/csv", width="stretch")
            resume = pd.DataFrame([{"scénario": etiquette, "escales": " → ".join(nom(p) for p in r["route"]),
                                    "distance_milles": round(r["dist"], 1), "temps_a_quai_h": round(r["berth"], 1),
                                    "co2_t": round(r["co2"], 1), "cout_eur": round(r["cost"]),
                                    "cout_carburant_eur": round(r["cost_fuel"]), "cout_ets_eur": round(r["cost_ets"]),
                                    "cout_electricite_eur": round(r["cost_elec"]), "prix_carbone_eur_t": r["eua"],
                                    "meteo": METEO_TXT, "seuil_houle_m": seuil}])
            st.download_button("⬇️ Chiffres clés (CSV)", resume.to_csv(index=False, sep=";").encode("utf-8-sig"),
                               file_name=f"resume_{cle}.csv", mime="text/csv", width="stretch")
    with e2:
        with st.container(border=True):
            st.markdown("**Où le CO₂ est-il émis ?** (trajet par trajet et à quai)")
            em = emissions_df(r)
            fig = go.Figure(go.Bar(y=em.etape, x=em.co2_t, orientation="h",
                                   marker_color=[AMBER if t == "escale" else CYAN for t in em.type],
                                   text=[f"{fmt(v)} t" for v in em.co2_t], textposition="outside",
                                   hovertemplate="%{y} : %{x:.1f} t CO₂<extra></extra>"))
            fig.update_yaxes(autorange="reversed")
            fig.update_layout(xaxis_title="t CO₂")
            st.plotly_chart(style(fig, 300, legend=False), width="stretch", config={"displayModeBar": False})
            st.caption("Bleu : en mer (attente comprise) ; ambre : à quai (charge hôtel, ou 0 si branché).")

# ================================================================== 2. REPLAY
with onglets[1]:
    st.markdown('<div class="hero-title">La course de la semaine</div>'
                '<div class="hero-sub">Les deux paquebots partent ensemble de Marseille le 7 août à 18 h. '
                'Appuyez sur ▶ : les compteurs suivent heure par heure le carburant, le CO₂ et les euros.</div>',
                unsafe_allow_html=True)
    adv_lab = st.radio("Adversaire", ["Réel MSC (S0)", "S1 – optimisé 2026", "S2 – carbone cher", "S3 – horizon 2030"],
                       horizontal=True, index=0 if cle != "S0" else 1)
    adv_cle = adv_lab.split(" ")[0]
    adv = s0 if adv_lab.startswith("Réel") else resoudre(adv_cle, float(s0["berth"]), 5, None, SOURCE)
    adv_col = COUL_SC["S0"] if adv_lab.startswith("Réel") else COUL_SC[adv_cle]
    joueurs = [(etiquette, r, COUL), (adv_lab, adv, adv_col)]
    PAS = 2.0
    pos = [tj.positions(rr, trace, PAS) for _, rr, _ in joueurs]
    cum = [tj.cumuls(rr, PAS) for _, rr, _ in joueurs]
    hs = cum[0].h.values

    fig = go.Figure()
    for (nm, rr, c) in joueurs:                                       # routes complètes, discrètes
        pts = coords_route(rr["route"])
        fig.add_trace(go.Scattergeo(lon=[p[0] for p in pts], lat=[p[1] for p in pts], mode="lines",
                                    line=dict(width=1.5, color=c, dash="dot"), opacity=0.35,
                                    hoverinfo="skip", showlegend=False))
    ajouter_ports(fig, [r, adv], tous=False)
    n_fixes = len(fig.data)
    for (nm, rr, c), P in zip(joueurs, pos):                          # sillages + navires (animés)
        fig.add_trace(go.Scattergeo(lon=[P[0][0]], lat=[P[0][1]], mode="lines", line=dict(width=3.5, color=c),
                                    showlegend=False, hoverinfo="skip"))
    for (nm, rr, c), P in zip(joueurs, pos):
        fig.add_trace(go.Scattergeo(lon=[P[0][0]], lat=[P[0][1]], mode="markers", name=nm,
                                    marker=dict(size=16, color=c, symbol="circle", line=dict(width=3, color="#E9F6F7"))))

    def panneau(k):
        lignes = [f"<b>{date_fr(mc.T0 + pd.Timedelta(hours=float(hs[k])))}</b>"]
        for (nm, rr, c), C in zip(joueurs, cum):
            row = C.iloc[k]
            lignes.append(f"<span style='color:{c}'>●</span> {nm[:28]} : <b>{fmt(row.co2)} t CO₂</b> · "
                          f"{fmt(row.cout / 1000)} k€ · {row.etat} ({row.lieu})")
        d = cum[1].iloc[k].co2 - cum[0].iloc[k].co2
        lignes.append(f"Écart : <b>{fmt(abs(d))} t CO₂</b> {'en faveur de l’itinéraire affiché' if d >= 0 else 'en faveur de l’adversaire'}")
        return [dict(text="<br>".join(lignes), x=0.01, y=0.99, xref="paper", yref="paper", xanchor="left",
                     yanchor="top", showarrow=False, align="left", bgcolor="rgba(7,26,31,.82)",
                     bordercolor="rgba(94,234,212,.3)", borderwidth=1, borderpad=10, font=dict(size=13, color=TXT))]

    frames = []
    for k in range(len(hs)):
        data = []
        for P in pos:
            sl = P[:k + 1]
            data.append(go.Scattergeo(lon=[p[0] for p in sl], lat=[p[1] for p in sl]))
        for P in pos:
            data.append(go.Scattergeo(lon=[P[k][0]], lat=[P[k][1]]))
        frames.append(go.Frame(data=data, traces=list(range(n_fixes, n_fixes + 4)), name=str(k),
                               layout=dict(annotations=panneau(k))))
    fig.frames = frames
    fig.update_geos(domain=dict(y=[0.1, 1]))
    fig.update_layout(annotations=panneau(0), updatemenus=[dict(
        type="buttons", direction="left", showactive=False, x=0.0, y=0.02, xanchor="left", yanchor="bottom",
        bgcolor="#0E2C34",
        font=dict(color=TXT), bordercolor="rgba(94,234,212,.4)",
        buttons=[dict(label="▶ Lancer", method="animate",
                      args=[None, dict(frame=dict(duration=110, redraw=True), fromcurrent=True, transition=dict(duration=0))]),
                 dict(label="❚❚ Pause", method="animate",
                      args=[[None], dict(frame=dict(duration=0, redraw=False), mode="immediate")])])],
        sliders=[dict(active=0, x=0.22, len=0.78, y=0.07, yanchor="top", pad=dict(t=0), currentvalue=dict(visible=False),
                      font=dict(color=MUTED, size=9), bgcolor="#0E2C34", activebgcolor=CYAN,
                      steps=[dict(method="animate", label=(mc.T0 + pd.Timedelta(hours=float(h))).strftime("%d/%m %Hh")
                                  if k % 12 == 0 else "",
                                  args=[[str(k)], dict(mode="immediate", frame=dict(duration=0, redraw=True))])
                             for k, h in enumerate(hs)])])
    style_carte(fig, 660)
    fig.update_layout(legend=dict(yanchor="top", y=0.99, xanchor="right", x=0.99))
    st.plotly_chart(fig, width="stretch")

    with st.container(border=True):
        st.markdown("**CO₂ cumulé au fil de la semaine**")
        fig = go.Figure()
        for (nm, rr, c), C in zip(joueurs, cum):
            fig.add_trace(go.Scatter(x=C.date, y=C.co2, name=nm, mode="lines", line=dict(width=3, color=c)))
        fin = [C.co2.iloc[-1] for C in cum]
        fig.add_annotation(x=cum[0].date.iloc[-1], y=max(fin), text=f"écart final : {fmt(abs(fin[1] - fin[0]))} t",
                           showarrow=False, yshift=14, xanchor="right", font=dict(color=TXT))
        fig.update_layout(yaxis_title="t CO₂", legend=dict(orientation="h", y=1.12))
        st.plotly_chart(axe_jours(style(fig, 280)), width="stretch", config={"displayModeBar": False})

# ================================================================== 3. BATTEZ LE SOLVEUR
with onglets[2]:
    st.markdown('<div class="hero-title">Battez le solveur</div>'
                '<div class="hero-sub">Composez votre croisière : choisissez les escales <b>dans l’ordre</b>. '
                'Le modèle calcule les meilleurs jours, horaires et vitesses pour votre ordre, avec les mêmes règles '
                'que l’optimum : au moins 50,5 h à quai (comme MSC), quotas de Palma et d’Ibiza, fenêtres horaires.</div>',
                unsafe_allow_html=True)
    eps_jeu = float(s0["berth"])
    cands = [p for p in mc.P]
    g1, g2 = st.columns([1.3, 1])
    with g1:
        with st.container(border=True):
            ordre = st.multiselect("Vos escales, dans l’ordre de visite (3 à 6)", cands, format_func=nom,
                                   max_selections=6, placeholder="Cliquez les ports un par un…")
            st.markdown('<div class="chain">Marseille → ' + " → ".join(f"<b>{nom(p)}</b>" for p in ordre)
                        + (" → Marseille" if ordre else "") + "</div>", unsafe_allow_html=True)
            jouer = st.button("⚓ Lancer ma croisière", type="primary", disabled=len(ordre) < 3)
    with g2:
        with st.container(border=True):
            st.markdown("**Règles du jeu**")
            st.markdown("- coût = carburant + quotas carbone (82,3 €/t)\n- Palma : seulement le 9/08 ; Ibiza : arrivée "
                        "≥ 11 h 30, pas le 13/08\n- arrivée 7–13 h, départ ≤ 23 h, une escale par jour\n"
                        "- retour à Marseille le 14/08 à 9 h")

    if jouer or st.session_state.get("ordre_joue") == ordre and ordre:
        st.session_state["ordre_joue"] = ordre
        with st.spinner("Le solveur optimise vos jours et vos vitesses…"):
            moi = resoudre("S1", eps_jeu, len(ordre), None, SOURCE, ordre=tuple(ordre))
            best = resoudre("S1", eps_jeu, len(ordre), None, SOURCE)
        if moi["status"] != "Optimal":
            seq = [mc.O] + ordre + [mc.O]
            d = sum(mc.dist[(i, j)] for i, j in zip(seq[:-1], seq[1:]))
            t_min = d / 18 + 8 * len(ordre)
            souple = resoudre("S1", None, len(ordre), None, SOURCE, ordre=tuple(ordre))
            if t_min > mc.T:
                raison = (f"trop loin : {fmt(d)} milles. Même à 18 nœuds avec des escales de 8 h, il faudrait "
                          f"{fmt(t_min)} h, plus que les 159 h de la croisière.")
            elif souple["status"] == "Optimal":
                raison = ("le calendrier tient, mais pas avec 50,5 h à quai : les trajets sont trop longs. "
                          "Essayez des ports plus proches les uns des autres.")
            else:
                raison = ("calendrier impossible : vérifiez Palma (seulement le 9/08, donc en 1re ou 2e escale), "
                          "Ibiza (pas le 13/08), et qu’il y a assez de jours pour une escale par jour.")
            st.error(f"Croisière impossible — {raison}")
        else:
            ecart = pct(moi["cost"], best["cost"])
            if ecart < 0.05:
                verdict, coul_v = "🏆 Vous égalez le solveur !", GREEN
            elif ecart < 3:
                verdict, coul_v = "🥈 Presque ! Moins de 3 % au-dessus de l’optimum.", CYAN
            elif moi["cost"] < s0["cost"]:
                verdict, coul_v = "🥉 Vous battez l’itinéraire réel de MSC, mais pas le solveur.", AMBER
            else:
                verdict, coul_v = "⚓ Le solveur gagne largement — et MSC aussi.", CORAL
            st.markdown(f'<div class="verdict" style="color:{coul_v}">{verdict}</div>', unsafe_allow_html=True)
            k1, k2, k3, k4 = st.columns(4)
            with k1:
                with st.container(border=True):
                    kpi("Votre coût", fmt(moi["cost"] / 1000), "k€", note=f"{fmt(ecart, 1)} % au-dessus de l’optimum")
            with k2:
                with st.container(border=True):
                    kpi("Optimum du solveur", fmt(best["cost"] / 1000), "k€",
                        note=" → ".join(nom(p)[:9] for p in best["route"][1:-1]))
            with k3:
                with st.container(border=True):
                    kpi("Votre CO₂", fmt(moi["co2"]), "t", note=f"optimum : {fmt(best['co2'])} t")
            with k4:
                with st.container(border=True):
                    kpi("Réel MSC (S0)", fmt(s0["cost"] / 1000), "k€",
                        note=("vous faites mieux ✔" if moi["cost"] < s0["cost"] else "MSC fait mieux"))
            fig = go.Figure()
            ajouter_route(fig, best, CYAN, "Optimum du solveur")
            ajouter_route(fig, moi, AMBER, "Votre croisière", pointilles=True)
            ajouter_ports(fig, [moi, best])
            st.plotly_chart(style_carte(fig, 480), width="stretch", config={"displayModeBar": False})
            st.caption(f"Votre route : {fmt(moi['dist'])} milles, {fmt(moi['berth'], 1)} h à quai, vitesses "
                       f"{', '.join(f'{v:.1f}' for v in moi['legs'].v)} nœuds. Chaque mille en plus coûte du carburant "
                       "et des quotas : c’est presque toujours la distance qui fait la différence.")

# ================================================================== 4. MODE CRISE
LEGS_BONIF = {k for k, c in GEO.items() if any(41.15 < p[1] < 41.5 and 8.9 < p[0] < 9.55 for p in c)}
LEGS_BONIF |= {(j, i) for (i, j) in LEGS_BONIF}
with onglets[3]:
    st.markdown('<div class="hero-title">Mode crise</div>'
                '<div class="hero-sub">Déclenchez un imprévu : le graphe dit quels trajets ou ports deviennent '
                'interdits, et le solveur recalcule la croisière (règles de l’itinéraire affiché).</div>',
                unsafe_allow_html=True)
    with st.container(border=True):
        st.markdown("**🛰️ Météo réelle (Open-Meteo)**")
        if HS_PREV is None:
            st.markdown('<div class="small">Choisissez dans la barre latérale « Prévision en direct » ou « Août d’une autre '
                        'année » : la houle Open-Meteo est alors utilisée par tous les calculs (et écrite dans Neo4j si '
                        'connecté).</div>', unsafe_allow_html=True)
        else:
            carte_houle()
            st.markdown(("**Zones fermées par la météo :** " + ", ".join(zones.loc[z, "name"] for z in Z_FERMEES_METEO))
                        if Z_FERMEES_METEO else f"Aucune zone au-dessus de {fmt(seuil, 1)} m : navigation possible partout.")
            st.caption(f"Houle maximale par jour, {METEO_TXT} (Open-Meteo Marine, 20 points en mer). Déjà prise en compte "
                       f"dans tous les onglets ; trajets interdits lus par {METEO_SRC}. "
                       + ("Prévision des 7 prochains jours, pas la semaine de la croisière. " if not annee_meteo else
                          "Réanalyse ERA5-Ocean (maille 0,5°) de la même semaine d’août. ")
                       + "Données : Open-Meteo (CC BY 4.0).")
        with st.expander("📅 Comparer les semaines du 7 au 14 août, de 2016 à 2025 (archives ERA5)"):
            if st.button("Charger 10 ans d’archives"):
                lignes = {}
                with st.spinner("10 requêtes à Open-Meteo…"):
                    for an in range(2016, 2026):
                        try:
                            lignes[an] = houle_prevue(points_par_zone(), an).max(axis=1)
                        except Exception:
                            pass
                st.session_state["archives"] = pd.DataFrame(lignes)
            arch = st.session_state.get("archives")
            if arch is not None and not arch.empty:
                fig = go.Figure(go.Heatmap(
                    z=arch.values, x=[str(c) for c in arch.columns],
                    y=[zones.loc[z, "name"].split(",")[0] for z in arch.index], zmin=0, zmax=5.0,
                    text=[["" if np.isnan(v) else f"{v:.1f}".replace(".", ",") for v in row] for row in arch.values],
                    texttemplate="%{text}",
                    colorscale=[[0, "#0A2A30"], [min(seuil / 5, .98) * 0.7, "#1F7A7A"], [min(seuil / 5, .98), "#F2B84B"],
                                [1, CORAL]], colorbar=dict(title="m", tickfont=dict(color=MUTED)),
                    hovertemplate="%{y} · août %{x} : %{z:.1f} m<extra></extra>"))
                style(fig, 240, legend=False)
                fig.update_yaxes(autorange="reversed", showgrid=False)
                fig.update_xaxes(showgrid=False, type="category")
                st.plotly_chart(fig, width="stretch", config={"displayModeBar": False})
                n_ferme = int((arch.max(axis=0) > seuil).sum())
                n_lion = int((arch.loc["Z1"] > seuil).sum()) if "Z1" in arch.index else 0
                st.markdown(f"Sur {arch.shape[1]} mois d’août, **{n_ferme}** ont au moins une zone au-dessus de "
                            f"{fmt(seuil, 1)} m, dont **{n_lion}** avec le golfe du Lion fermé (départ impossible). "
                            "Choisissez une année dans la barre latérale pour rejouer la croisière avec sa météo.")
            elif arch is not None:
                st.warning("Archives Open-Meteo injoignables.")

    m1, m2, m3 = st.columns(3)
    with m1:
        with st.container(border=True):
            st.markdown("**🌬️ Tempête / mistral**")
            z_fermees = st.multiselect("Zones fermées à la navigation", list(zones.index),
                                       format_func=lambda z: zones.loc[z, "name"])
    with m2:
        with st.container(border=True):
            st.markdown("**⛔ Détroit fermé**")
            bonif = st.toggle("Bouches de Bonifacio fermées", help=f"{len(LEGS_BONIF) // 2} trajets passent par le détroit")
    with m3:
        with st.container(border=True):
            st.markdown("**🪧 Grève dans un port**")
            greve = st.multiselect("Ports fermés", [p for p in mc.P], format_func=nom)
    declencher = st.button("🌪️ Déclencher la crise", type="primary", disabled=not (z_fermees or bonif or greve))

    if declencher or st.session_state.get("crise") == (tuple(z_fermees), bonif, tuple(greve)) and (z_fermees or bonif or greve):
        st.session_state["crise"] = (tuple(z_fermees), bonif, tuple(greve))
        lz = leg_zones[leg_zones.zone_id.isin(z_fermees)]
        interdits = set(zip(lz.from_locode, lz.to_locode)) | (LEGS_BONIF if bonif else set())
        sc_ref = scen if cle != "S0" else "S1"
        ref_r = r if cle != "S0" else resoudre("S1", eps, n_esc, None, SOURCE)
        with st.spinner("Le solveur contourne la crise…"):
            rc = resoudre(sc_ref, eps, n_esc, eua, SOURCE, interdits=tuple(sorted(interdits)), sans_ports=tuple(greve))
        fig = go.Figure()
        for zid in z_fermees:
            z = zones.loc[zid]
            fig.add_trace(go.Scattergeo(lon=[z.lon_min, z.lon_max, z.lon_max, z.lon_min, z.lon_min],
                                        lat=[z.lat_min, z.lat_min, z.lat_max, z.lat_max, z.lat_min], mode="lines",
                                        fill="toself", fillcolor="rgba(255,122,102,.16)",
                                        line=dict(width=1.5, color=CORAL), name=f"fermé : {z['name']}",
                                        hoverinfo="name"))
        bloques = [e for e in zip(ref_r["route"][:-1], ref_r["route"][1:]) if e in interdits
                   or e[0] in greve or e[1] in greve]
        ajouter_route(fig, ref_r, GREY, "Itinéraire avant la crise", lueur=False, pointilles=True, largeur=2)
        for (i, j) in bloques:
            pts = trace(i, j)
            fig.add_trace(go.Scattergeo(lon=[p[0] for p in pts], lat=[p[1] for p in pts], mode="lines",
                                        line=dict(width=5, color=CORAL), name="trajet bloqué",
                                        showlegend=(i, j) == bloques[0]))
        if rc["status"] == "Optimal":
            ajouter_route(fig, rc, CYAN, "Nouvel itinéraire")
            ajouter_ports(fig, [rc])
            c1, c2, c3, c4 = st.columns(4)
            for col, lab, v1, v0, u, div in [(c1, "Coût de la crise", rc["cost"], ref_r["cost"], "k€", 1000),
                                             (c2, "CO₂", rc["co2"], ref_r["co2"], "t", 1),
                                             (c3, "Distance", rc["dist"], ref_r["dist"], "milles", 1),
                                             (c4, "Temps à quai", rc["berth"], ref_r["berth"], "h", 1)]:
                with col:
                    with st.container(border=True):
                        dv = (v1 - v0) / div
                        st.markdown(f'<div class="kpi-label">{lab}</div><div class="kpi-value">'
                                    f'{"+" if dv >= 0 else "−"}{fmt(abs(dv), 1 if u == "h" else 0)} '
                                    f'<span class="kpi-unit">{u}</span></div><div class="small">'
                                    f'{fmt(v1 / div, 1 if u == "h" else 0)} {u} contre {fmt(v0 / div, 1 if u == "h" else 0)}</div>',
                                    unsafe_allow_html=True)
            st.markdown('<div class="chain">Nouvel itinéraire : ' + " → ".join(f"<b>{nom(p)}</b>" for p in rc["route"])
                        + "</div>", unsafe_allow_html=True)
        else:
            ajouter_ports(fig, [ref_r])
            msg = "Aucune croisière possible avec cette crise."
            if "Z1" in z_fermees:
                msg += " Tous les départs de Marseille traversent le golfe du Lion : il faudrait décaler le départ."
            st.error(msg)
        st.plotly_chart(style_carte(fig, 520), width="stretch", config={"displayModeBar": False})
        st.caption(f"{len(interdits)} trajets interdits par la crise (sur 156), {len(greve)} port(s) fermé(s). "
                   "Dans Neo4j, c’est la requête Q3 (relations CROSSES vers une WeatherZone) qui fournit ces trajets au solveur.")

# ================================================================== 4 bis. ATTRAIT TOURISTIQUE
NOTES_EX = {"ESBCN": 5, "ITCVV": 5, "ITNAP": 4, "ESPMI": 4, "ITPMO": 4, "ESIBZ": 4, "ITSPE": 4, "ESVLC": 4,
            "ITGOA": 3, "FRAJA": 3, "ITCAG": 3, "TNLGN": 3}
with onglets[4]:
    st.markdown('<div class="hero-title">Et si on tenait compte de l’attrait des escales ?</div>'
                '<div class="hero-sub">Le modèle de base compte toutes les heures à quai pareil : il choisit donc des ports '
                'proches. Ici, chaque port reçoit une note (1 à 5) et l’itinéraire doit être <b>au moins aussi attractif</b> '
                'que celui de MSC : score = Σ note × heures d’escale. À 100 %, l’itinéraire le moins cher (S1) suffit déjà, '
                'en répartissant autrement ses heures d’escale ; au-delà, le solveur change de ports.</div>', unsafe_allow_html=True)
    t1, t2 = st.columns([1, 1.5])
    with t1:
        with st.container(border=True):
            st.markdown("**Notes des ports** (exemple à adapter, pas une donnée sourcée)")
            notes_df = pd.DataFrame([{"Port": nom(p), "Note": NOTES_EX.get(p, 3)} for p in mc.P])
            notes_ed = st.data_editor(notes_df, hide_index=True, width="stretch", disabled=["Port"], key="notes",
                                      column_config={"Note": st.column_config.NumberColumn(min_value=1, max_value=5,
                                                                                           step=1, format="%d ⭐")})
            notes = {p: int(n) for p, n in zip(mc.P, notes_ed["Note"])}
    with t2:
        score0 = sum(notes.get(c.port, 3) * c.s for c in s0["calls"].itertuples())
        with st.container(border=True):
            exig = st.slider("Exigence : score d’attrait minimal, en % de l’itinéraire réel", 70, 140, 110, 5)
            st.markdown(f'<div class="small">Score de l’itinéraire réel : {fmt(score0)} points·h → minimum demandé : '
                        f'<b>{fmt(score0 * exig / 100)}</b> points·h.</div>', unsafe_allow_html=True)
            go_attrait = st.button("🏛️ Optimiser avec l’attrait", type="primary")
            courbe = st.button("Tracer le prix de l’attrait (4 exigences, ≈ 1 min)")
        cle_notes = tuple(sorted(notes.items()))
        if go_attrait or st.session_state.get("attrait") == (cle_notes, exig):
            st.session_state["attrait"] = (cle_notes, exig)
            with st.spinner("Le solveur cherche l’itinéraire le moins cher assez attractif…"):
                ra = resoudre("S1", float(s0["berth"]), 5, None, SOURCE, attrait=cle_notes, score_min=score0 * exig / 100)
                rb = resoudre("S1", float(s0["berth"]), 5, None, SOURCE, attrait=cle_notes, score_min=score0)
            if ra["status"] != "Optimal":
                st.error("Aucun itinéraire n’atteint ce score avec les règles actuelles : baissez l’exigence.")
            else:
                sc = lambda rr: sum(notes.get(c.port, 3) * c.s for c in rr["calls"].itertuples())
                a1, a2, a3 = st.columns(3)
                for col, lab, rr, c in [(a1, "Aussi attractif que le réel (100 %)", rb, CYAN),
                                        (a2, f"Exigence {exig} %", ra, VIOLET),
                                        (a3, "Réel MSC", s0, GREY)]:
                    with col:
                        with st.container(border=True):
                            st.markdown(f'<div class="kpi-label" style="color:{c}">{lab}</div><div class="kpi-value">'
                                        f'{fmt(rr["cost"] / 1000)} <span class="kpi-unit">k€</span></div><div class="small">'
                                        f'{fmt(rr["co2"])} t CO₂ · score {fmt(sc(rr))}</div><div class="small">'
                                        + " · ".join(nom(p) for p in rr["route"][1:-1]) + "</div>", unsafe_allow_html=True)
                dk, dc = (ra["cost"] - rb["cost"]) / 1000, ra["co2"] - rb["co2"]
                if dk < 0.05:
                    st.markdown("**Aucun surcoût à ce niveau** par rapport à un itinéraire aussi attractif que le réel.")
                else:
                    st.markdown(f"**Prix de l’attrait : +{fmt(dk, 1)} k€ et +{fmt(dc)} t de CO₂** par rapport à "
                                f"un itinéraire aussi attractif que le réel, pour un score de {fmt(sc(ra))}. Par rapport au réel MSC : "
                                f"{fmt(pct(ra['cost'], s0['cost']), 1)} % de coût, {fmt(pct(ra['co2'], s0['co2']), 1)} % de CO₂.")
    if "ra" in dir() and st.session_state.get("attrait") and ra.get("status") == "Optimal":
        fig = go.Figure()
        ajouter_route(fig, s0, GREY, "Réel MSC (S0)", lueur=False, pointilles=True, largeur=2)
        ajouter_route(fig, rb, CYAN, "Aussi attractif que le réel", lueur=False, largeur=2.2)
        ajouter_route(fig, ra, VIOLET, "Avec attrait")
        ajouter_ports(fig, [ra, rb])
        st.plotly_chart(style_carte(fig, 480), width="stretch", config={"displayModeBar": False})
    if courbe:
        pts = []
        with st.spinner("4 résolutions…"):
            for ex in [100, 110, 120, 130]:
                rr = resoudre("S1", float(s0["berth"]), 5, None, SOURCE, attrait=tuple(sorted(notes.items())),
                              score_min=score0 * ex / 100)
                if rr["status"] == "Optimal":
                    pts.append((ex, rr["cost"] / 1000, rr["co2"], " · ".join(nom(p)[:8] for p in rr["route"][1:-1])))
        if pts:
            with st.container(border=True):
                st.markdown("**Le prix de l’attrait** : coût minimal selon l’exigence")
                fig = go.Figure(go.Scatter(x=[p[0] for p in pts], y=[p[1] for p in pts], mode="lines+markers",
                                           line=dict(color=VIOLET, width=3), marker=dict(size=10),
                                           customdata=[p[3] for p in pts],
                                           hovertemplate="%{x} % : %{y:.0f} k€<br>%{customdata}<extra></extra>"))
                fig.add_hline(y=s0["cost"] / 1000, line_dash="dot", line_color=GREY,
                              annotation_text="coût de l’itinéraire réel", annotation_font_color=MUTED)
                fig.update_layout(xaxis_title="Exigence d’attrait (% du réel)", yaxis_title="k€")
                st.plotly_chart(style(fig, 300, legend=False), width="stretch", config={"displayModeBar": False})
                st.caption("C’est un deuxième front de Pareto : chaque point d’attrait en plus se paie en euros et en CO₂. "
                           "Les notes sont un exemple : la compagnie mettrait les siennes (satisfaction clients, recettes à terre).")

# ================================================================== 5. SCÉNARIOS
with onglets[5]:
    scen_tab, front, sweep = lire_csv("resultats_scenarios.csv"), lire_csv("front_epsilon.csv"), lire_csv("balayage_prix_carbone.csv")
    if scen_tab is None or front is None or sweep is None:
        st.warning(f"Fichiers de résultats introuvables : mettez-les dans {RES} ou lancez `python precalculer.py`.")
    else:
        st.markdown('<div class="hero-title">Quatre futurs pour une croisière</div>'
                    '<div class="hero-sub">Même temps à quai que l’itinéraire réel (50,5 h), règles et prix différents. '
                    'Résultats précalculés avec la météo d’août 2026.</div>',
                    unsafe_allow_html=True)
        ref0 = scen_tab.set_index("scen").loc["S0"]
        cols = st.columns(len(scen_tab))
        noms = {"S0": "Réel MSC", "S1": "Optimisé 2026", "S2": "Carbone cher", "S3": "Horizon 2030"}
        for col, (_, row) in zip(cols, scen_tab.iterrows()):
            with col:
                with st.container(border=True):
                    st.markdown(f'<div class="kpi-label" style="color:{COUL_SC[row.scen]}">{row.scen} · '
                                f'{noms[row.scen]}</div><div class="kpi-value">{fmt(row.co2_t)} '
                                f'<span class="kpi-unit">t CO₂</span></div>'
                                f'<div class="small">{fmt(row.cout_eur / 1000)} k€ · {fmt(row.eua, 1)} €/t · '
                                f'{fmt(row.dist_nm)} milles</div>'
                                f'<div class="kpi-delta {"good" if row.co2_t < ref0.co2_t else "neutral"}">'
                                f'{"—" if row.scen == "S0" else f"{fmt(pct(row.co2_t, ref0.co2_t), 1)} % de CO₂"}</div>'
                                f'<div class="small">{row.route.replace(" → ", " · ")}</div>', unsafe_allow_html=True)
        p1, p2 = st.columns(2)
        for colonne, (champ, div, titre) in zip([p1, p2], [("cout_eur", 1000, "Coût carburant + carbone (k€)"),
                                                            ("co2_t", 1, "CO₂ émis (t)")]):
            with colonne:
                with st.container(border=True):
                    st.markdown(f"**{titre} selon le temps à quai imposé**")
                    fig = go.Figure()
                    for sc in ["S1", "S2", "S3"]:
                        f = front[(front.scen_req == sc) & (front.status == "Optimal")].sort_values("eps")
                        fig.add_trace(go.Scatter(x=f.eps, y=f[champ] / div, mode="lines+markers", name=sc,
                                                 line=dict(color=COUL_SC[sc], width=2.5),
                                                 marker=dict(symbol=["circle-open" if x else "circle" for x in f.tunis], size=9),
                                                 customdata=f.route, hovertemplate="ε = %{x} h : %{y:.0f}<br>%{customdata}<extra></extra>"))
                    fig.add_trace(go.Scatter(x=[ref0.quai_h], y=[ref0[champ] / div], mode="markers+text", name="S0",
                                             marker=dict(symbol="star", size=17, color="#E9F6F7"), text=["réel"],
                                             textposition="top center"))
                    fig.update_layout(xaxis_title="ε (h)", legend=dict(orientation="h", y=-0.25))
                    st.plotly_chart(style(fig, 330), width="stretch", config={"displayModeBar": False})
        st.caption("Cercle vide : la solution passe par Tunis (hors UE). L’étoile (réel) est au-dessus des courbes : "
                   "à temps à quai égal, on peut faire moins cher et moins émetteur.")
        with st.container(border=True):
            st.markdown("**Et si le carbone coûtait plus cher ?** (règles 2026, ε = 50,5 h)")
            prix = st.slider("Prix du quota carbone (€/t CO₂)", 80, 300, 138, 1, key="prix_sens")
            s = sweep[sweep.status == "Optimal"].sort_values("eua_req")
            proche = s.iloc[(s.eua_req - prix).abs().argmin()]
            fig = go.Figure()
            fig.add_vrect(x0=120, x1=130, fillcolor=AMBER, opacity=0.12, line_width=0,
                          annotation_text="bascule vers Tunis", annotation_font_color=AMBER)
            fig.add_trace(go.Scatter(x=s.eua_req, y=s.co2_t, mode="lines+markers", line=dict(color=CYAN, width=3, shape="hv"),
                                     marker=dict(symbol=["circle-open" if x else "circle" for x in s.tunis], size=10),
                                     customdata=s.route, hovertemplate="%{x} €/t : %{y:.0f} t<br>%{customdata}<extra></extra>"))
            fig.add_vline(x=prix, line_color=AMBER, line_width=2)
            fig.update_layout(xaxis_title="€/t CO₂", yaxis_title="CO₂ de l’optimum (t)")
            st.plotly_chart(style(fig, 300, legend=False), width="stretch", config={"displayModeBar": False})
            st.markdown(f"À {proche.eua_req:.0f} €/t : **{proche.route}** — {fmt(proche.co2_t)} t CO₂, "
                        f"{fmt(proche.cout_eur / 1000)} k€. Paradoxe : un carbone plus cher peut faire **augmenter** "
                        "les émissions (détour par Tunis, hors UE, où l’ETS ne compte qu’à 50 %). Résultat fragile : "
                        "le gain n’est que de 4 k€ sur 660 k€.")
        rob = lire_csv("robustesse.csv")
        with st.container(border=True):
            st.markdown("**Robustesse : et si nos hypothèses étaient fausses ?** (Monte-Carlo)")
            if rob is None:
                st.caption("Lancez `python robustesse.py` (≈ 10 min) pour produire resultats/robustesse.csv.")
            else:
                ok = rob[rob.status == "Optimal"]
                p_tun = ok.tunis.mean()
                q5, q95 = ok.cout_eur.quantile([0.05, 0.95]) / 1000
                r1, r2, r3 = st.columns(3)
                with r1:
                    kpi("Tirages", fmt(len(ok)), "", note="distances ×1,00–1,08 · carburant ±15 % · carbone 80–160 €/t")
                with r2:
                    kpi("Probabilité de passer par Tunis", fmt(100 * p_tun), "%")
                with r3:
                    kpi("Coût de l’optimum (90 % des cas)", f"{fmt(q5)}–{fmt(q95)}", "k€")
                fig = go.Figure()
                for tun, c, lab in [(False, CYAN, "sans Tunis"), (True, AMBER, "par Tunis")]:
                    d = ok[ok.tunis == tun]
                    fig.add_trace(go.Scatter(x=d.prix_carbone, y=(d.facteur_distance - 1) * 100, mode="markers", name=lab,
                                             marker=dict(size=11, color=c, line=dict(width=1, color=BG)),
                                             customdata=d.route, hovertemplate="%{x:.0f} €/t · distances +%{y:.1f} %"
                                                                               "<br>%{customdata}<extra></extra>"))
                fig.update_layout(xaxis_title="Prix du carbone tiré (€/t)", yaxis_title="Distances allongées de (%)",
                                  legend=dict(orientation="h", y=1.1))
                st.plotly_chart(style(fig, 320), width="stretch", config={"displayModeBar": False})
                st.caption("Chaque point est un monde possible. Tunis n’apparaît que si le carbone est cher ET que les "
                           "distances restent proches de searoute : le détour n’est pas un résultat robuste, l’itinéraire "
                           "Italie–Corse l’est.")

# ================================================================== 6. GRAPHE
with onglets[6]:
    st.markdown('<div class="hero-title">Le graphe derrière l’itinéraire</div>'
                '<div class="hero-sub">Ce que Neo4j sait sur la croisière affichée : chaque trajet, ses ports, '
                'les zones météo qu’il traverse et les règles qui s’y appliquent. Survolez les nœuds.</div>',
                unsafe_allow_html=True)
    legs_r = list(zip(r["route"][:-1], r["route"][1:]))
    ports_r = list(dict.fromkeys(r["route"]))
    zones_r = sorted({z for (i, j) in legs_r for z in leg_zones[(leg_zones.from_locode == i)
                                                               & (leg_zones.to_locode == j)].zone_id})
    regs_port = {c: [p for p in str(ps).split(";") if p in ports_r]
                 for c, ps in zip(regles.code, regles.ports.fillna(""))}
    regs_r = ["ECA_MED_SOX"] + sorted({("ETS_UE_UE" if mc.eu[i] and mc.eu[j] else "ETS_HORS_UE") for i, j in legs_r}) \
        + sorted(c for c, ps in regs_port.items() if ps and c not in ("ETS_UE_UE", "ETS_HORS_UE", "ECA_MED_SOX"))
    N = {}
    def placer(cle_n, x, y, lab, typ, info):
        N[cle_n] = (x, y, lab, typ, info)
    placer("ship", 0, 0, "MSC Seaview", "Ship", f"{mc.ship['gt']:,} GT · {mc.ship['loa_m']:.0f} m")
    placer("route", 1, 0, cle, "Route", f"{fmt(r['cost'] / 1000)} k€ · {fmt(r['co2'])} t CO₂")
    for k, (i, j) in enumerate(legs_r):
        y = (len(legs_r) - 1) / 2 - k
        l = r["legs"].iloc[k]
        placer(("leg", k), 2.2, y * 1.1, f"{fmt(l.d, 1)} nm", "Leg", f"{nom(i)} → {nom(j)} · {l.v:.1f} nd · κ = {l.kappa}")
    for k, p in enumerate(ports_r):
        placer(("port", p), 3.6, ((len(ports_r) - 1) / 2 - k) * 1.25, nom(p), "Port",
               f"{mc.ports.loc[p, 'country']} · {mc.ports.loc[p, 'acces']} · {'UE' if mc.eu[p] else 'hors UE'}")
    for k, z in enumerate(zones_r):
        placer(("zone", z), 1.4, -2.6 - k * 0.9, zones.loc[z, "name"].split(",")[0][:16], "WeatherZone",
               f"houle max {zones.loc[z, 'hs_max_m']} m")
    for k, c in enumerate(regs_r):
        placer(("reg", c), 5.0, ((len(regs_r) - 1) / 2 - k) * 1.0, c, "Regulation",
               regles.set_index("code").loc[c, "name"] if c in set(regles.code) else c)
    E = [("ship", "route", "ASSIGNED_TO")]
    for k, (i, j) in enumerate(legs_r):
        E += [("route", ("leg", k), "HAS_LEG"), (("leg", k), ("port", i), "DEPARTS_FROM"),
              (("leg", k), ("port", j), "ARRIVES_AT"), (("leg", k), ("reg", "ECA_MED_SOX"), "SUBJECT_TO"),
              (("leg", k), ("reg", "ETS_UE_UE" if mc.eu[i] and mc.eu[j] else "ETS_HORS_UE"), "SUBJECT_TO")]
        for z in leg_zones[(leg_zones.from_locode == i) & (leg_zones.to_locode == j)].zone_id:
            E.append((("leg", k), ("zone", z), "CROSSES"))
    for c, ps in regs_port.items():
        if ("reg", c) in N:
            E += [(("reg", c), ("port", p), "APPLIES_TO") for p in ps]
    couleur_type = {"Ship": "#6EA8FE", "Route": "#F4B183", "Leg": "#FF6B6B", "Port": "#7FD1D8",
                    "WeatherZone": "#C9B57A", "Regulation": "#C3A6E8"}
    fig = go.Figure()
    for typ_rel, col in [("ASSIGNED_TO", "#6EA8FE"), ("HAS_LEG", "#F4B183"), ("DEPARTS_FROM", "#5D8F96"),
                         ("ARRIVES_AT", "#7FD1D8"), ("CROSSES", "#C9B57A"), ("SUBJECT_TO", "#C3A6E8"),
                         ("APPLIES_TO", "#8C78B0")]:
        xs, ys = [], []
        for a_, b_, t in E:
            if t == typ_rel and a_ in N and b_ in N:
                xs += [N[a_][0], N[b_][0], None]
                ys += [N[a_][1], N[b_][1], None]
        fig.add_trace(go.Scatter(x=xs, y=ys, mode="lines", line=dict(width=1.2, color=col), name=typ_rel,
                                 opacity=0.25 if typ_rel in ("APPLIES_TO", "SUBJECT_TO") else 0.6, hoverinfo="skip",
                                 visible="legendonly" if typ_rel == "APPLIES_TO" else True))
    for typ, col in couleur_type.items():
        ks = [k for k, v in N.items() if v[3] == typ]
        fig.add_trace(go.Scatter(x=[N[k][0] for k in ks], y=[N[k][1] for k in ks], mode="markers+text", name=typ,
                                 marker=dict(size=30 if typ in ("Ship", "Route") else 24, color=col,
                                             line=dict(width=2, color=BG)),
                                 text=[N[k][2] for k in ks], textposition="bottom center",
                                 textfont=dict(size=11, color=TXT), hovertext=[f"<b>{typ}</b> · {N[k][2]}<br>{N[k][4]}" for k in ks],
                                 hoverinfo="text"))
    fig.update_xaxes(visible=False)
    fig.update_yaxes(visible=False)
    fig.update_layout(legend=dict(orientation="h", y=-0.05))
    st.caption("Cliquez une relation dans la légende pour l’afficher ou la masquer (APPLIES_TO est masquée au départ).")
    st.plotly_chart(style(fig, 640), width="stretch", config={"displayModeBar": False})
    g1, g2, g3, g4 = st.columns(4)
    for col, lab, v in [(g1, "Ports", len(mc.ports)), (g2, "Trajets (Leg)", len(mc.legs)),
                        (g3, "Règles", len(regles)), (g4, "Zones météo", len(zones))]:
        with col:
            with st.container(border=True):
                kpi(f"Dans tout le graphe · {lab}", fmt(v))
    with st.expander("Requête Cypher qui renvoie ce sous-graphe"):
        st.code(f"""MATCH (s:Ship)-[:ASSIGNED_TO]->(r:Route {{id: '{cle}'}})-[:HAS_LEG]->(l:Leg)
MATCH (l)-[:DEPARTS_FROM|ARRIVES_AT]->(p:Port)
OPTIONAL MATCH (l)-[:CROSSES]->(w:WeatherZone)
OPTIONAL MATCH (l)-[:SUBJECT_TO]->(g:Regulation)
RETURN s, r, l, p, w, g""", language="cypher")

# ================================================================== 7. NAVIRE
with onglets[7]:
    sh = mc.ship
    c1, c2 = st.columns([1, 1.3])
    with c1:
        st.markdown(f'<div class="hero-title">{sh["name"]}</div><div class="hero-sub">{sh["operator"]} · '
                    f'{sh["builder"]} · {sh["year_built"]} · pavillon {sh["flag"]}</div>', unsafe_allow_html=True)
        a1, a2 = st.columns(2)
        for col, lab, v, u in [(a1, "Jauge brute", fmt(int(sh["gt"])), "GT"), (a2, "Longueur", fmt(sh["loa_m"]), "m"),
                               (a1, "Passagers (double)", fmt(int(sh["pax_double"])), ""),
                               (a2, "Équipage", fmt(int(sh["crew"])), ""),
                               (a1, "Vitesse de service", fmt(sh["speed_kn"]), "nœuds"),
                               (a2, "Puissance", fmt(sh["engine_power_mw"], 1), "MW")]:
            with col:
                with st.container(border=True):
                    kpi(lab, v, u)
        st.caption(f"Combustible : {sh['fuel_type']} · scrubber : {'oui' if sh['scrubber'] else 'non'} · "
                   f"prêt pour le branchement à quai : {'oui' if sh['shore_power_ready'] else 'non'}. "
                   f"THETIS-MRV {int(mrv.year)} : {fmt(mrv.fuel_total_t)} t de carburant, {fmt(mrv.co2_total_t)} t de CO₂.")
    with c2:
        a, b = mc.a, mc.b
        v_star = (a / (2 * b)) ** (1 / 3)
        with st.container(border=True):
            st.markdown("**Combien coûte un mille selon la vitesse ?**")
            st.latex(r"\frac{F(v)}{v} = \frac{a}{v} + b\,v^2, \qquad v^* = \left(\frac{a}{2b}\right)^{1/3}"
                     rf"\approx {v_star:.1f}\ \text{{nœuds}}")
            v = np.linspace(8, 22, 300)
            fig = go.Figure()
            fig.add_vrect(x0=12, x1=18, fillcolor=CYAN, opacity=0.07, line_width=0,
                          annotation_text="vitesses du modèle", annotation_font_color=MUTED)
            fig.add_trace(go.Scatter(x=v, y=1000 * (a / v + b * v ** 2), line=dict(color=CYAN, width=3),
                                     hovertemplate="%{x:.1f} nd : %{y:.0f} kg/mille<extra></extra>"))
            fig.add_trace(go.Scatter(x=[v_star], y=[1000 * (a / v_star + b * v_star ** 2)], mode="markers+text",
                                     marker=dict(size=13, color=AMBER), text=[f"v* = {v_star:.1f} nd"],
                                     textposition="bottom right", textfont=dict(color=AMBER)))
            vm = r["dist"] / (mc.T - r["berth"])
            fig.add_vline(x=vm, line_dash="dash", line_color=GREY, annotation_text=f"vitesse moyenne : {vm:.1f} nd",
                          annotation_font_color=MUTED)
            fig.update_layout(xaxis_title="Vitesse (nœuds)", yaxis_title="kg de carburant par mille")
            st.plotly_chart(style(fig, 360, legend=False), width="stretch", config={"displayModeBar": False})
            st.caption(f"v* minimise le carburant par mille si la durée en mer est libre. Ici la croisière dure 159 h : "
                       "la charge hôtel est payée à chaque heure, donc le modèle va aussi lentement que l’horaire le permet, "
                       f"jusqu’à 12 nœuds (borne de la calibration ; v* = {v_star:.1f} nd est en dessous).")

# ================================================================== 8. CONFORMITÉ
REQ_ALERTES = """
UNWIND range(0, size($trajets) - 1) AS k
MATCH (l:Leg {id: $trajets[k]})-[:ARRIVES_AT]->(p:Port)
OPTIONAL MATCH (l)-[:SUBJECT_TO]->(rl:Regulation)
OPTIONAL MATCH (l)-[:CROSSES]->(w:WeatherZone)
OPTIONAL MATCH (rp:Regulation)-[:APPLIES_TO]->(p)
RETURN k + 1 AS ordre, l.id AS trajet, l.kappa_ets AS kappa, p.name AS arrivee,
       collect(DISTINCT rl.code) AS regles_trajet,
       collect(DISTINCT w.name + ' (houle max ' + toString(w.hs_max_m) + ' m)') AS zones,
       max(w.hs_max_m) AS houle_max, collect(DISTINCT rp.code) AS regles_port
ORDER BY ordre
"""


def alertes_csv(res):
    rows = []
    for k, l in res["legs"].reset_index(drop=True).iterrows():
        lz = leg_zones[(leg_zones.from_locode == l.i) & (leg_zones.to_locode == l.j)]
        zs = zones.loc[lz.zone_id]
        rows.append(dict(ordre=k + 1, trajet=f"{l.i}-{l.j}", kappa=l.kappa, arrivee=nom(l.j),
                         regles_trajet=["ECA_MED_SOX", "ETS_UE_UE" if l.kappa == 1 else "ETS_HORS_UE"],
                         zones=[f"{z['name']} (houle max {fmt(HS_ZONE.get(zid, z.hs_max_m), 1)} m)"
                                for zid, z in zs.iterrows()],
                         houle_max=max(HS_ZONE.get(zid, z.hs_max_m) for zid, z in zs.iterrows()) if len(zs) else np.nan,
                         regles_port=[c for c, ps in zip(regles.code, regles.ports.fillna("")) if l.j in ps.split(";")]))
    return pd.DataFrame(rows)


with onglets[8]:
    st.markdown('<div class="hero-title">Conformité</div><div class="hero-sub">Chaque trajet et chaque escale '
                'passés au crible des règles et de la météo.</div>', unsafe_allow_html=True)
    trajets = [f"{l.i}-{l.j}" for l in r["legs"].itertuples()]
    tab = pd.DataFrame([x.data() for x in session_neo4j.run(REQ_ALERTES, trajets=trajets)]) if session_neo4j \
        else alertes_csv(r)
    st.caption(("Source : requête Cypher sur Neo4j." if session_neo4j else "Source : CSV (même logique que la requête Cypher).")
               + f" Houle : {METEO_TXT}, seuil {fmt(seuil, 1)} m.")
    for _, a_ in tab.iterrows():
        if pd.notna(a_.houle_max) and a_.houle_max > seuil:
            st.error(f"Houle : trajet {a_.ordre} vers {a_.arrivee} : {a_.houle_max} m (> {fmt(seuil, 1)} m).")
        if a_.kappa < 1:
            st.warning(f"Trajet {a_.ordre} ({a_.trajet}) : port hors UE, ETS à 50 %.")
    jours = {d: (mc.T0 + pd.Timedelta(days=d)).strftime("%d/%m") for d in mc.DAYS}
    for p in ["ESPMI", "ESIBZ"]:
        pleins = [jours[d] for d in mc.DAYS if mc.A[(p, d)] == 0]
        st.info(f"Quota atteint à {nom(p)} les {', '.join(pleins)}." + (" Le port est dans l’itinéraire : le jour "
                                                                       "choisi respecte le quota." if p in r["route"] else ""))
    for p in r["route"][1:-1]:
        if mc.ports.loc[p, "acces"] == "mouillage":
            st.info(f"{nom(p)} : escale au mouillage, pas de branchement électrique possible.")
    vue = tab.copy()
    for col in ["regles_trajet", "zones", "regles_port"]:
        vue[col] = vue[col].apply(lambda xs: ", ".join(x for x in xs if x))
    st.dataframe(vue.rename(columns={"ordre": "n°", "trajet": "Trajet", "kappa": "κ ETS", "arrivee": "Arrivée",
                                     "regles_trajet": "Règles du trajet", "zones": "Zones météo",
                                     "houle_max": "Houle max (m)", "regles_port": "Règles du port"}),
                 hide_index=True, width="stretch")
    with st.expander("Codes des règles"):
        st.dataframe(regles[["code", "name", "threshold", "unit", "model_use"]], hide_index=True, width="stretch")
    with st.expander("Requête Cypher utilisée"):
        st.code(REQ_ALERTES, language="cypher")
    if session_neo4j and cle != "S0":
        if st.button("Écrire l’itinéraire affiché dans Neo4j (nœud Route)"):
            ident = cle if cle in ("S1", "S2", "S3") else "PERSO"
            nv.ecrire_route(session_neo4j, {**r, "scen": ident}, etiquette)
            st.success(f"Route « {ident} » écrite dans Neo4j.")

# ================================================================== 9. HYPOTHÈSES
with onglets[9]:
    st.markdown('<div class="hero-title">Hypothèses et limites</div>', unsafe_allow_html=True)
    with st.container(border=True):
        st.markdown(f"""
- **Consommation** : F = a + b·v³ calibrée sur THETIS-MRV 2025 du Seaview ; valable de 12 à 18 nœuds.
- **Distances** : searoute, environ 5 % sous les routes réelles.
- **Temps** : départ le 7/08 à 18 h, retour le 14/08 à 9 h (159 h) ; escales de 8 à 14 h, arrivée 7–13 h (Ibiza ≥ 11 h 30), départ avant 23 h.
- **ETS** : 100 % entre ports UE et à quai UE, 50 % si un port est hors UE (Tunis), CH₄ et N₂O inclus (+1,56 %).
- **Prix** : carburant {fmt(mc.PC, 1)} €/t ; carbone 82,3 €/t (août 2026), 138 €/t (S2), 109,1 €/t (S3) ; électricité 0,18 €/kWh.
- **S3 (2030)** : branchement dans les ports UE accostés à quai ; Ajaccio (mouillage) reste au carburant.
- **Météo** : août 2026 calme ({zones.hs_max_m.max()} m de houle au plus). Option « Prévision en direct » : la houle prévue par Open-Meteo Marine sur 7 jours (20 points en mer) remplace celle d’août, est écrite dans les nœuds WeatherZone si Neo4j est connecté, et ferme les trajets au-dessus du seuil dans tous les calculs (démonstration : ce n’est pas la météo d’août 2026 ; données CC BY 4.0).
- **Non modélisé** : attrait touristique, taxes portuaires, plusieurs navires.
- **Tunis** : bascule fragile (4 k€ sur 660 k€, moins que l’incertitude sur les distances).
- **Replay** : charge hôtel et propulsion appliquées heure par heure ; le cumul final est égal au coût du modèle.
- **Attrait** : les notes des ports sont un exemple à adapter, pas une donnée sourcée ; contrainte Σ note × heures ≥ score minimal.
- **Robustesse** : 60 tirages Monte-Carlo (graine 2026) des distances, du prix du carburant et du carbone ; précalculés.
- **Empreinte** : CO₂ divisé par 4 134 passagers (occupation double) et 7 nuits.
""")
