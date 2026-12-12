"""
Tableau de bord – Croisière bas carbone en Méditerranée occidentale (MSC Seaview, 7–14 août 2026).

Modules (sujet, section 7) : Fiche navire · Carte · Indicateurs · Alertes · Scénarios (+ Hypothèses).
Données : lues dans Neo4j (requêtes Cypher de neo4j_vers_modele.py) ou, sans base, dans les CSV.
Solveur  : le PLNE de modele_croisiere.py (PuLP + HiGHS), relancé à la demande.

Installation :  pip install streamlit "plotly>=5.24" pandas numpy "pulp==2.9.0" highspy neo4j
Lancer      :  streamlit run app.py
Dossier     :  app.py, modele_croisiere.py, neo4j_vers_modele.py, precalculer.py, resultats/,
               et datasets/ (les CSV du projet et legs_routes.geojson)
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import modele_croisiere as mc

ICI = Path(__file__).resolve().parent
DATA = mc.DATA                     # dossier des CSV (datasets/ si présent), choisi dans modele_croisiere.py
RES = ICI / "resultats"
HS_MAX = 2.5                       # m : houle maximale tolérée sur un trajet (même seuil que Q3)
NAVY, TEAL, ORANGE, GRIS, ROUGE = "#1B365D", "#2A7F8F", "#D9822B", "#9AA5B1", "#C0392B"
COUL_SC = {"S0": GRIS, "S1": NAVY, "S2": ORANGE, "S3": TEAL, "Perso": "#7B4FA0"}

st.set_page_config(page_title="Croisière bas carbone", page_icon="⚓", layout="wide")

# ------------------------------------------------------------------ données fixes (CSV)
regles = pd.read_csv(DATA / "regulations.csv")
zones = pd.read_csv(DATA / "weather_zones.csv").set_index("zone_id")
leg_zones = pd.read_csv(DATA / "leg_zones.csv")
mrv = pd.read_csv(DATA / "mrv.csv").iloc[0]
GEO = {}                           # tracés searoute ; sans le fichier, la carte trace des lignes droites
_geo = next(iter(sorted(DATA.glob("legs_routes*.geojson*")) + sorted(ICI.glob("legs_routes*.geojson*"))), None)
if _geo is not None:
    for f in json.load(open(_geo, encoding="utf-8"))["features"]:
        pr_ = f["properties"]
        GEO[(pr_["from"], pr_["to"])] = f["geometry"]["coordinates"]


POS_ETIQ = {"FRMRS": "top center", "ITGOA": "top left", "ITSPE": "middle right", "ITCVV": "middle right",
            "ITNAP": "bottom right", "FRAJA": "middle left", "ITCAG": "middle left", "TNLGN": "bottom center",
            "ITPMO": "top center", "ESBCN": "top left", "ESVLC": "middle left", "ESPMI": "top center",
            "ESIBZ": "bottom center"}


def nom(p):
    return mc.ports.loc[p, "name"]


def trace_trajet(i, j):
    """Tracé searoute du trajet i → j (le GeoJSON ne stocke qu'un sens)."""
    if (i, j) in GEO:
        return GEO[(i, j)]
    if (j, i) in GEO:
        return GEO[(j, i)][::-1]
    return [[mc.ports.loc[i, "lon"], mc.ports.loc[i, "lat"]], [mc.ports.loc[j, "lon"], mc.ports.loc[j, "lat"]]]


def lire_csv(nom_fichier):
    """Cherche le fichier dans resultats/ (ou resultat/), puis dans le dossier des CSV et celui de l'app."""
    racine = nom_fichier.removesuffix(".csv")
    for d in (RES, ICI / "resultat", DATA, ICI):
        trouves = sorted(d.glob(racine + "*.csv")) if d.exists() else []
        if trouves:
            return pd.read_csv(trouves[0])
    return None


# ------------------------------------------------------------------ barre latérale : source des données
with st.sidebar:
    st.title("⚓ Croisière bas carbone")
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

                driver = connecter(uri, mdp)
                session_neo4j = driver.session()
                if st.session_state.get("charge") != uri:      # une seule lecture du graphe par session
                    nv.charger_depuis_neo4j(session_neo4j)
                    st.session_state["charge"] = uri
                st.success("Connecté : données lues par Cypher (Q1 à Q5).")
            except Exception as e:                              # mauvais mot de passe, base arrêtée, ...
                st.error(f"Connexion impossible ({type(e).__name__}). Données lues dans les CSV.")
                session_neo4j = None
    SOURCE = "Neo4j" if session_neo4j else "CSV"
    if SOURCE == "CSV":
        st.info("Source : fichiers CSV du projet.")

    # -------------------------------------------------------------- choix du scénario
    st.subheader("Scénario")
    with st.form("scenario"):
        choix = st.radio("Itinéraire", ["S0 – réel", "S1 – optimisé 2026", "S2 – carbone cher",
                                        "S3 – horizon 2030", "Personnalisé"], index=1)
        s0_ref = mc.evaluer_s0()
        eps = st.slider("Temps à quai minimal ε (h)", 40.0, 70.0, float(round(s0_ref["berth"], 1)), 0.5,
                        help="ε-contrainte sur le temps passé à quai (S0 : 50,5 h).")
        n_esc = st.select_slider("Nombre d'escales", options=[4, 5, 6], value=5)
        st.markdown("**Personnalisé**")
        prix_perso = st.slider("Prix du quota carbone (€/t CO₂)", 50, 300, 82, 1)
        branch_perso = st.checkbox("Branchement électrique à quai (ports UE à quai)", value=False)
        st.form_submit_button("Calculer l'itinéraire", type="primary", use_container_width=True)


@st.cache_data(show_spinner=False)
def resoudre(scen, eps_, n_, eua, source):
    """PLNE (HiGHS). `source` ne sert qu'à séparer le cache CSV du cache Neo4j."""
    return mc.resoudre(scen, eps=eps_, N=n_, eua=eua)


@st.cache_data(show_spinner=False)
def evaluer_s0(source):
    return mc.evaluer_s0()


s0 = evaluer_s0(SOURCE)
cle = choix.split(" ")[0]
if cle == "S0":
    r = s0
    etiquette = "S0 – itinéraire réel"
else:
    if cle == "Personnalisé":
        scen, eua, cle = ("S3" if branch_perso else "S1"), float(prix_perso), "Perso"
        etiquette = f"Personnalisé – {prix_perso} €/t" + (", branchement à quai" if branch_perso else "")
    else:
        scen, eua, etiquette = cle, None, choix
    with st.spinner("Résolution du PLNE (HiGHS, environ 10 s)…"):
        r = resoudre(scen, eps, n_esc, eua, SOURCE)

st.title("Croisière bas carbone en Méditerranée occidentale")
st.caption(f"Itinéraire affiché : **{etiquette}** · données : **{SOURCE}** · "
           f"prix du carbone : **{r['eua']:.1f} €/t**")
if r["status"] != "Optimal":
    st.error(f"Pas de solution ({r['status']}) avec ε = {eps} h et {n_esc} escales : "
             "les fenêtres horaires et les quotas ne laissent aucun itinéraire possible. Baissez ε ou le nombre d'escales.")
    st.stop()


def programme(res):
    """Tableau escale par escale : arrivée, départ, durée, vitesse du trajet d'arrivée."""
    legs = res["legs"].reset_index(drop=True)
    rows = [dict(Port="Marseille", Arrivée="", Départ=f"{mc.T0:%a %d/%m %H:%M}", **{"Escale (h)": ""},
                 **{"Trajet d'arrivée": "", "Distance (milles)": "", "Vitesse (nœuds)": ""})]
    for k, c in enumerate(res["calls"].itertuples()):
        arr = mc.T0 + pd.Timedelta(hours=c.t)
        rows.append({"Port": nom(c.port), "Arrivée": f"{arr:%a %d/%m %H:%M}",
                     "Départ": f"{arr + pd.Timedelta(hours=c.s):%a %d/%m %H:%M}", "Escale (h)": f"{c.s:.1f}",
                     "Trajet d'arrivée": f"{nom(legs.i[k])} → {nom(legs.j[k])}",
                     "Distance (milles)": f"{legs.d[k]:.1f}", "Vitesse (nœuds)": f"{legs.v[k]:.1f}"})
    last = legs.iloc[-1]
    rows.append({"Port": "Marseille", "Arrivée": f"{mc.T0 + pd.Timedelta(hours=mc.T):%a %d/%m %H:%M}", "Départ": "",
                 "Escale (h)": "", "Trajet d'arrivée": f"{nom(last.i)} → Marseille",
                 "Distance (milles)": f"{last.d:.1f}", "Vitesse (nœuds)": f"{last.v:.1f}"})
    return pd.DataFrame(rows)


onglets = st.tabs(["🚢 Fiche navire", "🗺️ Carte", "📊 Indicateurs", "⚠️ Alertes", "🔀 Scénarios", "📝 Hypothèses"])

# ================================================================== 1. FICHE NAVIRE
with onglets[0]:
    sh = mc.ship
    c1, c2 = st.columns([1, 1.3])
    with c1:
        st.subheader(sh["name"])
        fiche = {
            "Armateur / chantier": f"{sh.operator} / {sh.builder}",
            "Mise en service · pavillon": f"{sh.year_built} · {sh.flag}",
            "Jauge brute": f"{int(sh['gt']):,} GT".replace(",", " "),
            "Longueur · largeur · tirant d'eau": f"{sh.loa_m:.0f} m · {sh.beam_m:.0f} m · {sh.draft_m} m",
            "Passagers (double / max) · équipage": f"{sh.pax_double} / {sh.pax_max} · {sh.crew}",
            "Vitesse de service": f"{sh.speed_kn:.0f} nœuds",
            "Puissance (totale / propulsion)": f"{sh.engine_power_mw} MW / {sh.propulsion_power_mw} MW",
            "Combustible": f"{sh.fuel_type} (scrubber : {'oui' if sh.scrubber else 'non'})",
            "Prêt pour le branchement à quai": "oui" if sh.shore_power_ready else "non",
        }
        st.table(pd.DataFrame(fiche.items(), columns=["Caractéristique", "Valeur"]).set_index("Caractéristique"))
        st.caption(f"Sources : {sh.source}")
        st.markdown(f"**THETIS-MRV {int(mrv.year)}** : {mrv.fuel_total_t:,.0f} t de carburant, "
                    f"{mrv.co2_total_t:,.0f} t de CO₂, {mrv.distance_nm:,.0f} milles, "
                    f"{mrv.time_at_sea_h:,.0f} h en mer.".replace(",", " "))

    with c2:
        a, b = mc.a, mc.b
        v_star = (a / (2 * b)) ** (1 / 3)
        st.subheader("Consommation et vitesse optimale")
        st.latex(r"F(v) = a + b\,v^3 \;\;(\mathrm{t/h}), \qquad "
                 r"\frac{F(v)}{v} = \frac{a}{v} + b\,v^2 \;\;(\mathrm{t/mille}), \qquad "
                 r"v^* = \left(\frac{a}{2b}\right)^{1/3}")
        m1, m2, m3 = st.columns(3)
        m1.metric("a (hôtel)", f"{a:.3f} t/h")
        m2.metric("b (propulsion)", f"{b:.3e} t/h/nd³")
        m3.metric("v* calculée", f"{v_star:.1f} nœuds")
        v = np.linspace(8, 22, 300)
        fig = go.Figure()
        fig.add_vrect(x0=12, x1=18, fillcolor=TEAL, opacity=0.10, line_width=0,
                      annotation_text="vitesses du modèle (12–18 nd)", annotation_position="top left")
        fig.add_trace(go.Scatter(x=v, y=1000 * (a / v + b * v ** 2), line=dict(color=NAVY, width=3),
                                 name="carburant par mille", hovertemplate="%{x:.1f} nd : %{y:.0f} kg/mille"))
        fig.add_trace(go.Scatter(x=[v_star], y=[1000 * (a / v_star + b * v_star ** 2)], mode="markers+text",
                                 marker=dict(size=12, color=ORANGE), text=[f"v* = {v_star:.1f} nd"],
                                 textposition="top center", name="v*"))
        vm = r["dist"] / (mc.T - r["berth"])
        fig.add_vline(x=vm, line_dash="dash", line_color=GRIS,
                      annotation_text=f"vitesse moyenne de l'itinéraire : {vm:.1f} nd")
        fig.update_layout(height=380, margin=dict(l=10, r=10, t=30, b=10), showlegend=False,
                          xaxis_title="Vitesse (nœuds)", yaxis_title="Carburant (kg par mille)")
        st.plotly_chart(fig, use_container_width=True)
        st.info(f"v* = {v_star:.1f} nœuds minimise le carburant par mille si la durée en mer est libre. "
                "Ici la croisière dure 159 h quoi qu'il arrive : la charge hôtel *a* est payée à chaque heure, "
                "en mer comme à quai (sauf branchement). Le PLNE va donc aussi lentement que l'horaire le permet, "
                f"jusqu'à 12 nœuds, la borne basse du domaine de calibration. v* ({v_star:.1f} nd) est sous cette "
                "borne : la calibration n'est pas vérifiée à si basse vitesse.")

# ================================================================== 2. CARTE
with onglets[1]:
    critere = st.radio("Colorer les ports selon", ["UE / hors UE", "Branchement à quai", "Quota journalier"],
                       horizontal=True)
    fig = go.Figure()
    # zones météo (rectangles), couleur selon la houle maximale de la semaine
    for zid, z in zones.iterrows():
        alerte = z.hs_max_m > HS_MAX
        fig.add_trace(go.Scattergeo(
            lon=[z.lon_min, z.lon_max, z.lon_max, z.lon_min, z.lon_min],
            lat=[z.lat_min, z.lat_min, z.lat_max, z.lat_max, z.lat_min],
            mode="lines", fill="toself", fillcolor="rgba(192,57,43,0.15)" if alerte else "rgba(42,127,143,0.04)",
            line=dict(width=1, color=ROUGE if alerte else "#9FB8C2", dash="dot"), hoverinfo="text",
            text=f"{z['name']} : houle max {z.hs_max_m} m, moyenne {z.hs_m} m", showlegend=False))
    # trajets de l'itinéraire
    deja = set()                                              # une entrée de légende par type de trajet
    for k, l in r["legs"].reset_index(drop=True).iterrows():
        pts = trace_trajet(l.i, l.j)
        hors_ue = l.kappa < 1
        fig.add_trace(go.Scattergeo(
            lon=[p[0] for p in pts], lat=[p[1] for p in pts], mode="lines",
            line=dict(width=3.5, color=ORANGE if hors_ue else NAVY, dash="dash" if hors_ue else "solid"),
            hoverinfo="text",
            text=f"{k + 1}. {nom(l.i)} → {nom(l.j)} : {l.d:.1f} milles à {l.v:.1f} nd, ETS {int(100 * l.kappa)} %",
            name="trajet ETS 50 % (hors UE)" if hors_ue else "trajet ETS 100 %", legendgroup=str(hors_ue),
            showlegend=hors_ue not in deja))
        deja.add(hors_ue)
    # ports
    P = mc.ports.copy()
    if critere == "UE / hors UE":
        P["cat"] = np.where(P.eu.astype(bool), "UE", "hors UE")
        pal = {"UE": NAVY, "hors UE": ORANGE}
    elif critere == "Branchement à quai":
        P["cat"] = np.where(P.acces == "mouillage", "mouillage (pas de branchement)",
                            np.where(P.shore_power == True, "branchement opérationnel",  # noqa: E712
                                     "pas encore / inconnu"))
        pal = {"branchement opérationnel": TEAL, "pas encore / inconnu": GRIS, "mouillage (pas de branchement)": ORANGE}
    else:
        P["cat"] = np.where(P.quota_ships_day.notna(), "quota de paquebots", "sans quota")
        pal = {"quota de paquebots": ROUGE, "sans quota": GRIS}
    ordre = {p: k for k, p in enumerate(r["route"][:-1])}
    for cat, col in pal.items():
        sub = P[P.cat == cat]
        if sub.empty:
            continue
        dans = [p in ordre for p in sub.index]
        fig.add_trace(go.Scattergeo(
            lon=sub.lon, lat=sub.lat, mode="markers+text", name=cat,
            marker=dict(size=[15 if d else 9 for d in dans], color=col, line=dict(width=1, color="white")),
            text=[(f"<b>{ordre[p]}. {sub.loc[p, 'name']}</b>" if ordre[p] else f"<b>{sub.loc[p, 'name']}</b>")
                  if d else sub.loc[p, "name"] for p, d in zip(sub.index, dans)],
            textposition=[POS_ETIQ.get(p, "top right") for p in sub.index],
            textfont=dict(size=[14 if d else 11 for d in dans], color=["#1f2a36" if d else "#6b7785" for d in dans]),
            hovertext=[f"{sub.loc[p, 'name']} ({sub.loc[p, 'country']}) – accès : {sub.loc[p, 'acces']}<br>"
                       f"branchement : {sub.loc[p, 'shore_power_status']}" for p in sub.index],
            hoverinfo="text"))
    fig.update_geos(projection_type="mercator", lonaxis_range=[-2.5, 19.0], lataxis_range=[35.6, 45.2],
                    resolution=50, showland=True, landcolor="#F3F0E8", showocean=True, oceancolor="#D4E5F1",
                    showcountries=True, countrycolor="#B8C2CC", coastlinecolor="#8A99A8", showlakes=False,
                    showframe=False, bgcolor="rgba(0,0,0,0)")
    fig.update_layout(height=640, margin=dict(l=0, r=0, t=0, b=0), paper_bgcolor="rgba(0,0,0,0)",
                      legend=dict(yanchor="top", y=0.98, xanchor="left", x=0.01, bgcolor="rgba(255,255,255,0.9)",
                                  font=dict(color="#1f2a36", size=13), bordercolor="#D3DCE5", borderwidth=1))
    st.plotly_chart(fig, use_container_width=True)
    if not GEO:
        st.warning(f"Fichier legs_routes.geojson introuvable dans {DATA} : trajets tracés en lignes droites.")
    st.caption(" → ".join(nom(p) for p in r["route"]) +
               f" · {r['dist']:.0f} milles. Pointillés : trajet touchant un port hors UE. Rectangles : zones météo (rouge si la houle max dépasse {HS_MAX} m). "
               "Tracés searoute, distances sous-estimées d'environ 5 %.")

# ================================================================== 3. INDICATEURS
with onglets[2]:
    def ecart(x, ref):
        return f"{100 * (x / ref - 1):+.1f} % vs S0"

    c = st.columns(4)
    c[0].metric("Coût total", f"{r['cost'] / 1000:,.0f} k€", ecart(r["cost"], s0["cost"]), delta_color="inverse")
    c[1].metric("Coût carburant", f"{r['cost_fuel'] / 1000:,.0f} k€", ecart(r["cost_fuel"], s0["cost_fuel"]),
                delta_color="inverse")
    c[2].metric("Coût ETS (quotas)", f"{r['cost_ets'] / 1000:,.0f} k€", ecart(r["cost_ets"], s0["cost_ets"]),
                delta_color="inverse")
    c[3].metric("Électricité à quai", f"{r['cost_elec'] / 1000:,.0f} k€")
    c = st.columns(4)
    c[0].metric("CO₂ émis", f"{r['co2']:,.0f} t".replace(",", " "), ecart(r["co2"], s0["co2"]), delta_color="inverse")
    c[1].metric("Temps à quai", f"{r['berth']:.1f} h", f"{r['berth'] - s0['berth']:+.1f} h vs S0")
    c[2].metric("Nombre d'escales", len(r["route"]) - 2)
    c[3].metric("Distance", f"{r['dist']:,.0f} milles".replace(",", " "), ecart(r["dist"], s0["dist"]),
                delta_color="inverse")
    if r is not s0 and "gap" in r and r.get("gap") is not None:
        st.caption(f"Écart d'optimalité HiGHS : {r['gap']:.1e} (0 = optimum prouvé) · résolu en {r['secs']:.1f} s.")

    g1, g2 = st.columns([1.4, 1])
    with g1:
        st.subheader("Programme")
        st.dataframe(programme(r), hide_index=True, use_container_width=True)
        st.caption("Heures de Paris (Tunis : heure locale = heure de Paris − 1 h).")
    with g2:
        st.subheader("Décomposition du coût")
        fig = go.Figure()
        for lab, k_, col in [("carburant", "cost_fuel", NAVY), ("quotas ETS", "cost_ets", ORANGE),
                             ("électricité", "cost_elec", TEAL)]:
            fig.add_trace(go.Bar(x=["S0 réel", "affiché"], y=[s0[k_] / 1000, r[k_] / 1000], name=lab,
                                 marker_color=col, hovertemplate="%{y:.0f} k€"))
        fig.update_layout(barmode="stack", height=360, yaxis_title="k€", margin=dict(l=10, r=10, t=10, b=10),
                          legend=dict(orientation="h", y=-0.15))
        st.plotly_chart(fig, use_container_width=True)

# ================================================================== 4. ALERTES
REQ_ALERTES = """
// Règles et zones de chaque trajet de l'itinéraire, et règles de son port d'arrivée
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
    """Même information que REQ_ALERTES, calculée à partir des CSV."""
    rows = []
    for k, l in res["legs"].reset_index(drop=True).iterrows():
        lz = leg_zones[(leg_zones.from_locode == l.i) & (leg_zones.to_locode == l.j)]
        zs = zones.loc[lz.zone_id]
        regles_trajet = ["ECA_MED_SOX", "ETS_UE_UE" if l.kappa == 1 else "ETS_HORS_UE"]
        regles_port = [c for c, ps in zip(regles.code, regles.ports.fillna("")) if l.j in ps.split(";")]
        rows.append(dict(ordre=k + 1, trajet=f"{l.i}-{l.j}", kappa=l.kappa, arrivee=nom(l.j),
                         regles_trajet=regles_trajet,
                         zones=[f"{z['name']} (houle max {z.hs_max_m} m)" for _, z in zs.iterrows()],
                         houle_max=zs.hs_max_m.max() if len(zs) else np.nan, regles_port=regles_port))
    return pd.DataFrame(rows)


with onglets[3]:
    trajets = [f"{l.i}-{l.j}" for l in r["legs"].itertuples()]
    if session_neo4j:
        tab = pd.DataFrame([x.data() for x in session_neo4j.run(REQ_ALERTES, trajets=trajets)])
        st.caption("Source : requête Cypher sur le graphe Neo4j (relations SUBJECT_TO, CROSSES, APPLIES_TO).")
    else:
        tab = alertes_csv(r)
        st.caption("Source : CSV (même logique que la requête Cypher, affichée en bas de l'onglet).")

    # alertes à mettre en avant
    n_alerte = 0
    for _, a_ in tab.iterrows():
        if pd.notna(a_.houle_max) and a_.houle_max > HS_MAX:
            st.error(f"Houle : le trajet {a_.ordre} vers {a_.arrivee} traverse une zone à {a_.houle_max} m (> {HS_MAX} m).")
            n_alerte += 1
        if a_.kappa < 1:
            st.warning(f"Trajet {a_.ordre} ({a_.trajet}) : port hors UE, seulement 50 % des émissions soumises à l'ETS.")
            n_alerte += 1
    jours = {d: (mc.T0 + pd.Timedelta(days=d)).strftime("%d/%m") for d in mc.DAYS}
    for p in ["ESPMI", "ESIBZ"]:
        pleins = [jours[d] for d in mc.DAYS if mc.A[(p, d)] == 0]
        if pleins:
            msg = f"Quota atteint à {nom(p)} les {', '.join(pleins)} (autres paquebots déjà prévus)."
            (st.warning if p in r["route"] else st.info)(msg + (" Le port est dans l'itinéraire : le jour choisi respecte le quota."
                                                               if p in r["route"] else ""))
    for p in r["route"][1:-1]:
        if mc.ports.loc[p, "acces"] == "mouillage":
            st.info(f"{nom(p)} : escale au mouillage (chaloupes), pas de branchement électrique possible.")
    if n_alerte == 0:
        st.success(f"Aucun trajet de l'itinéraire ne dépasse {HS_MAX} m de houle ; tous les trajets sont entre ports UE.")

    vue = tab.copy()
    for col in ["regles_trajet", "zones", "regles_port"]:
        vue[col] = vue[col].apply(lambda xs: ", ".join(x for x in xs if x))
    vue = vue.rename(columns={"ordre": "n°", "trajet": "Trajet", "kappa": "κ ETS", "arrivee": "Port d'arrivée",
                              "regles_trajet": "Règles du trajet", "zones": "Zones météo traversées",
                              "houle_max": "Houle max (m)", "regles_port": "Règles du port d'arrivée"})
    st.dataframe(vue, hide_index=True, use_container_width=True)
    with st.expander("Signification des codes de règles"):
        st.dataframe(regles[["code", "name", "threshold", "unit", "model_use"]], hide_index=True,
                     use_container_width=True)
    with st.expander("Requête Cypher utilisée"):
        st.code(REQ_ALERTES, language="cypher")

# ================================================================== 5. SCÉNARIOS
with onglets[4]:
    scen_tab = lire_csv("resultats_scenarios.csv")
    front = lire_csv("front_epsilon.csv")
    sweep = lire_csv("balayage_prix_carbone.csv")
    if scen_tab is None or front is None or sweep is None:
        manque = [n for n, x in [("resultats_scenarios.csv", scen_tab), ("front_epsilon.csv", front),
                                 ("balayage_prix_carbone.csv", sweep)] if x is None]
        st.warning(f"Fichiers introuvables : {', '.join(manque)}. Mettez-les dans le dossier {RES} "
                   "ou lancez `python precalculer.py` (environ 10 min).")

    else:
        st.subheader("Comparaison S0 à S3 (temps à quai égal à S0)")
        ref0 = scen_tab.set_index("scen").loc["S0"]
        t = scen_tab.copy()
        t["CO₂ (t)"] = t.co2_t.round(0).astype(int)
        t["écart CO₂"] = (100 * (t.co2_t / ref0.co2_t - 1)).map("{:+.1f} %".format)
        t["Coût (k€)"] = (t.cout_eur / 1000).round(0).astype(int)
        t["écart coût"] = (100 * (t.cout_eur / ref0.cout_eur - 1)).map("{:+.1f} %".format)
        t["Carbone (€/t)"] = t.eua
        t["Distance (milles)"] = t.dist_nm.round(0).astype(int)
        t["Temps à quai (h)"] = t.quai_h.round(1)
        st.dataframe(t[["scen", "Carbone (€/t)", "route", "Distance (milles)", "Temps à quai (h)", "CO₂ (t)",
                        "écart CO₂", "Coût (k€)", "écart coût"]].rename(columns={"scen": "Scénario", "route": "Itinéraire"}),
                     hide_index=True, use_container_width=True)
        st.caption("S2 et S3 n'ont pas le même prix du carbone que S0 : leur écart de coût est indicatif. "
                   "S3 inclut l'électricité achetée à quai.")

        st.subheader("Front de Pareto : coût et CO₂ selon le temps à quai imposé ε")
        f1, f2 = st.columns(2)
        for colonne, (champ, div, titre) in zip([f1, f2], [("cout_eur", 1000, "Coût carburant + carbone (k€)"),
                                                            ("co2_t", 1, "CO₂ émis (t)")]):
            fig = go.Figure()
            for sc in ["S1", "S2", "S3"]:
                f = front[(front.scen_req == sc) & (front.status == "Optimal")].sort_values("eps")
                fig.add_trace(go.Scatter(x=f.eps, y=f[champ] / div, mode="lines+markers", name=sc,
                                         line=dict(color=COUL_SC[sc], width=2.5),
                                         marker=dict(symbol=["circle-open" if x else "circle" for x in f.tunis], size=9),
                                         customdata=f.route, hovertemplate="ε = %{x} h : %{y:.0f}<br>%{customdata}"))
            fig.add_trace(go.Scatter(x=[ref0.quai_h], y=[ref0[champ] / div], mode="markers+text", name="S0 (réel)",
                                     marker=dict(symbol="star", size=16, color="black"), text=["S0"],
                                     textposition="top center"))
            if cle != "S0":
                fig.add_trace(go.Scatter(x=[r["berth"]], y=[r[{"cout_eur": "cost", "co2_t": "co2"}[champ]] / div],
                                         mode="markers", name="itinéraire affiché",
                                         marker=dict(symbol="diamond", size=13, color=COUL_SC.get(cle, "#7B4FA0"),
                                                     line=dict(width=2, color="white"))))
            fig.update_layout(height=380, xaxis_title="Temps à quai minimal ε (h)", yaxis_title=titre,
                              margin=dict(l=10, r=10, t=10, b=10), legend=dict(orientation="h", y=-0.2))
            colonne.plotly_chart(fig, use_container_width=True)
        st.caption("Cercle vide : la solution passe par Tunis (hors UE). S0 (étoile) est dominé : "
                   "même temps à quai, coût et CO₂ plus élevés.")

        st.subheader("Sensibilité au prix du carbone (règles 2026, ε = 50,5 h)")
        prix = st.slider("Prix du quota carbone EU ETS (€/t CO₂)", 80, 300, 138, 1, key="prix_sens")
        s = sweep[sweep.status == "Optimal"].sort_values("eua_req")
        proche = s.iloc[(s.eua_req - prix).abs().argmin()]
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=s.eua_req, y=s.co2_t, mode="lines+markers", line=dict(color=NAVY, width=2.5, shape="hv"),
                                 marker=dict(symbol=["circle-open" if x else "circle" for x in s.tunis], size=10),
                                 customdata=s.route, hovertemplate="%{x} €/t : %{y:.0f} t CO₂<br>%{customdata}",
                                 name="CO₂ de l'optimum"))
        fig.add_vline(x=prix, line_color=ORANGE, line_width=2)
        fig.update_layout(height=340, xaxis_title="Prix du carbone (€/t CO₂)", yaxis_title="CO₂ de l'optimum (t)",
                          margin=dict(l=10, r=10, t=10, b=10), showlegend=False)
        st.plotly_chart(fig, use_container_width=True)
        st.markdown(f"Point calculé le plus proche ({proche.eua_req:.0f} €/t) : **{proche.route}** — "
                    f"{proche.co2_t:,.0f} t CO₂, {proche.cout_eur / 1000:,.0f} k€."
                    .replace(",", " "))
        if st.button(f"Résoudre exactement à {prix} €/t (environ 10 s)"):
            with st.spinner("Résolution…"):
                rp = resoudre("S1", float(s0["berth"]), 5, float(prix), SOURCE)
            if rp["status"] == "Optimal":
                st.success(" → ".join(nom(p) for p in rp["route"]) +
                           f" · {rp['co2']:,.0f} t CO₂ · {rp['cost'] / 1000:,.0f} k€".replace(",", " "))
            else:
                st.error(rp["status"])
        st.caption("Au-delà de 120–130 €/t, l'optimum passe par Tunis (hors UE, ETS à 50 %) et émet plus de CO₂. "
                   "Résultat fragile : le gain n'est que de 4 k€ sur 660 k€ et disparaît si les distances sont allongées de 4,7 %.")

        if session_neo4j and cle != "S0":
            st.subheader("Garder la trace dans Neo4j")
            if st.button("Écrire l'itinéraire affiché dans le graphe (nœud Route)"):
                ident = cle if cle in ("S1", "S2", "S3") else "PERSO"
                nv.ecrire_route(session_neo4j, {**r, "scen": ident}, etiquette)
                st.success(f"Route « {ident} » écrite dans Neo4j (relations HAS_LEG et ASSIGNED_TO).")

# ================================================================== 6. HYPOTHÈSES
with onglets[5]:
    st.subheader("Hypothèses et limites")
    st.markdown(f"""
- **Consommation** : F = a + b·v³ calibrée sur THETIS-MRV 2025 du Seaview ; valable de 12 à 18 nœuds.
- **Distances** : searoute, environ 5 % sous les routes réelles.
- **Temps** : départ le 7/08 à 18 h, retour le 14/08 à 9 h (159 h) ; escales de 8 à 14 h, arrivée 7–13 h
  (Ibiza ≥ 11 h 30), départ avant 23 h, une escale par jour au plus.
- **ETS** : 100 % des émissions entre ports UE et à quai UE, 50 % si un port est hors UE (Tunis), CH₄ et N₂O inclus (+1,56 %).
- **Prix** : carburant {mc.PC:.1f} €/t ; carbone 82,3 €/t (août 2026), 138 €/t (S2), 109,1 €/t (S3) ;
  électricité 0,18 €/kWh, 1 t de carburant = 5 000 kWh.
- **S3 (2030)** : branchement électrique dans tous les ports UE **accostés à quai** ; Ajaccio (mouillage) reste au carburant.
- **Météo** : semaine calme ({zones.hs_max_m.max()} m de houle au plus) : aucun trajet exclu (seuil {HS_MAX} m).
- **Non modélisé** : attrait touristique des ports, taxes portuaires, plusieurs navires.
- **Tunis** : bascule fragile (gain de 4 k€ sur 660 k€, moins que l'incertitude sur les distances).
""")
    st.caption("Les résultats de l'onglet Scénarios sont précalculés par precalculer.py avec le même modèle ; "
               "les autres onglets sont recalculés en direct.")
