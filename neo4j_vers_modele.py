"""
Chaîne complète du projet : Neo4j  →  requêtes Cypher  →  PLNE (modele_croisiere.py)  →  routes réécrites dans Neo4j.

Avant de lancer :
  1. Neo4j Desktop : l'instance doit être démarrée (RUNNING) et le graphe importé (import_neo4j.cypher).
  2. pip install neo4j "pulp==2.9.0" pandas numpy highspy
  3. Ce fichier, modele_croisiere.py et les CSV dans le même dossier.
Lancer :  python neo4j_vers_modele.py   (le mot de passe Neo4j est demandé au clavier, il n'est écrit nulle part)
"""
import getpass
import pandas as pd
from neo4j import GraphDatabase
import modele_croisiere as mc

URI = "bolt://localhost:7687"   # bolt (neo4j:// échoue en local sur Neo4j Desktop)
NAVIRE = "MSC Seaview"
HS_MAX = 2.5            # m : houle maximale tolérée sur un trajet (seuil de confort, choisi par nous)

# ------------------------------------------------------------------ requêtes Cypher
Q1_PORTS_COMPATIBLES = """
// Q1 : ports compatibles avec le navire (tirant d'eau, longueur) et leurs propriétés utiles au modèle
MATCH (s:Ship {name: $navire})-[:COMPATIBLE_WITH]->(p:Port)
RETURN p.locode AS locode, p.name AS nom, p.eu AS eu, p.shore_power AS branchement,
       p.quota_ships_day AS quota, p.quota_big_ships_day AS quota_grands
ORDER BY locode
"""

Q2_TRAJETS_ETS = """
// Q2 : chaque trajet, sa distance et sa couverture ETS (kappa = 1 ou 0,5)
MATCH (a:Port)<-[:DEPARTS_FROM]-(l:Leg)-[:ARRIVES_AT]->(b:Port)
RETURN a.locode AS de, b.locode AS vers, l.distance_nm AS distance_nm, l.kappa_ets AS kappa
"""

Q3_TRAJETS_HOULE = """
// Q3 : trajets qui traversent une zone où la houle maximale dépasse le seuil
MATCH (a:Port)<-[:DEPARTS_FROM]-(l:Leg)-[c:CROSSES]->(w:WeatherZone)
MATCH (l)-[:ARRIVES_AT]->(b:Port)
WHERE w.hs_max_m > $hs_max
RETURN a.locode AS de, b.locode AS vers, collect(w.name) AS zones
"""

Q4_PALMA = """
// Q4a : jours où Palma peut accueillir le Seaview (3 paquebots par jour, dont 1 seul de plus de 5 000 passagers)
MATCH (p:Port {locode: 'ESPMI'})
UNWIND range(8, 13) AS jour
WITH p, jour, localdatetime({year: 2026, month: 8, day: jour}) AS d0
OPTIONAL MATCH (c:Call)-[:CALLS_AT]->(p)
  WHERE NOT c.is_seaview AND c.arrival < d0 + duration('P1D') AND c.departure > d0
WITH p, jour, count(c) AS autres, sum(CASE WHEN c.plus_de_5000_max THEN 1 ELSE 0 END) AS autres_grands
RETURN jour, autres, autres_grands,
       (autres + 1 <= p.quota_ships_day AND autres_grands + 1 <= p.quota_big_ships_day) AS possible
ORDER BY jour
"""

Q4_IBIZA = """
// Q4b : jours où Ibiza peut accueillir le Seaview (2 grands paquebots à quai en même temps)
MATCH (p:Port {locode: 'ESIBZ'})
UNWIND range(8, 13) AS jour
WITH p, jour, localdatetime({year: 2026, month: 8, day: jour}) AS d0
OPTIONAL MATCH (c:Call)-[:CALLS_AT]->(p)
  WHERE NOT c.is_seaview AND c.grand_ibiza AND c.arrival < d0 + duration('P1D') AND c.departure > d0
WITH p, jour, count(c) AS autres_grands
RETURN jour, autres_grands, (autres_grands + 1 <= p.quota_ships_day) AS possible
ORDER BY jour
"""

Q5_PRIX = """
// Q5 : prix utilisés par l'objectif
MATCH (x:Price) RETURN x.code AS code, x.value AS valeur
"""

Q6_REGLES_ROUTE = """
// Q6 : contraintes applicables au navire sur une route donnée (trajet par trajet)
MATCH (r:Route {id: $route})-[h:HAS_LEG]->(l:Leg)-[:ARRIVES_AT]->(p:Port)
OPTIONAL MATCH (l)-[:SUBJECT_TO]->(rl:Regulation)
OPTIONAL MATCH (rp:Regulation)-[:APPLIES_TO]->(p)
RETURN h.ordre AS ordre, l.id AS trajet, l.kappa_ets AS kappa, p.name AS arrivee,
       collect(DISTINCT rl.code) AS regles_trajet, collect(DISTINCT rp.code) AS regles_port
ORDER BY ordre
"""

ECRIRE_ROUTE = """
// Réécriture d'un itinéraire optimisé dans le graphe (nœud Route + HAS_LEG + ASSIGNED_TO)
MERGE (r:Route {id: $id})
SET r += $props
WITH r
OPTIONAL MATCH (r)-[old:HAS_LEG]->() DELETE old
WITH DISTINCT r
UNWIND $trajets AS t
MATCH (l:Leg {id: t.id})
MERGE (r)-[h:HAS_LEG {ordre: t.ordre}]->(l)
SET h.vitesse_kn = t.vitesse
WITH DISTINCT r
MATCH (s:Ship {name: $navire})
MERGE (s)-[:ASSIGNED_TO]->(r)
"""

VERIFS = {
    "ports de la route non compatibles avec le navire (doit être vide)": """
        MATCH (r:Route)-[:HAS_LEG]->(:Leg)-[:ARRIVES_AT]->(p:Port)
        WHERE NOT (:Ship {name: $navire})-[:COMPATIBLE_WITH]->(p)
        RETURN r.id AS route, p.name AS port""",
    "routes qui ne forment pas un circuit depuis Marseille (doit être vide)": """
        MATCH (r:Route)-[h:HAS_LEG]->(l:Leg)-[:DEPARTS_FROM]->(a:Port)
        MATCH (l)-[:ARRIVES_AT]->(b:Port)
        WITH r, h.ordre AS o, a.locode AS de, b.locode AS vers ORDER BY o
        WITH r, collect(de) AS d, collect(vers) AS v
        WHERE d[0] <> 'FRMRS' OR v[size(v) - 1] <> 'FRMRS'
           OR any(i IN range(0, size(d) - 2) WHERE v[i] <> d[i + 1])
        RETURN r.id AS route""",
    "trajets des routes dans une zone de houle trop forte (doit être vide)": """
        MATCH (r:Route)-[:HAS_LEG]->(l:Leg)-[:CROSSES]->(w:WeatherZone)
        WHERE w.hs_max_m > $hs_max
        RETURN r.id AS route, l.id AS trajet, w.name AS zone""",
    "trajets à couverture ETS réduite (Tunis)": """
        MATCH (r:Route)-[h:HAS_LEG]->(l:Leg) WHERE l.kappa_ets < 1
        RETURN r.id AS route, h.ordre AS ordre, l.id AS trajet, l.kappa_ets AS kappa ORDER BY route, ordre""",
}


def lire(session, requete, **params):
    return pd.DataFrame([r.data() for r in session.run(requete, navire=NAVIRE, hs_max=HS_MAX, **params)])


def charger_depuis_neo4j(session):
    """Remplace les données lues dans les CSV par celles du graphe (mêmes noms que dans modele_croisiere)."""
    ports = lire(session, Q1_PORTS_COMPATIBLES)
    legs = lire(session, Q2_TRAJETS_ETS)
    houle = lire(session, Q3_TRAJETS_HOULE)
    palma = lire(session, Q4_PALMA)
    ibiza = lire(session, Q4_IBIZA)
    prix = lire(session, Q5_PRIX).set_index("code")["valeur"]

    eu = dict(zip(ports.locode, ports.eu))
    mc.P = [p for p in ports.locode if p != mc.O]
    mc.V = [mc.O] + mc.P
    mc.eu = {**mc.eu, **eu}
    mc.dist = {(r.de, r.vers): r.distance_nm for r in legs.itertuples()}
    K = {(r.de, r.vers): r.kappa for r in legs.itertuples()}
    mc.kappa = lambda i, j: K[(i, j)]
    mc.ARCS_INTERDITS = {(r.de, r.vers) for r in houle.itertuples()} if len(houle) else set()
    for d in mc.DAYS:                                    # jour d du modèle = d+7 août
        if "ESPMI" in mc.P:
            mc.A[("ESPMI", d)] = int(palma.set_index("jour").loc[d + 7, "possible"])
        if "ESIBZ" in mc.P:
            mc.A[("ESIBZ", d)] = int(ibiza.set_index("jour").loc[d + 7, "possible"])
    mc.PC = prix["CARBURANT_SEAVIEW"]
    mc.ELEC = prix["ELEC_QUAI_UE"]
    mc.EUA = {"S0": prix["EUA_AOUT_2026"], "S1": prix["EUA_AOUT_2026"], "S2": prix["EUA_CHER"], "S3": prix["EUA_2030_PREV"]}

    print(f"Q1 : {len(ports)} ports compatibles (dont Marseille) :", ", ".join(ports.nom))
    print(f"Q2 : {len(legs)} trajets ; kappa = 0,5 sur", int((legs.kappa < 1).sum()), "trajets")
    print(f"Q3 : {len(mc.ARCS_INTERDITS)} trajets exclus pour houle > {HS_MAX} m")
    print("Q4 : Palma possible les", [j for j, ok in zip(palma.jour, palma.possible) if ok], "août ;",
          "Ibiza possible les", [j for j, ok in zip(ibiza.jour, ibiza.possible) if ok], "août")


Q_ECRIRE_METEO = """
// Météo en direct : la prévision Open-Meteo remplace la houle d'août 2026 dans les nœuds WeatherZone
UNWIND $zones AS z
MATCH (w:WeatherZone {id: z.id})
SET w.hs_max_aout_m = coalesce(w.hs_max_aout_m, w.hs_max_m),
    w.hs_max_m = z.hs, w.source_houle = z.source, w.maj_houle = z.maj
RETURN count(w) AS n
"""

Q_RETABLIR_METEO = """
// Retour aux données du projet (août 2026)
MATCH (w:WeatherZone) WHERE w.hs_max_aout_m IS NOT NULL
SET w.hs_max_m = w.hs_max_aout_m, w.source_houle = 'CSV août 2026'
RETURN count(w) AS n
"""


def ecrire_meteo(session, hs_par_zone, maj, source="Open-Meteo Marine, prévision 7 jours"):
    """Écrit la houle (m) dans les nœuds WeatherZone ; renvoie le nombre de zones mises à jour."""
    zones = [dict(id=z, hs=float(h), maj=maj, source=source) for z, h in hs_par_zone.items()]
    return session.run(Q_ECRIRE_METEO, zones=zones).single()["n"]


def retablir_meteo(session):
    return session.run(Q_RETABLIR_METEO).single()["n"]


def trajets_houle(session, seuil):
    """Q3 relancée avec le seuil choisi : trajets à exclure, lus dans le graphe."""
    return {(r["de"], r["vers"]) for r in session.run(Q3_TRAJETS_HOULE, hs_max=float(seuil))}


def ecrire_route(session, r, nom):
    trajets = [dict(id=f"{l.i}-{l.j}", ordre=k + 1, vitesse=float(l.v)) for k, l in enumerate(r["legs"].itertuples())]
    props = dict(name=nom, scenario=r["scen"], prix_carbone_eur_t=float(r["eua"]),
                 distance_nm=round(float(r["dist"]), 1), temps_quai_h=round(float(r["berth"]), 1),
                 carburant_t=round(float(r["fuel"]), 1), co2_t=round(float(r["co2"])), cout_eur=round(float(r["cost"])),
                 source="PLNE (modele_croisiere.py) alimenté par Cypher")
    session.run(ECRIRE_ROUTE, id=r["scen"], props=props, trajets=trajets, navire=NAVIRE).consume()


if __name__ == "__main__":
    mdp = getpass.getpass("Mot de passe Neo4j : ")
    with GraphDatabase.driver(URI, auth=("neo4j", mdp)) as driver, driver.session() as session:
        charger_depuis_neo4j(session)
        s0 = mc.evaluer_s0()
        noms = {"S1": "Itinéraire optimisé 2026 (PLNE)", "S2": "Itinéraire optimisé, carbone cher (PLNE)",
                "S3": "Itinéraire optimisé, horizon 2030 (PLNE)"}
        for sc in ["S1", "S2", "S3"]:
            r = mc.resoudre(sc, eps=s0["berth"])
            mc.afficher(r)
            ecrire_route(session, r, noms[sc])
        print("\nQ6 : règles applicables sur la route S1")
        print(lire(session, Q6_REGLES_ROUTE, route="S1").to_string(index=False))
        print("\nVérifications dans le graphe")
        for titre, q in VERIFS.items():
            res = lire(session, q)
            print(f"- {titre} : {'rien' if res.empty else ''}")
            if not res.empty:
                print(res.to_string(index=False))
