"""
Croisière bas carbone – MSC Seaview, 7-14 août 2026, départ Marseille.
Modèle PLNE (sujet, section 4) : choix des escales, de leur ordre, des jours, des horaires
et des vitesses ; objectif f1 = coût carburant + carbone (EU ETS) ; f2 = temps à quai (ε-contrainte).

Utilisation :  python modele_croisiere.py         (lit les CSV dans le dossier DATA ci-dessous)
Bibliothèques :  pip install "pulp==2.9.0" pandas numpy highspy
"""
import time
from pathlib import Path
import numpy as np
import pandas as pd
import pulp

_ICI = Path(__file__).resolve().parent
# dossier qui contient les CSV : datasets/ (ou dataset/) à côté du script, sinon le dossier du script lui-même
DATA = next((d for d in (_ICI / "datasets", _ICI / "dataset", _ICI) if (d / "ports.csv").exists()), _ICI)

# ---------------------------------------------------------------- données
ports = pd.read_csv(DATA / "ports.csv").set_index("locode")
legs = pd.read_csv(DATA / "legs.csv")
dist = {(r.from_locode, r.to_locode): r.distance_nm for r in legs.itertuples()}
cal = pd.read_csv(DATA / "calibration_2025.csv").set_index("param")["value"]
pr = pd.read_csv(DATA / "prices.csv").set_index("code")["value"]
ship = pd.read_csv(DATA / "ship.csv").iloc[0]
ref = pd.read_csv(DATA / "reference_itinerary.csv").dropna(subset=["locode"]).reset_index(drop=True)

a = cal["a_t_per_h"]            # t/h, charge hôtel (et consommation à quai)
b = cal["b_t_per_h_kn3"]        # t/h/nœud³, propulsion
CF = 3.144                      # t CO2 / t carburant (MRV 2025 du Seaview)
CO2E = 1.0156                   # CH4 + N2O inclus dans l'ETS à partir de 2026
PC = pr["CARBURANT_SEAVIEW"]    # €/t, mélange 67 % fioul lourd / 33 % gazole marin
EUA = {"S0": pr["EUA_AOUT_2026"], "S1": pr["EUA_AOUT_2026"], "S2": pr["EUA_CHER"], "S3": pr["EUA_2030_PREV"]}
ELEC = pr["ELEC_QUAI_UE"]       # €/kWh
KWH_PER_T = 5000.0              # 1 t de carburant = 5 MWh électriques (200 g/kWh, hypothèse)
eu = ports["eu"].astype(bool).to_dict()
quai = (ports["acces"] == "quai").to_dict()     # branchement électrique possible seulement à quai (pas au mouillage)

O = "FRMRS"                                     # Marseille, départ et retour
V = list(ports.index)
# C8 : compatibilité navire–port (tirant d'eau, longueur)
P = [p for p in V if p != O
     and (pd.isna(ports.loc[p, "max_draft_m"]) or ports.loc[p, "max_draft_m"] >= ship.draft_m)
     and (pd.isna(ports.loc[p, "max_loa_m"]) or ports.loc[p, "max_loa_m"] >= ship.loa_m)]
V = [O] + P

T0 = pd.Timestamp("2026-08-07 18:00")          # départ de Marseille = heure 0 du modèle
T = 159.0                                       # retour à Marseille le 14/08 à 09:00
DAYS = range(1, 7)                              # jours d'escale possibles : 8/08 ... 13/08
VS = np.arange(12, 18.01, 0.5)                  # vitesses permises (domaine de validité de la calibration)
SMIN, SMAX = 8.0, 14.0                          # durée d'escale (h)
ARR_MIN, ARR_MAX, DEP_MAX = 7.0, 13.0, 23.0     # fenêtres horaires (heure locale)
arr_min = {p: (11.5 if p == "ESIBZ" else ARR_MIN) for p in V}   # Ibiza : arrivée ≥ 11 h 30
shift = {p: (1.0 if p == "TNLGN" else 0.0) for p in V}          # Tunis à UTC+1 (heure de Paris − 1 h)

# C7 : jours où le port peut accueillir le Seaview (port_calendar.csv, base stricte)
A = {(p, d): 1 for p in P for d in DAYS}
for d in DAYS:
    if d != 2:
        A[("ESPMI", d)] = 0                     # Palma : seulement le dimanche 9/08
A[("ESIBZ", 6)] = 0                             # Ibiza : pas le 13/08


ARCS_INTERDITS = set()                          # C9 : trajets exclus (houle), remplis par Q3 depuis Neo4j


def kappa(i, j):
    """Part des émissions du trajet couverte par l'ETS (1 entre deux ports UE, 0,5 sinon)."""
    return 1.0 if (eu[i] and eu[j]) else 0.5


# ---------------------------------------------------------------- S0 : itinéraire réel
def evaluer_s0(scen="S0"):
    pE = EUA[scen]
    rows, stays = [], []
    for k in range(len(ref) - 1):
        A_, B_ = ref.loc[k], ref.loc[k + 1]
        h = (pd.Timestamp(B_.arrival) - pd.Timestamp(A_.departure)).total_seconds() / 3600
        d = dist[(A_.locode, B_.locode)]
        rows.append(dict(i=A_.locode, j=B_.locode, d=d, g=h, v=d / h, kappa=kappa(A_.locode, B_.locode),
                         prop=b * (d / h) ** 3 * h))
        if k > 0:
            stays.append((A_.locode, A_.stay_h))
    L = pd.DataFrame(rows)
    fuel = (a * L.g + L.prop).sum() + sum(a * s for _, s in stays)
    ets = CO2E * CF * ((L.kappa * (a * L.g + L.prop)).sum() + sum(a * s for p, s in stays if eu[p]))
    calls = pd.DataFrame([dict(port=p, s=s, t=(pd.Timestamp(ref.loc[k + 1].arrival) - T0).total_seconds() / 3600)
                          for k, (p, s) in enumerate(stays)])
    return dict(status="Optimal", scen="S0", eua=pE, route=list(ref.locode), legs=L, calls=calls,
                fuel=fuel, co2=CF * fuel, ets_t=ets, cost_fuel=PC * fuel, cost_ets=pE * ets, cost_elec=0.0,
                cost=PC * fuel + pE * ets, berth=sum(s for _, s in stays), dist=L.d.sum())


# ---------------------------------------------------------------- PLNE
def resoudre(scen="S1", eps=None, N=5, eua=None, imposer=(), interdire=(), tl=300, msg=False, solveur="highs", ports=None,
             quai_max=None, ordre=None, arcs_interdits=(), attrait=None, score_min=None):
    """min f1 sous f2 = temps à quai ≥ eps. scen = S1, S2 (carbone cher) ou S3 (2030, branchement à quai).
    ordre : escales imposées dans cet ordre (le modèle ne choisit plus que jours, horaires et vitesses).
    arcs_interdits : trajets (i, j) exclus en plus de ARCS_INTERDITS (mode crise).
    attrait, score_min : note touristique de chaque port (1 à 5) et score minimal Σ note·durée d'escale (points·h)."""
    pE = EUA[scen] if eua is None else eua
    if ordre:
        ports, N = list(ordre), len(ordre)
    quai_elec = scen == "S3"
    K = range(len(VS))
    P, V = (list(ports), [O] + list(ports)) if ports else (globals()["P"], globals()["V"])
    arcs = [(i, j) for i in V for j in V if i != j]
    m = pulp.LpProblem("croisiere", pulp.LpMinimize)
    x = pulp.LpVariable.dicts("x", arcs, cat="Binary")                         # trajet i -> j
    y = pulp.LpVariable.dicts("y", [(i, j, k) for (i, j) in arcs for k in K], cat="Binary")  # vitesse
    g = pulp.LpVariable.dicts("g", arcs, lowBound=0)                           # durée du trajet (attente comprise)
    z = pulp.LpVariable.dicts("z", P, cat="Binary")                            # port retenu
    w = pulp.LpVariable.dicts("w", [(p, d) for p in P for d in DAYS], cat="Binary")  # port visité le jour d
    t = pulp.LpVariable.dicts("t", P, lowBound=0)                              # heure d'arrivée
    s = pulp.LpVariable.dicts("s", P, lowBound=0)                              # durée d'escale
    M = 2 * T

    m += pulp.lpSum(x[O, j] for j in P) == 1                                    # C1
    m += pulp.lpSum(x[i, O] for i in P) == 1
    for i in P:
        m += pulp.lpSum(x[i, j] for j in V if j != i) == z[i]                  # C2
        m += pulp.lpSum(x[j, i] for j in V if j != i) == z[i]
        m += s[i] >= SMIN * z[i]                                                # C6
        m += s[i] <= SMAX * z[i]
        m += pulp.lpSum(w[i, d] for d in DAYS) == z[i]                          # C7
        m += t[i] >= pulp.lpSum((24 * d - 18 + arr_min[i] + shift[i]) * w[i, d] for d in DAYS)
        m += t[i] <= pulp.lpSum((24 * d - 18 + ARR_MAX + shift[i]) * w[i, d] for d in DAYS)
        m += t[i] + s[i] <= pulp.lpSum((24 * d - 18 + DEP_MAX + shift[i]) * w[i, d] for d in DAYS)
        for d in DAYS:
            m += w[i, d] <= A[(i, d)]
    for d in DAYS:
        m += pulp.lpSum(w[p, d] for p in P) <= 1                                # une escale par jour au plus
    m += pulp.lpSum(z[p] for p in P) == N                                       # C3
    for (i, j) in arcs:
        dd = dist[(i, j)]
        m += pulp.lpSum(y[i, j, k] for k in K) == x[i, j]                       # C4
        m += g[i, j] >= pulp.lpSum(dd / VS[k] * y[i, j, k] for k in K)
        m += g[i, j] <= T * x[i, j]
        dep_i = 0 if i == O else t[i] + s[i]
        if j == O:                                                               # C10 : retour à 09:00 le 14/08
            m += dep_i + g[i, j] >= T - M * (1 - x[i, j])
            m += dep_i + g[i, j] <= T + M * (1 - x[i, j])
        else:                                                                    # C5 : enchaînement (élimine les sous-tours)
            m += t[j] >= dep_i + g[i, j] - M * (1 - x[i, j])
            m += t[j] <= dep_i + g[i, j] + M * (1 - x[i, j])
    for e in set(ARCS_INTERDITS) | set(arcs_interdits):                          # C9 (+ mode crise)
        if e in x:
            m += x[e] == 0
    if ordre:                                                                    # tournée imposée
        seq = [O] + list(ordre) + [O]
        for e in zip(seq[:-1], seq[1:]):
            m += x[e] == 1
    for p in imposer:
        m += z[p] == 1
    for p in interdire:
        m += z[p] == 0
    if eps is not None:
        m += pulp.lpSum(s[p] for p in P) >= eps                                 # ε-contrainte sur f2
    if attrait and score_min is not None:                                        # attrait touristique garanti
        m += pulp.lpSum(attrait.get(p, 3) * s[p] for p in P) >= score_min
    if quai_max is not None:                                                     # test : temps à quai total plafonné
        m += pulp.lpSum(s[p] for p in P) <= quai_max

    prop = {e: pulp.lpSum(b * dist[e] * VS[k] ** 2 * y[e[0], e[1], k] for k in K) for e in arcs}  # b v³ · d/v
    # S3 : branchement à quai dans les ports UE accostés à quai (FuelEU ne vise pas le mouillage, ex. Ajaccio)
    quai_br = pulp.lpSum(s[p] for p in P if eu[p] and quai[p])                  # ports UE branchables
    quai_mouil = pulp.lpSum(s[p] for p in P if eu[p] and not quai[p])           # ports UE au mouillage
    quai_hors = pulp.lpSum(s[p] for p in P if not eu[p])
    fuel = (pulp.lpSum(a * g[e] + prop[e] for e in arcs) + a * quai_hors + a * quai_mouil
            + (0 if quai_elec else a * quai_br))
    ets = CO2E * CF * (pulp.lpSum(kappa(*e) * (a * g[e] + prop[e]) for e in arcs) + a * quai_mouil
                       + (0 if quai_elec else a * quai_br))
    elec = ELEC * KWH_PER_T * a * quai_br if quai_elec else 0
    m += PC * fuel + pE * ets + elec                                             # f1

    t1 = time.time()
    if solveur == "cbc":
        m.solve(pulp.PULP_CBC_CMD(msg=msg, timeLimit=tl, gapRel=1e-6))
    else:
        m.solve(pulp.HiGHS(msg=msg, timeLimit=tl, gapRel=1e-5))
    gap = borne = None
    try:                                        # écart d'optimalité et borne inférieure prouvée par HiGHS
        info = m.solverModel.getInfo()
        gap, borne = info.mip_gap, info.mip_dual_bound
    except Exception:
        pass
    if pulp.LpStatus[m.status] != "Optimal":
        return dict(status=pulp.LpStatus[m.status], scen=scen, eps=eps, eua=pE)
    route, cur, rows = [O], O, []
    while True:
        nxt = next(j for j in V if j != cur and x[cur, j].value() > 0.5)
        k = next(k for k in K if y[cur, nxt, k].value() > 0.5)
        rows.append(dict(i=cur, j=nxt, d=dist[(cur, nxt)], v=VS[k], g=g[cur, nxt].value(), kappa=kappa(cur, nxt)))
        cur = nxt
        route.append(cur)
        if cur == O:
            break
    calls = pd.DataFrame([dict(port=p, day=next(d for d in DAYS if w[p, d].value() > 0.5),
                               t=t[p].value(), s=s[p].value()) for p in route[1:-1]])
    fv, ev = pulp.value(fuel), pulp.value(ets)
    return dict(status="Optimal", scen=scen, eps=eps, eua=pE, route=route, legs=pd.DataFrame(rows), calls=calls,
                fuel=fv, co2=CF * fv, ets_t=ev, cost_fuel=PC * fv, cost_ets=pE * ev,
                cost_elec=pulp.value(elec) if quai_elec else 0.0, cost=pulp.value(m.objective),
                berth=calls.s.sum(), dist=sum(r["d"] for r in rows), secs=time.time() - t1, gap=gap, borne=borne)


def afficher(r):
    if r["status"] != "Optimal":
        print(r)
        return
    print(f'{r["scen"]} (quota {r["eua"]} €/t) : ' + " → ".join(ports.loc[p, "name"] for p in r["route"]))
    for c in r["calls"].itertuples():
        print(f"   {ports.loc[c.port, 'name']:<18} arrivée {T0 + pd.Timedelta(hours=c.t):%a %d/%m %H:%M}  escale {c.s:.1f} h")
    print("   vitesses (nœuds) :", [round(v, 1) for v in r["legs"].v])
    print(f'   {r["dist"]:.1f} milles | {r["berth"]:.1f} h à quai | {r["fuel"]:.1f} t carburant | {r["co2"]:.0f} t CO2 | '
          f'coût {r["cost"]:,.0f} € (carburant {r["cost_fuel"]:,.0f} ; ETS {r["cost_ets"]:,.0f} ; électricité {r["cost_elec"]:,.0f})')


if __name__ == "__main__":
    s0 = evaluer_s0()
    afficher(s0)
    for sc in ["S1", "S2", "S3"]:
        afficher(resoudre(sc, eps=s0["berth"]))
