"""
Trajectoire heure par heure d'un itinéraire (résultat de modele_croisiere.resoudre ou evaluer_s0) :
position du navire, état (en mer, attente, escale) et cumul du carburant, du CO2 et du coût.
Sert au replay animé, au chronogramme et aux mini-courbes du tableau de bord.
Les cumuls suivent exactement l'objectif du PLNE (même charge hôtel a, même propulsion b v³, même ETS).
"""
import math

import numpy as np
import pandas as pd

import modele_croisiere as mc


def _nm(p, q):
    """Distance orthodromique (milles) entre deux points [lon, lat]."""
    lo1, la1, lo2, la2 = map(math.radians, (p[0], p[1], q[0], q[1]))
    h = math.sin((la2 - la1) / 2) ** 2 + math.cos(la1) * math.cos(la2) * math.sin((lo2 - lo1) / 2) ** 2
    return 2 * 3440.065 * math.asin(math.sqrt(h))


def point_sur_trace(coords, f):
    """Point à la fraction f (0–1) de la longueur d'une polyligne [[lon, lat], ...]."""
    if f <= 0:
        return coords[0]
    if f >= 1:
        return coords[-1]
    seg = [_nm(coords[k], coords[k + 1]) for k in range(len(coords) - 1)]
    cible, cum = f * sum(seg), 0.0
    for k, L in enumerate(seg):
        if cum + L >= cible and L > 0:
            u = (cible - cum) / L
            return [coords[k][0] + u * (coords[k + 1][0] - coords[k][0]),
                    coords[k][1] + u * (coords[k + 1][1] - coords[k][1])]
        cum += L
    return coords[-1]


def segments(r, quai_elec=None):
    """Liste des phases de la semaine : (début h, fin h, état, détail, débit carburant t/h, part ETS, €/h élec)."""
    quai_elec = (r["scen"] == "S3") if quai_elec is None else quai_elec
    legs = r["legs"].reset_index(drop=True)
    calls = r["calls"].reset_index(drop=True)
    phases, dep = [], 0.0
    for k, l in legs.iterrows():
        v = float(l.v)
        t_mer = float(l.d) / v
        arr = float(calls.t[k]) if k < len(calls) else mc.T
        phases.append((dep, dep + t_mer, "mer", (l.i, l.j, v), mc.a + mc.b * v ** 3, float(l.kappa), 0.0))
        if arr - (dep + t_mer) > 1e-6:
            phases.append((dep + t_mer, arr, "attente", (l.i, l.j, v), mc.a, float(l.kappa), 0.0))
        if k < len(calls):
            p, s = calls.port[k], float(calls.s[k])
            branche = quai_elec and mc.eu[p] and mc.quai[p]
            phases.append((arr, arr + s, "escale", (p,), 0.0 if branche else mc.a, 1.0 if mc.eu[p] else 0.0,
                           mc.ELEC * mc.KWH_PER_T * mc.a if branche else 0.0))
            dep = arr + s
    return phases


def cumuls(r, pas=1.0):
    """DataFrame horaire : h, date, état, lieu, carburant, CO2 et coût cumulés (€)."""
    pE = r["eua"]
    ph = segments(r)
    hs = np.arange(0, mc.T + 1e-9, pas)
    rows = []
    for h in hs:
        fuel = ets = elec = 0.0
        etat, lieu = "arrivée", "Marseille"
        for (h0, h1, e, det, f, kap, el) in ph:
            dt = max(0.0, min(h, h1) - h0)
            fuel += f * dt
            ets += mc.CO2E * mc.CF * kap * f * dt
            elec += el * dt
            if h0 <= h < h1:
                etat = e
                lieu = mc.ports.loc[det[0], "name"] if e == "escale" else \
                    f"{mc.ports.loc[det[0], 'name']} → {mc.ports.loc[det[1], 'name']}"
        rows.append(dict(h=h, date=mc.T0 + pd.Timedelta(hours=float(h)), etat=etat, lieu=lieu,
                         fuel=fuel, co2=mc.CF * fuel, cout=mc.PC * fuel + pE * ets + elec))
    return pd.DataFrame(rows)


def positions(r, traces, pas=1.0):
    """Positions [lon, lat] heure par heure ; traces(i, j) renvoie le tracé searoute du trajet."""
    ph = segments(r)
    out = []
    for h in np.arange(0, mc.T + 1e-9, pas):
        pos = None
        for (h0, h1, e, det, *_r) in ph:
            if h0 <= h < h1 or (h >= h1 and h1 == ph[-1][1]):
                if e == "mer":
                    pos = point_sur_trace(traces(det[0], det[1]), (h - h0) / (h1 - h0))
                elif e == "attente":
                    pos = traces(det[0], det[1])[-1]
                else:
                    pos = [mc.ports.loc[det[0], "lon"], mc.ports.loc[det[0], "lat"]]
                if h0 <= h < h1:
                    break
        out.append(pos if pos else [mc.ports.loc[mc.O, "lon"], mc.ports.loc[mc.O, "lat"]])
    return out