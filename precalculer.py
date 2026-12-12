"""
Précalcule les résultats affichés par le tableau de bord (et les figures du poster) :
  resultats/resultats_scenarios.csv   S0 à S3 à temps à quai égal à S0
  resultats/front_epsilon.csv         courbes ε (S1, S2, S3), ε = 40 ... 70 h
  resultats/balayage_prix_carbone.csv règles S1, prix du carbone de 80 à 300 €/t
Lancer :  python precalculer.py      (quelques minutes ; HiGHS)
"""
from pathlib import Path
import pandas as pd
import modele_croisiere as mc

RES = Path(__file__).resolve().parent / "resultats"
RES.mkdir(exist_ok=True)


def ligne(r):
    """Une ligne de tableau à partir d'un résultat de mc.resoudre / mc.evaluer_s0."""
    if r["status"] != "Optimal":
        return dict(status=r["status"], scen=r["scen"], eua=r["eua"])
    return dict(status="Optimal", scen=r["scen"], eua=r["eua"],
                route=" → ".join(mc.ports.loc[p, "name"] for p in r["route"]), tunis="TNLGN" in r["route"],
                dist_nm=r["dist"], quai_h=r["berth"], carburant_t=r["fuel"], co2_t=r["co2"], cout_eur=r["cost"],
                cout_carb=r["cost_fuel"], cout_ets=r["cost_ets"], cout_elec=r["cost_elec"],
                vmoy=r["dist"] / (mc.T - r["berth"]))


if __name__ == "__main__":
    s0 = mc.evaluer_s0()
    eps0 = s0["berth"]
    rows = [ligne(s0)] + [ligne(mc.resoudre(sc, eps=eps0)) for sc in ["S1", "S2", "S3"]]
    pd.DataFrame(rows).to_csv(RES / "resultats_scenarios.csv", index=False)
    print("scénarios : fait")

    front = []
    for sc in ["S1", "S2", "S3"]:
        for eps in [40 + 2.5 * k for k in range(13)]:
            front.append({**ligne(mc.resoudre(sc, eps=eps)), "eps": eps, "scen_req": sc})
        print("front", sc, ": fait")
    pd.DataFrame(front).to_csv(RES / "front_epsilon.csv", index=False)

    prix = [80, 90, 100, 110, 120, 130, 140, 150, 160, 170, 180, 190, 200, 250, 300]
    sweep = [{**ligne(mc.resoudre("S1", eps=eps0, eua=p)), "eua_req": p} for p in prix]
    pd.DataFrame(sweep).to_csv(RES / "balayage_prix_carbone.csv", index=False)
    print("balayage : fait")
