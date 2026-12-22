"""
Robustesse (Monte-Carlo) : on tire au hasard les incertitudes du projet et on relance le PLNE (règles 2026, ε = 50,5 h).
  - distances : × U(1,00 ; 1,08)   (searoute sous-estime les routes de 4,5 à 7,7 %)
  - prix du carburant : × U(0,85 ; 1,15)   (fourchettes des prix d'août)
  - prix du carbone : U(80 ; 160) €/t      (de 2026 à la prévision haute de 2030)
Sortie : resultats/robustesse.csv (une ligne par tirage). Lancer :  python robustesse.py   (≈ 10 min)
"""
from pathlib import Path

import numpy as np
import pandas as pd

import modele_croisiere as mc

N_TIRAGES, GRAINE = 60, 2026
RES = Path(__file__).resolve().parent / "resultats"

if __name__ == "__main__":
    RES.mkdir(exist_ok=True)
    rng = np.random.default_rng(GRAINE)
    dist0, pc0 = dict(mc.dist), mc.PC
    eps = mc.evaluer_s0()["berth"]
    lignes = []
    for k in range(N_TIRAGES):
        fd, fp, eua = rng.uniform(1.00, 1.08), rng.uniform(0.85, 1.15), rng.uniform(80, 160)
        mc.dist = {e: d * fd for e, d in dist0.items()}
        mc.PC = pc0 * fp
        r = mc.resoudre("S1", eps=eps, eua=eua)
        lignes.append(dict(tirage=k + 1, facteur_distance=fd, facteur_carburant=fp, prix_carbone=eua,
                           status=r["status"], tunis="TNLGN" in r.get("route", []),
                           route=" → ".join(mc.ports.loc[p, "name"] for p in r.get("route", [])),
                           cout_eur=r.get("cost"), co2_t=r.get("co2"), dist_nm=r.get("dist")))
        print(k + 1, lignes[-1]["route"][:60], round(lignes[-1]["cout_eur"] or 0))
    mc.dist, mc.PC = dist0, pc0
    pd.DataFrame(lignes).to_csv(RES / "robustesse.csv", index=False)
    print("fait :", RES / "robustesse.csv")
