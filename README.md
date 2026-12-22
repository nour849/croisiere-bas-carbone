# Croisière bas carbone en Méditerranée occidentale

**▶ Tableau de bord en ligne : https://croisiere-bas-carbone.streamlit.app/**
**📄 Poster (PDF) : [poster_croisiere_bas_carbone.pdf](poster/poster_croisiere_bas_carbone.pdf)**

Projet de recherche opérationnelle – Nour Sahnoun, ESSAI, 2e année cycle ingénieur, décembre 2026.
Itinéraire et vitesses d'une croisière (MSC Seaview, 7–14 août 2026, départ Marseille) parmi 13 ports :
graphe Neo4j → requêtes Cypher → PLNE (PuLP + HiGHS) → tableau de bord Streamlit.

## Lancer en local
    pip install -r requirements.txt
    python -m streamlit run app.py

Neo4j est facultatif : sans base, l'application lit les CSV de `datasets/`.
Météo : Open-Meteo Marine (CC BY 4.0).
