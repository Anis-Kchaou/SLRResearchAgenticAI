import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3]))   # racine du projet (sans pip install)

import streamlit as st

from slr.ui.backend import get_backend

st.title("⚖️ Comparaison d'articles (option avancée)")
be = get_backend()
papers = be.papers()
ids = st.multiselect("Articles à comparer", [p["paper_id"] for p in papers], default=[p["paper_id"] for p in papers][:4],
                     format_func=lambda i: next(p["title"] for p in papers if p["paper_id"] == i))
if ids:
    rows = be.compare(ids)
    st.dataframe([{"Article": r["title"], "Année": r["year"], "Méthode": r["method"], "Dataset": r["dataset"],
                   "Résultat": r["result"], "Métriques": r.get("metrics", ""), "Limites": r["limits"]} for r in rows],
                 use_container_width=True)
