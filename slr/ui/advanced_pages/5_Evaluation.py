import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3]))   # racine du projet (sans pip install)

import streamlit as st

from slr.ui.backend import get_backend

st.title("📊 Évaluation scientifique (option avancée)")
be = get_backend()
path = st.text_input("Benchmark", "data/benchmark/benchmark.json")
k = st.slider("k", 1, 10, 5)
if st.button("Comparer RAG fixe / hybride / agentique / agentique+reranking"):
    res = be.evaluate(path, None, k)
    st.markdown(res["markdown"])
    st.bar_chart({m: {kk: v for kk, v in s.items() if kk in ("recall_at_k", "mrr", "ndcg_at_k", "completeness")}
                  for m, s in res["summary"].items()})
