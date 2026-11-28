"""Tableau de bord Streamlit : streamlit run slr/ui/streamlit_app.py"""
from __future__ import annotations

import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))   # racine du projet (sans pip install)

import streamlit as st

from slr.ui.backend import get_backend

st.set_page_config(page_title="SLRResearchAI", page_icon="📚", layout="wide")
be = get_backend()

st.title("📚 SLRResearchAI")
st.caption("Importez des articles, interrogez le corpus et consultez les sources.")

with st.sidebar:
    st.header("Importer des articles")
    ups = st.file_uploader("PDF / TXT (plusieurs fichiers)", type=["pdf", "txt", "md"], accept_multiple_files=True)
    if ups and st.button("Indexer"):
        rep = be.ingest_uploads([(u.name, u.getvalue()) for u in ups])
        st.success(f"{rep['papers_added']} article(s), {rep['chunks_added']} chunk(s)")
        for s in rep["skipped"]:
            st.warning(f"{s['source']} : {s['reason']}")
        for a in rep["security_alerts"]:
            st.error(f"Instruction suspecte retirée ({a['paper_id']} p.{a['page']})")
    with st.expander("Importer par DOI ou URL"):
        ref = st.text_input("Référence")
        if ref and st.button("Importer la référence"):
            rep = be.ingest_ref(ref)
            st.json(rep)

try:
    stats = be.stats()
except Exception as exc:                                   # noqa: BLE001
    st.error(f"Backend indisponible : {exc}")
    st.stop()

c = st.columns(2)
c[0].metric("Articles dans le corpus", stats["papers"])
c[1].metric("Passages indexés", stats["chunks"])
with st.expander("Détails techniques"):
    st.write(f"Fournisseur LLM : **{stats['llm_provider']}** · embedder : **{stats['embedder']}** · vecteurs : **{stats['vector_backend']}**")

with st.expander("Historique des recherches"):
    runs = be.runs(20)
    if runs:
        st.dataframe([{"Question": r["question"], "Mode": r["mode"], "Sans réponse": r["abstained"]}
                      for r in runs], use_container_width=True)
    else:
        st.info("Aucune recherche pour le moment.")
