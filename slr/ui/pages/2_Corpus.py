import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3]))   # racine du projet (sans pip install)

import streamlit as st

from slr.ui.backend import get_backend

st.title("📚 Corpus d'articles")
be = get_backend()
papers = be.papers()
if not papers:
    st.info("Importez d'abord des articles depuis l'accueil.")
    st.stop()
pid = st.selectbox("Article", [p["paper_id"] for p in papers],
                   format_func=lambda i: next(p["title"] for p in papers if p["paper_id"] == i))
d = be.paper_detail(pid)
st.header(d["title"])
st.write(", ".join(d["authors"]) or "—", "·", d["year"] or "—", "·", d["doi"] or "—")
st.subheader("Résumé")
st.write(d["abstract"] or "—")
st.caption(f"{len(d['chunks'])} passage(s) indexé(s) · sections : {', '.join(d['sections']) or 'non renseignées'}")
st.subheader("Passages")
for c in d["chunks"]:
    with st.expander(f"Page {c['page']} · {c['section'] or 'sans section'}"):
        st.write(c["text"])
