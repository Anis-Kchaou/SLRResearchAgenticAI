import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3]))   # racine du projet (sans pip install)

import streamlit as st

from slr.config import MODES
from slr.ui.backend import get_backend

st.title("🔎 Recherche")
be = get_backend()
q = st.text_area("Question", placeholder="Ex. How do transformers compare with CNNs in accuracy and cost?")
with st.expander("Options avancées"):
    mode = st.selectbox("Mode RAG", MODES, index=3)
    c = st.columns(4)
    ymin = c[0].number_input("Année min", 0, 2100, 0)
    ymax = c[1].number_input("Année max", 0, 2100, 0)
    authors = c[2].text_input("Auteur(s) (virgules)")
    study = c[3].text_input("Type d'étude (virgules)")
    methods = st.text_input("Méthode / mot-clé dans le texte (virgules)")
filters = {k: v for k, v in {
    "year_min": ymin or None, "year_max": ymax or None,
    "authors": [a.strip() for a in authors.split(",") if a.strip()] or None,
    "study_types": [a.strip() for a in study.split(",") if a.strip()] or None,
    "methods": [a.strip() for a in methods.split(",") if a.strip()] or None}.items() if v}

if st.button("Lancer", disabled=not q.strip()):
    progress_log = st.empty()
    with st.status("Préparation de la recherche…", expanded=True) as progress:
        messages = []

        def update_progress(event):
            status = event["status"]
            message = event["message"]
            if status.startswith("tool_"):
                state = {
                    "tool_started": "DÉMARRAGE",
                    "tool_completed": "TERMINÉ",
                    "tool_failed": "ÉCHEC",
                }.get(status, status)
                message = f"[Outil · {event.get('tool', event['node'])} · {state}] {message}"
            else:
                message = f"[{event['node']}] {message}"
            progress.update(label=message, state="running", expanded=True)
            messages.append(message)
            progress_log.markdown("**Journal d’exécution**\n\n" + "\n\n".join(
                f"- {item}" for item in messages[-30:]
            ))

        res = be.ask(q, mode, filters or None, progress_callback=update_progress)
        progress.update(label="Recherche terminée", state="complete", expanded=False)
    st.session_state["last_result"] = res
    for warning in res.get("warnings", []):
        st.warning(warning)
    st.markdown(res["markdown"])
    b = res["budget"]
    st.caption(f"{b['llm_calls']} appels LLM · {b['searches']} recherches · {b['tokens']} tokens (estim.) · {res['latency_s']} s")
    with st.expander("Voir les passages récupérés"):
        for rq in res["rqs"]:
            st.dataframe([{"chunk": sc["chunk"]["chunk_id"], "page": sc["chunk"]["page"], "score": sc["score"],
                           "composantes": str(sc["components"]), "texte": sc["chunk"]["text"][:160]} for sc in rq["retrieved"]],
                         use_container_width=True)
