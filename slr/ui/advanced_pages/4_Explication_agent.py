import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3]))   # racine du projet (sans pip install)

import streamlit as st

from slr.ui.backend import get_backend

st.title("🧠 Explication de l'agent (option avancée)")
res = st.session_state.get("last_result")
if not res:
    st.info("Lancez d'abord une question dans la page « Recherche ».")
    st.stop()
st.caption(f"Question : {res['question']} · mode : {res['mode']}")
for ev in res["trace"]:
    with st.expander(f"{ev['step']}. {ev['title']}  ({ev['node']})", expanded=ev["node"] in ("selfrag", "verifier", "report")):
        st.write(ev["detail"])
st.subheader("Réponse finale")
st.markdown(res["markdown"])
