import sys
from pathlib import Path

import streamlit as st

# Configuration
BASE_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(BASE_DIR / "src"))

st.set_page_config(
    page_title="MaintenanceRAG AI",
    page_icon="⚙️",
    layout="wide"
)


# Chargement du pipeline RAG
@st.cache_resource
def load_rag():
    from rag import generate_answer
    return generate_answer


generate_answer = load_rag()


# En-tete
st.title("⚙️ MaintenanceRAG AI")

st.markdown(
    "Assistant intelligent de maintenance industrielle "
    "pour les variateurs Schneider Electric ATV320."
)

st.divider()


# Barre laterale
with st.sidebar:

    st.header("Configuration")

    st.write("**LLM :** GPT-OSS-120B")
    st.write("**Embeddings :** Multilingual E5 Small")
    st.write("**Index vectoriel :** FAISS")

    top_k = st.slider(
        "Nombre de passages recuperes",
        min_value=1,
        max_value=5,
        value=3
    )

    st.divider()

    st.warning(
        "Prototype academique. Certaines sources "
        "ne sont pas validees manuellement."
    )

    if st.button("Nouvelle conversation"):
        st.session_state.messages = []
        st.rerun()


# Historique
if "messages" not in st.session_state:
    st.session_state.messages = []


# Affichage des sources
def display_sources(sources):

    with st.expander("Passages documentaires recuperes"):

        for source in sources:

            st.markdown(
                f"**{source['chunk_id']}**"
            )

            st.write(
                "Reference :", source["reference"]
            )

            st.write(
                "Page :", source["pdf_page"]
            )

            st.write(
                "Similarite :", round(source["score"], 4)
            )

            if source["indexing_decision"] == "manual_approved":
                st.success("Source approuvee manuellement")
            else:
                st.warning("Source provisoire")

            st.text(source["text"])

            st.divider()


# Affichage de l'historique
for message in st.session_state.messages:

    with st.chat_message(message["role"]):

        st.markdown(message["content"])

        if message.get("sources"):
            display_sources(message["sources"])


# Question utilisateur
question = st.chat_input(
    "Posez votre question technique..."
)

if question:

    st.session_state.messages.append({
        "role": "user",
        "content": question
    })

    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):

        try:

            with st.spinner("Recherche documentaire..."):

                answer, sources = generate_answer(
                    question,
                    top_k=top_k
                )

            st.markdown(answer)

            if sources:
                display_sources(sources)

            st.session_state.messages.append({
                "role": "assistant",
                "content": answer,
                "sources": sources
            })

        except Exception as error:

            st.error(
                f"Erreur de traitement : {error}"
            )


st.divider()

st.caption(
    "MaintenanceRAG AI | Projet Data Science & IA | "
    "Assistant documentaire industriel"
)