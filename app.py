
import sys
import json
import time
from pathlib import Path

import pandas as pd
import streamlit as st


# ============================================================
# 1. CONFIGURATION
# ============================================================

BASE_DIR = Path(__file__).resolve().parent

sys.path.insert(0, str(BASE_DIR / "src"))

PROCESSED_DIR = BASE_DIR / "data" / "processed"
EVALUATION_DIR = BASE_DIR / "data" / "evaluation"
FIGURES_DIR = EVALUATION_DIR / "figures"

st.set_page_config(
    page_title="MaintenanceRAG AI",
    page_icon="⚙️",
    layout="wide",
    initial_sidebar_state="expanded"
)


# ============================================================
# 2. STYLE CSS
# ============================================================

st.markdown("""
<style>

.stApp {
    background-color: #0B1120;
    color: #F8FAFC;
}

[data-testid="stSidebar"] {
    background-color: #111B2E;
    border-right: 1px solid #263449;
}

.block-container {
    padding-top: 2rem;
    padding-bottom: 2rem;
}

h1, h2, h3 {
    color: #F8FAFC;
}

[data-testid="stMetric"] {
    background-color: #152136;
    border: 1px solid #263449;
    border-radius: 12px;
    padding: 18px;
}

[data-testid="stMetricValue"] {
    color: #2DD4BF;
}

.stButton > button {
    border: 1px solid #334155;
    border-radius: 8px;
    background-color: #152136;
    color: #F8FAFC;
    width: 100%;
}

.stButton > button:hover {
    border-color: #2DD4BF;
    color: #2DD4BF;
}

[data-testid="stChatMessage"] {
    background-color: #152136;
    border-radius: 12px;
    border: 1px solid #263449;
    padding: 12px;
}

.hero {
    background: linear-gradient(
        120deg, #152136, #123B40
    );
    border: 1px solid #263449;
    border-radius: 16px;
    padding: 32px;
    margin-bottom: 25px;
}

.hero-title {
    font-size: 34px;
    font-weight: 700;
    color: #F8FAFC;
}

.hero-subtitle {
    color: #CBD5E1;
    font-size: 16px;
    margin-top: 10px;
}

.accent {
    color: #2DD4BF;
}

.section-label {
    color: #2DD4BF;
    font-size: 12px;
    font-weight: 600;
    letter-spacing: 2px;
}

</style>
""", unsafe_allow_html=True)


# ============================================================
# 3. CHARGEMENT DES RESSOURCES
# ============================================================

@st.cache_resource
def load_rag():

    from rag import generate_answer

    return generate_answer


@st.cache_data
def load_json(path):

    if not path.exists():
        return None

    with open(path, encoding="utf-8") as file:
        return json.load(file)


@st.cache_data
def load_csv(path):

    if not path.exists():
        return pd.DataFrame()

    return pd.read_csv(path)


chunks = load_json(
    PROCESSED_DIR / "chunks.json"
) or []

metadata = load_json(
    PROCESSED_DIR / "index_metadata.json"
) or {}

retrieval_summary = load_csv(
    EVALUATION_DIR / "evaluation_summary.csv"
)

generation_summary = load_csv(
    EVALUATION_DIR / "generation_summary.csv"
)

generation_details = load_csv(
    EVALUATION_DIR / "generation_scored.csv"
)


# ============================================================
# 4. ETAT DE SESSION
# ============================================================

if "messages" not in st.session_state:
    st.session_state.messages = []

if "navigation" not in st.session_state:
    st.session_state.navigation = "Vue generale"

if "pending_question" not in st.session_state:
    st.session_state.pending_question = None


def navigate(page):

    st.session_state.navigation = page


def ask_question(question):

    st.session_state.pending_question = question
    st.session_state.navigation = "Assistant IA"


# ============================================================
# 5. FONCTIONS UTILITAIRES
# ============================================================

def get_retrieval_metric(metric):

    if retrieval_summary.empty:
        return None

    if metric not in retrieval_summary.columns:
        return None

    row = retrieval_summary[
        retrieval_summary["Method"] == "V2_Hybrid"
    ]

    if row.empty:
        return None

    return float(row.iloc[0][metric])


def format_percentage(value):

    if value is None:
        return "N/D"

    return f"{value * 100:.2f} %"


def format_latency(value):

    if value is None:
        return "N/D"

    return f"{value:.2f} ms"


def display_sources(sources):
    if not sources:
        return

    def format_score(value):
        try:
            return f"{float(value):.4f}"
        except (TypeError, ValueError):
            return "N/D"

    with st.expander(f"Passages documentaires récupérés ({len(sources)})"):
        st.caption("Les passages récupérés ne sont pas nécessairement tous cités.")
        for source in sources:
            chunk_id = source.get("chunk_id", "N/D")
            original = next((c for c in chunks if c.get("chunk_id") == chunk_id), {})
            source = {**original, **source}
            st.markdown(f"#### {chunk_id}")
            col1, col2, col3 = st.columns(3)
            col1.markdown(f"**Référence :** {source.get('reference', 'N/D')}")
            col2.markdown(f"**Page :** {source.get('pdf_page', 'N/D')}")
            col3.markdown(f"**Document :** {source.get('document_id', 'N/D')}")
            score1, score2, score3 = st.columns(3)
            score1.metric("Sémantique", format_score(source.get("score")))
            score2.metric("Lexical", format_score(source.get("lexical_score")))
            score3.metric("Hybride", format_score(source.get("hybrid_score")))
            if source.get("indexing_decision") == "manual_approved":
                st.success("Source approuvée manuellement")
            else:
                st.warning("Source non confirmée comme approuvée manuellement")
            st.text(str(source.get("text", "Texte indisponible")))
            st.divider()


# ============================================================
# 6. BARRE LATERALE
# ============================================================

with st.sidebar:

    st.markdown("""
    <h2>MaintenanceRAG
        <span style="color:#2DD4BF">AI</span>
    </h2>
    """, unsafe_allow_html=True)

    st.caption("Industrial Knowledge Assistant")

    st.divider()

    st.markdown("**WORKSPACE**")

    page = st.radio(
        "Navigation",
        [
            "Vue generale",
            "Assistant IA",
            "Base documentaire",
            "Evaluation",
            "Architecture"
        ],
        key="navigation",
        label_visibility="collapsed"
    )

    st.divider()

    st.markdown("**CONFIGURATION RAG**")

    top_k = st.slider(
        "Nombre de passages (Top K)",
        min_value=1,
        max_value=5,
        value=3
    )

    st.write("**Retrieval :** Hybrid V2")
    st.write("**LLM :** GPT-OSS 120B")
    st.write("**Embeddings :** Multilingual E5 Small")
    st.write("**Index :** FAISS")

    st.divider()

    if st.button("Nouvelle conversation"):

        st.session_state.messages = []
        st.session_state.pending_question = None
        st.rerun()

    st.warning(
        "Prototype academique. "
        "Validation documentaire partielle."
    )

    st.caption("MaintenanceRAG AI | Version 2.0")


# ============================================================
# 7. PAGE : VUE GENERALE
# ============================================================

def show_dashboard():

    st.markdown("""
    <div class="hero">
        <div class="section-label">
            INTELLIGENCE ARTIFICIELLE INDUSTRIELLE
        </div>
        <div class="hero-title">
            Industrial <span class="accent">
            Intelligence</span>
        </div>
        <div class="hero-subtitle">
            Assistant documentaire intelligent
            pour les variateurs Schneider Electric ATV320.
        </div>
    </div>
    """, unsafe_allow_html=True)

    col1, col2, col3, col4 = st.columns(4)

    col1.metric(
        "Chunks indexes",
        len(chunks)
    )

    col2.metric(
        "Hit@3",
        format_percentage(
            get_retrieval_metric("Hit@3")
        )
    )

    col3.metric(
        "MRR@3",
        format_percentage(
            get_retrieval_metric("MRR@3")
        )
    )

    col4.metric(
        "Latence de recherche",
        format_latency(
            get_retrieval_metric("Latency_ms")
        )
    )

    st.caption(
        "Performances issues du benchmark preliminaire."
    )

    st.divider()

    left, right = st.columns([2, 1])

    with left:

        st.subheader("Assistant intelligent")

        st.write(
            "Interrogez les documents techniques "
            "pour identifier les causes probables, "
            "comparer les codes d'erreur et retrouver "
            "les informations du fabricant."
        )

        st.button(
            "Ouvrir l'assistant IA",
            on_click=navigate,
            args=("Assistant IA",)
        )

        st.subheader("Questions suggerees")

        questions = [
            "Quelle est la cause de l'erreur COF ?",
            "Quelle est la difference entre FCF1 et FCF2 ?",
            "Quelle est la cause de l'erreur HDF ?",
            "Comment effacer le code d'erreur FCF1 ?"
        ]

        for i, question in enumerate(questions):

            st.button(
                question,
                key=f"suggestion_{i}",
                on_click=ask_question,
                args=(question,)
            )

    with right:

        st.subheader("Systeme RAG")

        st.info("Hybrid Retrieval V2")

        st.write("**Fabricant :** Schneider Electric")
        st.write("**Equipement :** ATV320")

        st.write(
            "**Dimension vectorielle :**",
            metadata.get("dimension", "N/D")
        )

        st.write(
            "**Documents indexes :**",
            len({
                chunk["document_id"]
                for chunk in chunks
            })
        )

        st.warning(
            "Les resultats doivent etre verifies "
            "avant toute utilisation technique."
        )


# ============================================================
# 8. PAGE : ASSISTANT IA
# ============================================================

def show_assistant():

    st.title("Assistant IA")

    st.caption(
        "Diagnostic documentaire et assistance technique ATV320"
    )

    st.info(
        "Les reponses sont generees a partir "
        "du corpus documentaire disponible."
    )

    if not st.session_state.messages:

        st.markdown(
            "### Comment puis-je vous aider ?"
        )

        st.write(
            "Posez une question concernant "
            "les variateurs ATV320."
        )

    # Historique
    for message in st.session_state.messages:

        with st.chat_message(message["role"]):

            st.markdown(message["content"])

            if message.get("latency") is not None:

                st.caption(
                    f"Temps de reponse : "
                    f"{message['latency']:.2f} s"
                )

            if message.get("sources"):

                display_sources(
                    message["sources"]
                )

    # Question saisie
    typed_question = st.chat_input(
        "Posez votre question technique..."
    )

    # Question issue du dashboard
    pending = st.session_state.pending_question

    question = typed_question or pending

    if question:

        st.session_state.pending_question = None

        st.session_state.messages.append({
            "role": "user",
            "content": question
        })

        with st.chat_message("user"):

            st.markdown(question)

        with st.chat_message("assistant"):

            try:

                start = time.perf_counter()

                with st.spinner(
                    "Recherche et analyse documentaire..."
                ):

                    generate_answer = load_rag()

                    answer, sources = generate_answer(
                        question,
                        top_k=top_k
                    )

                latency = time.perf_counter() - start

                st.markdown(answer)

                st.caption(
                    f"Temps de reponse : {latency:.2f} s"
                )

                st.session_state.messages.append({
                    "role": "assistant",
                    "content": answer,
                    "sources": sources,
                    "latency": latency
                })

                display_sources(sources)

            except Exception as error:

                st.error(f"Erreur de traitement : {error}")
                st.exception(error)


# ============================================================
# 9. PAGE : BASE DOCUMENTAIRE
# ============================================================

def show_corpus():

    st.title("Base documentaire")

    st.caption(
        "Exploration du corpus et des passages indexes"
    )

    if not chunks:

        st.warning("Aucun chunk disponible.")

        return

    df = pd.DataFrame(chunks)

    documents = df["document_id"].nunique()

    pages = df[
        ["document_id", "pdf_page"]
    ].drop_duplicates().shape[0]

    approved = (
        df["indexing_decision"] == "manual_approved"
    ).sum()

    provisional = (
        df["indexing_decision"] == "provisional_candidate"
    ).sum()

    col1, col2, col3, col4 = st.columns(4)

    col1.metric("Documents indexes", documents)
    col2.metric("Pages indexees", pages)
    col3.metric("Chunks approuves", approved)
    col4.metric("Chunks provisoires", provisional)

    st.divider()

    st.subheader("Repartition des chunks")

    distribution = (
        df["indexing_decision"]
        .value_counts()
        .rename("Nombre de chunks")
    )

    st.bar_chart(distribution)

    st.subheader("Explorateur documentaire")

    selected_document = st.selectbox(
        "Document",
        ["Tous"] + sorted(
            df["document_id"].unique().tolist()
        )
    )

    selected_status = st.selectbox(
        "Statut de validation",
        ["Tous"] + sorted(
            df["indexing_decision"].unique().tolist()
        )
    )

    keyword = st.text_input(
        "Rechercher un code ou un mot-cle"
    )

    filtered = df.copy()

    if selected_document != "Tous":

        filtered = filtered[
            filtered["document_id"] == selected_document
        ]

    if selected_status != "Tous":

        filtered = filtered[
            filtered["indexing_decision"] == selected_status
        ]

    if keyword:

        filtered = filtered[
            filtered["text"].str.contains(
                keyword,
                case=False,
                regex=False,
                na=False
            )
        ]

    columns = [
        "chunk_id",
        "document_id",
        "reference",
        "pdf_page",
        "indexing_decision"
    ]

    st.dataframe(
        filtered[columns],
        use_container_width=True,
        hide_index=True
    )

    st.caption(
        f"{len(filtered)} passage(s) correspondant(s)"
    )

    if not filtered.empty:

        selected_chunk = st.selectbox(
            "Consulter un passage",
            filtered["chunk_id"].tolist()
        )

        row = filtered[
            filtered["chunk_id"] == selected_chunk
        ].iloc[0]

        st.text_area(
            "Contenu documentaire",
            value=row["text"],
            height=350,
            disabled=True
        )


# ============================================================
# 10. PAGE : EVALUATION
# ============================================================

def show_evaluation():

    st.title("AI Analytics")

    st.caption(
        "Evaluation scientifique de MaintenanceRAG AI"
    )

    st.warning(
        "Benchmark preliminaire de taille reduite. "
        "Les scores qualitatifs doivent etre "
        "confirmes par validation humaine."
    )

    tab1, tab2, tab3 = st.tabs([
        "Retrieval Evaluation",
        "Generation Evaluation",
        "Temps de reponse"
    ])

    with tab1:

        st.subheader(
            "Semantic Retrieval vs Hybrid Retrieval"
        )

        if not retrieval_summary.empty:

            table = retrieval_summary.copy()

            metrics = [
                "Hit@1",
                "Hit@3",
                "Precision@3",
                "Recall@3",
                "MRR@3"
            ]

            for metric in metrics:

                table[metric] = (
                    table[metric] * 100
                ).round(2)

            st.caption(
                "Scores en pourcentage, latence en ms."
            )

            st.dataframe(
                table,
                use_container_width=True,
                hide_index=True
            )

        figure = (
            FIGURES_DIR /
            "01_retrieval_comparison.png"
        )

        if figure.exists():

            st.image(
                str(figure),
                use_container_width=True
            )

        st.caption(
            "Evaluation realisee au niveau "
            "des pages documentaires."
        )

    with tab2:

        st.subheader(
            "Qualite des reponses generees"
        )

        if not generation_summary.empty:

            st.dataframe(
                generation_summary,
                use_container_width=True,
                hide_index=True
            )

        figure = (
            FIGURES_DIR /
            "02_generation_quality.png"
        )

        if figure.exists():

            st.image(
                str(figure),
                use_container_width=True
            )

        st.caption(
            "Notation qualitative preliminaire "
            "sur huit questions."
        )

    with tab3:

        st.subheader("Analyse de la latence")

        left, right = st.columns(2)

        with left:

            figure = (
                FIGURES_DIR /
                "03_retrieval_latency.png"
            )

            if figure.exists():

                st.image(
                    str(figure),
                    use_container_width=True
                )

        with right:

            figure = (
                FIGURES_DIR /
                "04_generation_latency.png"
            )

            if figure.exists():

                st.image(
                    str(figure),
                    use_container_width=True
                )

        if not generation_details.empty:

            successful = generation_details[
                generation_details["Execution_Status"]
                == "Success"
            ]

            if not successful.empty:

                latency = successful["Latency_ms"] / 1000

                col1, col2, col3 = st.columns(3)

                col1.metric(
                    "Temps moyen",
                    f"{latency.mean():.2f} s"
                )

                col2.metric(
                    "Temps minimal",
                    f"{latency.min():.2f} s"
                )

                col3.metric(
                    "Temps maximal",
                    f"{latency.max():.2f} s"
                )

    st.divider()

    st.subheader("Exporter les resultats")

    for filename in [
        "evaluation_summary.csv",
        "generation_summary.csv",
        "generation_scored.csv"
    ]:

        path = EVALUATION_DIR / filename

        if path.exists():

            st.download_button(
                label=f"Telecharger {filename}",
                data=path.read_bytes(),
                file_name=filename,
                mime="text/csv",
                key=f"download_{filename}"
            )


# ============================================================
# 11. PAGE : ARCHITECTURE
# ============================================================

def show_architecture():

    st.title("System Architecture")

    st.caption(
        "Architecture technique du systeme RAG"
    )

    st.subheader("Pipeline documentaire")

    st.graphviz_chart("""
    digraph RAG {

        graph [
            bgcolor="#0B1120",
            rankdir=TB
        ]

        node [
            shape=box,
            style="rounded,filled",
            fillcolor="#152136",
            color="#2DD4BF",
            fontcolor="#F8FAFC",
            fontname="Arial",
            margin=0.2
        ]

        edge [
            color="#2DD4BF"
        ]

        A [label="Documents PDF"]
        B [label="Extraction et preprocessing"]
        C [label="Validation documentaire"]
        D [label="Chunking"]
        E [label="Multilingual E5 Small"]
        F [label="Index vectoriel FAISS"]

        A -> B -> C -> D -> E -> F
    }
    """)

    st.subheader("Pipeline de question-reponse")

    st.graphviz_chart("""
    digraph Generation {

        graph [
            bgcolor="#0B1120",
            rankdir=TB
        ]

        node [
            shape=box,
            style="rounded,filled",
            fillcolor="#152136",
            color="#2DD4BF",
            fontcolor="#F8FAFC",
            fontname="Arial",
            margin=0.2
        ]

        edge [
            color="#2DD4BF"
        ]

        A [label="Question utilisateur"]
        B [label="Recherche semantique FAISS"]
        C [label="Recherche lexicale des codes"]
        D [label="Fusion hybride"]
        E [label="Top K passages"]
        F [label="Construction du contexte"]
        G [label="Groq - GPT OSS 120B"]
        H [label="Reponse et sources"]

        A -> B
        A -> C
        B -> D
        C -> D
        D -> E -> F -> G -> H
    }
    """)

    st.divider()

    st.subheader("Stack technologique")

    technologies = pd.DataFrame([
        ["Python", "Developpement du pipeline"],
        ["Streamlit", "Interface utilisateur"],
        ["Sentence Transformers", "Embeddings"],
        ["FAISS", "Recherche vectorielle"],
        ["Multilingual E5 Small", "Representation semantique"],
        ["Groq", "Inference du LLM"],
        ["GPT-OSS 120B", "Generation des reponses"],
        ["Pandas", "Analyse des resultats"],
        ["Matplotlib", "Visualisation scientifique"]
    ], columns=["Technologie", "Role"])

    st.dataframe(
        technologies,
        use_container_width=True,
        hide_index=True
    )

    st.subheader("Limites du systeme")

    st.markdown("""
    - Corpus documentaire de taille limitee.
    - Validation manuelle partielle des documents.
    - Benchmark preliminaire non independant.
    - Possibilite d'extrapolations du LLM.
    - Dependance a une API distante.
    - Historique affiche mais non transmis au LLM.
    - Absence de certification industrielle.
    """)

    st.warning(
        "MaintenanceRAG AI est un prototype academique. "
        "Il ne remplace pas le manuel officiel "
        "ni l'expertise d'un technicien qualifie."
    )


# ============================================================
# 12. NAVIGATION PRINCIPALE
# ============================================================

if page == "Vue generale":

    show_dashboard()

elif page == "Assistant IA":

    show_assistant()

elif page == "Base documentaire":

    show_corpus()

elif page == "Evaluation":

    show_evaluation()

elif page == "Architecture":

    show_architecture()


# ============================================================
# 13. PIED DE PAGE
# ============================================================

st.divider()

st.caption(
    "MaintenanceRAG AI | Version 2.0 | "
    "Projet Data Science & Intelligence Artificielle | "
    "Prototype academique"
)
