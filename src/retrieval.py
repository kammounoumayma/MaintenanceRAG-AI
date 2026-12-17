import json
import re
from pathlib import Path

import faiss
from sentence_transformers import SentenceTransformer


# 1. Configuration
BASE_DIR = Path(__file__).resolve().parent.parent
PROCESSED_DIR = BASE_DIR / "data" / "processed"


# 2. Chargement des chunks
with open(
    PROCESSED_DIR / "chunks.json",
    encoding="utf-8"
) as f:
    chunks = json.load(f)


# 3. Chargement des metadonnees
with open(
    PROCESSED_DIR / "index_metadata.json",
    encoding="utf-8"
) as f:
    metadata = json.load(f)


# 4. Chargement de FAISS
index = faiss.read_index(
    str(PROCESSED_DIR / "faiss.index")
)

assert index.ntotal == len(chunks)

assert metadata["chunk_ids"] == [
    c["chunk_id"] for c in chunks
]

assert index.d == metadata["dimension"]


# 5. Chargement du modele
model = SentenceTransformer(
    metadata["model_name"]
)


# 6. Extraction des codes techniques
CODE_PATTERN = re.compile(
    r"\[[^\]\n]+\]\s*([A-Za-z][A-Za-z0-9]{2,7})(?![\w-])"
)

def extract_document_codes(text):

    excluded_words = {
        "ERREUR",
        "ERREURS",
        "CAUSE",
        "SOLUTION",
        "DEFAUT",
        "DETECTE",
        "CONTROLE",
        "CONFIG",
        "REGLAGE",
        "MOTEUR",
        "CODE",
        "PAGE"
    }

    return {
        code.upper()
        for code in CODE_PATTERN.findall(text)
        if code.upper() not in excluded_words
    }

# Codes connus dans le corpus
known_codes = set()

for chunk in chunks:

    known_codes.update(
        extract_document_codes(chunk["text"])
    )


def extract_query_codes(query):

    words = re.findall(
        r"\b[A-Za-z][A-Za-z0-9]{2,7}\b",
        query
    )

    return {
        word.upper()
        for word in words
        if word.upper() in known_codes
    }


# 7. Recherche hybride
def retrieve(query, top_k=3):

    if not query.strip() or top_k <= 0:
        return []

    # Extraction des codes demandes
    query_codes = extract_query_codes(query)

    # Embedding de la question
    query_vector = model.encode(
        ["query: " + query],
        normalize_embeddings=True,
        convert_to_numpy=True
    ).astype("float32")

    # Recherche sur tous les chunks
    scores, indices = index.search(
        query_vector,
        index.ntotal
    )

    results = []

    for score, idx in zip(scores[0], indices[0]):

        if idx < 0:
            continue

        chunk = chunks[int(idx)]

        text = chunk["text"].upper()

        document_codes = extract_document_codes(
            chunk["text"]
        )

        # Correspondances dans les titres
        title_matches = query_codes & document_codes

        # Correspondances exactes dans le texte
        text_matches = {
            code
            for code in query_codes
            if re.search(
                rf"\b{re.escape(code)}\b",
                text
            )
        }

        # Calcul du score lexical
        if query_codes:

            lexical_score = (
                0.8 * len(title_matches)
                + 0.2 * len(text_matches)
            ) / len(query_codes)

        else:

            lexical_score = 0.0

        semantic_score = float(score)

        # Fusion des scores
        if query_codes:

            hybrid_score = (
                0.4 * semantic_score
                + 0.6 * lexical_score
            )

        else:

            hybrid_score = semantic_score

        results.append({
            **chunk,
            "score": semantic_score,
            "lexical_score": lexical_score,
            "hybrid_score": hybrid_score,
            "matched_codes": sorted(text_matches),
            "title_matches": sorted(title_matches)
        })

    # Classement hybride
    results.sort(
        key=lambda x: x["hybrid_score"],
        reverse=True
    )

    # Priorite a la couverture des codes demandes
    selected = []
    covered_codes = set()

    while query_codes - covered_codes:

        remaining_codes = query_codes - covered_codes

        candidates = [
            result for result in results
            if result not in selected
            and remaining_codes.intersection(
                result["title_matches"]
            )
        ]

        if not candidates or len(selected) >= top_k:
            break

        best = max(
            candidates,
            key=lambda result: (
                len(
                    remaining_codes.intersection(
                        result["title_matches"]
                    )
                ),
                result["hybrid_score"]
            )
        )

        selected.append(best)

        covered_codes.update(
            best["title_matches"]
        )

    # Completer les resultats
    for result in results:

        if len(selected) >= top_k:
            break

        if result not in selected:
            selected.append(result)

    return selected


# 8. Test interactif
if __name__ == "__main__":

    print("=" * 60)
    print("MAINTENANCERAG AI - HYBRID RETRIEVAL")
    print("=" * 60)

    print("Chunks disponibles :", len(chunks))
    print("Dimensions :", index.d)
    print("Codes detectes :", len(known_codes))

    while True:

        query = input("\nVotre question : ").strip()

        if query.lower() == "exit":
            break

        if not query:
            continue

        print(
            "Codes recherches :",
            sorted(extract_query_codes(query))
        )

        results = retrieve(query, top_k=3)

        for rank, result in enumerate(results, 1):

            print("\n" + "=" * 60)
            print("RESULTAT", rank)
            print("=" * 60)

            print("Chunk :", result["chunk_id"])
            print("Page :", result["pdf_page"])
            print("Reference :", result["reference"])
            print("Statut :", result["indexing_decision"])

            print(
                "Score semantique :",
                round(result["score"], 4)
            )

            print(
                "Score lexical :",
                round(result["lexical_score"], 4)
            )

            print(
                "Score hybride :",
                round(result["hybrid_score"], 4)
            )

            print(
                "Codes correspondants :",
                result["matched_codes"]
            )

            print("\nContenu :")
            print(result["text"])

        print("\nTapez exit pour quitter.")