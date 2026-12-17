import json
from pathlib import Path
import pandas as pd
from transformers import AutoTokenizer

# 1. Configuration des chemins
BASE_DIR = Path(__file__).resolve().parent.parent
PROCESSED_DIR = BASE_DIR / "data" / "processed"

CORPUS_PATH = PROCESSED_DIR / "corpus_clean.json"
CANDIDATES_PATH = PROCESSED_DIR / "indexing_candidates.csv"
OUTPUT_PATH = PROCESSED_DIR / "chunks.json"

# 2. Parametres du chunking
CHUNK_SIZE = 450
OVERLAP = 75
MODEL_NAME = "intfloat/multilingual-e5-small"

tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

# 3. Chargement des donnees
with open(CORPUS_PATH, encoding="utf-8") as f:
    corpus = json.load(f)

df = pd.read_csv(CANDIDATES_PATH, sep=";")

assert df["page_id"].is_unique

# 4. Selection des pages candidates
candidates = df[
    df["indexing_decision"].isin([
        "manual_approved",
        "provisional_candidate"
    ])
]

decisions = dict(zip(
    candidates["page_id"],
    candidates["indexing_decision"]
))

# 5. Fonction de decoupage
def split_text(text, chunk_size=450, overlap=75):

    encoded = tokenizer(
        text,
        add_special_tokens=False,
        return_offsets_mapping=True,
        truncation=False,
        verbose=False
    )

    offsets = encoded["offset_mapping"]

    chunks = []
    start = 0

    while start < len(offsets):

        end = min(start + chunk_size, len(offsets))

        char_start = offsets[start][0]
        char_end = offsets[end - 1][1]

        chunk = text[char_start:char_end].strip()

        if chunk:
            chunks.append(chunk)

        if end == len(offsets):
            break

        start = end - overlap

    return chunks


# 6. Generation des chunks
all_chunks = []

for page in corpus:

    page_id = page["page_id"]

    if page_id not in decisions:
        continue

    text_chunks = split_text(
        page["text"],
        CHUNK_SIZE,
        OVERLAP
    )

    for i, text in enumerate(text_chunks, start=1):

        chunk = {
            **page,
            "chunk_id": f"{page_id}_C{i:03d}",
            "chunk_index": i,
            "text": text,
            "word_count": len(text.split()),
            "indexing_decision": decisions[page_id]
        }

        all_chunks.append(chunk)

# 7. Sauvegarde des chunks
with open(OUTPUT_PATH, "w", encoding="utf-8") as f:
    json.dump(
        all_chunks,
        f,
        ensure_ascii=False,
        indent=2
    )

# 8. Rapport statistique
chunks_df = pd.DataFrame(all_chunks)

print("=" * 60)
print("MAINTENANCERAG AI - CHUNKING REPORT")
print("=" * 60)

print("Pages candidates :", len(candidates))
print("Pages traitees :", chunks_df["page_id"].nunique())
print("Chunks generes :", len(all_chunks))
print("Taille cible maximale :", CHUNK_SIZE, "tokens")
print("Overlap :", OVERLAP, "tokens")

print("\nStatistiques des chunks :")
print(chunks_df["word_count"].describe())

print("\nChunks par statut :")
print(chunks_df["indexing_decision"].value_counts())

print("\nFichier genere :", OUTPUT_PATH.name)
print("=" * 60)
print("CHUNKING TERMINE")
print("=" * 60)