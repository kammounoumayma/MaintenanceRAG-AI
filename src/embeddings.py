import json
from pathlib import Path

import numpy as np
import faiss
from sentence_transformers import SentenceTransformer

# 1. Configuration
BASE_DIR = Path(__file__).resolve().parent.parent
PROCESSED_DIR = BASE_DIR / "data" / "processed"

CHUNKS_PATH = PROCESSED_DIR / "chunks.json"
MODEL_NAME = "intfloat/multilingual-e5-small"

# 2. Chargement des chunks
with open(CHUNKS_PATH, encoding="utf-8") as f:
    chunks = json.load(f)

print("Chunks charges :", len(chunks))

# 3. Chargement du modele
print("Chargement du modele...")

model = SentenceTransformer(MODEL_NAME)

print("Modele charge.")
print("Limite de tokens :", model.max_seq_length)

# 4. Preparation des textes
texts = ["passage: " + chunk["text"] for chunk in chunks]

# 5. Verification de la longueur
token_counts = [
    len(model.tokenizer.encode(text, truncation=False))
    for text in texts
]

print("Nombre maximal de tokens :", max(token_counts))

oversized = [
    chunks[i]["chunk_id"]
    for i, count in enumerate(token_counts)
    if count > model.max_seq_length
]

if oversized:
    print("Chunks trop longs :", oversized)
    raise ValueError("Redecoupage necessaire avant indexation")

# 6. Generation des embeddings
embeddings = model.encode(
    texts,
    batch_size=8,
    show_progress_bar=True,
    normalize_embeddings=True,
    convert_to_numpy=True
)

embeddings = embeddings.astype("float32")

# 7. Creation de l'index FAISS
dimension = embeddings.shape[1]

index = faiss.IndexFlatIP(dimension)
index.add(embeddings)

# 8. Sauvegarde
np.save(
    PROCESSED_DIR / "embeddings.npy",
    embeddings
)

faiss.write_index(
    index,
    str(PROCESSED_DIR / "faiss.index")
)

with open(
    PROCESSED_DIR / "index_metadata.json",
    "w",
    encoding="utf-8"
) as f:
    json.dump({
        "model_name": MODEL_NAME,
        "dimension": dimension,
        "normalized": True,
        "chunk_ids": [c["chunk_id"] for c in chunks]
    }, f, indent=2)

# 9. Rapport final
print("=" * 60)
print("MAINTENANCERAG AI - EMBEDDINGS REPORT")
print("=" * 60)

print("Chunks :", len(chunks))
print("Dimensions :", dimension)
print("Shape :", embeddings.shape)
print("Vecteurs indexes :", index.ntotal)

print("\nFichiers generes :")
print("embeddings.npy")
print("faiss.index")
print("index_metadata.json")

print("=" * 60)
print("EMBEDDINGS ET INDEXATION TERMINES")
print("=" * 60)