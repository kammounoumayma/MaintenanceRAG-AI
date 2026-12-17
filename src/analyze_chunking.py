import json
from pathlib import Path

import pandas as pd

# 1. Configuration des chemins

BASE_DIR = Path(__file__).resolve().parent.parent

INPUT_PATH = (
    BASE_DIR / "data" / "processed" / "corpus_clean.json"
)

# 2. Chargement du corpus

with open(INPUT_PATH, encoding="utf-8") as file:
    corpus = json.load(file)

# 3. Selection des pages candidates

candidate_pages = [
    page for page in corpus
    if page["indexing_status"] == "pending_validation"
]

print("Pages totales :", len(corpus))
print("Pages candidates :", len(candidate_pages))

# 4. Analyse statistique des pages

records = []

for page in candidate_pages:

    text = page["text"]

    records.append({
        "page_id": page["page_id"],
        "document_id": page["document_id"],
        "characters": len(text),
        "words": len(text.split())
    })

df = pd.DataFrame(records)

print("\n" + "=" * 60)
print("MAINTENANCERAG AI - CHUNKING ANALYSIS")
print("=" * 60)

print("\nStatistiques du nombre de mots :")
print(df["words"].describe().round(2))

print("\nLes 5 pages les plus longues :")
print(df.nlargest(5, "words"))

print("\nLes 5 pages les plus courtes :")
print(df.nsmallest(5, "words"))