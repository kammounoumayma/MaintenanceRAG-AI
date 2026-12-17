import json
from pathlib import Path

import pandas as pd

# 1. Configuration des chemins

BASE_DIR = Path(__file__).resolve().parent.parent
PROCESSED_DIR = BASE_DIR / "data" / "processed"

INPUT_PATH = PROCESSED_DIR / "corpus_clean.json"

OUTPUT_PATH = (
    PROCESSED_DIR / "document_validation.csv"
)

# 2. Chargement du corpus

with open(INPUT_PATH, encoding="utf-8") as file:
    corpus = json.load(file)

print("Pages chargees :", len(corpus))

# 3. Preparation du rapport

records = []

for page in corpus:

    records.append({
        "page_id": page["page_id"],
        "document_id": page["document_id"],
        "word_count": len(page["text"].split()),
        "page_type": page["page_type"],
        "indexing_status": page["indexing_status"],
        "text_verified": "NOT_CHECKED",
        "technical_codes_verified": "NOT_CHECKED",
        "numeric_values_verified": "NOT_CHECKED",
        "tables_verified": "NOT_CHECKED",
        "safety_verified": "NOT_CHECKED",
        "validation_decision": page["indexing_status"],
        "validation_date": "",
        "comments": ""
    })

df = pd.DataFrame(records)

# 4. Exportation du rapport

if OUTPUT_PATH.exists():
    raise FileExistsError(
        "Le rapport existe deja. "
        "Ne pas ecraser les validations manuelles."
    )

df.to_csv(
    OUTPUT_PATH,
    index=False,
    encoding="utf-8-sig",
    sep=";"
)

# 5. Affichage des resultats

print("=" * 60)
print("MAINTENANCERAG AI - DOCUMENT VALIDATION")
print("=" * 60)

print("Pages enregistrees :", len(df))

print("\nStatuts de validation :")
print(df["validation_decision"].value_counts())

print("\nRapport genere :", OUTPUT_PATH.name)

print("=" * 60)
print("PREPARATION TERMINEE")
print("=" * 60)