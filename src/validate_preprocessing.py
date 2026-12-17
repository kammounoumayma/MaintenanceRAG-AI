import json
import unicodedata
from pathlib import Path
from collections import Counter

# 1. Configuration des chemins

BASE_DIR = Path(__file__).resolve().parent.parent
PROCESSED_DIR = BASE_DIR / "data" / "processed"

RAW_PATH = PROCESSED_DIR / "corpus_raw.json"
CLEAN_PATH = PROCESSED_DIR / "corpus_clean.json"

# 2. Chargement des corpus

with open(RAW_PATH, encoding="utf-8") as file:
    raw_corpus = json.load(file)

with open(CLEAN_PATH, encoding="utf-8") as file:
    clean_corpus = json.load(file)

# 3. Verification des identifiants

raw_ids = [page["page_id"] for page in raw_corpus]
clean_ids = [page["page_id"] for page in clean_corpus]

missing_ids = set(raw_ids) - set(clean_ids)
unexpected_ids = set(clean_ids) - set(raw_ids)

duplicates = len(clean_ids) - len(set(clean_ids))

# 4. Verification du contenu textuel

empty_pages = [
    page["page_id"]
    for page in clean_corpus
    if not page["text"].strip()
]

# 5. Comparaison des statistiques

raw_chars = sum(len(p["text"]) for p in raw_corpus)
clean_chars = sum(len(p["text"]) for p in clean_corpus)

raw_words = sum(len(p["text"].split()) for p in raw_corpus)
clean_words = sum(len(p["text"].split()) for p in clean_corpus)

# 6. Verification de la fidelite du contenu

raw_by_id = {p["page_id"]: p for p in raw_corpus}

modified_content = []
modified_metadata = []

for page in clean_corpus:

    original = raw_by_id.get(page["page_id"])

    if original is None:
        continue

    original_words = unicodedata.normalize(
        "NFC", original["text"]
    ).split()

    cleaned_words = page["text"].split()

    if original_words != cleaned_words:
        modified_content.append(page["page_id"])

    if any(
        page.get(key) != value
        for key, value in original.items()
        if key != "text"
    ):
        modified_metadata.append(page["page_id"])

# 7. Statuts d'indexation

statuses = Counter(
    p["indexing_status"] for p in clean_corpus
)

# 8. Rapport de validation

print("=" * 60)
print("MAINTENANCERAG AI - PREPROCESSING VALIDATION")
print("=" * 60)

print("\n1. COMPLETUDE ET UNICITE")
print("Pages originales :", len(raw_corpus))
print("Pages nettoyees :", len(clean_corpus))
print("Pages manquantes :", len(missing_ids))
print("Pages inattendues :", len(unexpected_ids))
print("Identifiants dupliques :", duplicates)
print("Pages vides :", len(empty_pages))

print("\n2. STATISTIQUES TEXTUELLES")
print("Caracteres avant :", raw_chars)
print("Caracteres apres :", clean_chars)
print("Caracteres supprimes :", raw_chars - clean_chars)
print("Mots avant :", raw_words)
print("Mots apres :", clean_words)

print("\n3. INTEGRITE DES DONNEES")
print("Pages avec contenu modifie :", len(modified_content))
print("Metadonnees modifiees :", len(modified_metadata))

print("\n4. STATUTS D'INDEXATION")

for status, count in statuses.items():
    print(status, ":", count)

# 9. Decision finale

valid = (
    len(raw_corpus) == len(clean_corpus) == 34
    and not missing_ids
    and not unexpected_ids
    and duplicates == 0
    and not empty_pages
    and not modified_content
    and not modified_metadata
)

print("\n" + "=" * 60)

if valid:
    print("STATUT : CONTROLES AUTOMATIQUES VALIDES")
else:
    print("STATUT : CORRECTIONS NECESSAIRES")

print("Pages en attente de verification :",
      statuses.get("pending_review", 0))

print("=" * 60)