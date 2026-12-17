import json
from pathlib import Path

# 1. Configuration

BASE_DIR = Path(__file__).resolve().parent.parent

INPUT_PATH = (
    BASE_DIR / "data" / "processed" / "corpus_clean.json"
)

# 2. Chargement du corpus

with open(INPUT_PATH, encoding="utf-8") as file:
    corpus = json.load(file)

# 3. Selection de la page

page_id = input("Identifiant de la page : ").strip()

page = next(
    (p for p in corpus if p["page_id"] == page_id),
    None
)

# 4. Affichage du contenu

if page is None:
    print("Page introuvable.")

else:
    print("=" * 60)
    print("MAINTENANCERAG AI - PAGE INSPECTION")
    print("=" * 60)

    print("Page :", page["page_id"])
    print("Document :", page["document_id"])
    print("Statut :", page["indexing_status"])
    print("Nombre de mots :", len(page["text"].split()))

    print("\nCONTENU TEXTUEL :\n")
    print(page["text"])

    print("=" * 60)