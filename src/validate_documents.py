import json
from pathlib import Path
from datetime import date

import pandas as pd
import pymupdf

# 1. Configuration des chemins

BASE_DIR = Path(__file__).resolve().parent.parent

RAW_DIR = BASE_DIR / "data" / "raw"
PROCESSED_DIR = BASE_DIR / "data" / "processed"

CORPUS_PATH = PROCESSED_DIR / "corpus_clean.json"

VALIDATION_PATH = (
    PROCESSED_DIR / "document_validation.csv"
)

MANIFEST_PATH = (
    BASE_DIR / "data" / "document_manifest.json"
)
# 2. Chargement du corpus

with open(CORPUS_PATH, encoding="utf-8") as file:
    corpus = json.load(file)

# 3. Chargement du manifeste

with open(MANIFEST_PATH, encoding="utf-8") as file:
    manifest = json.load(file)

# 4. Chargement du rapport de validation

df = pd.read_csv(
    VALIDATION_PATH,
    sep=";",
    encoding="utf-8-sig",
    dtype=str,
    keep_default_na=False
)

# 5. Selection des pages a verifier

pending_pages = df[
    df["validation_decision"].isin([
        "pending_validation",
        "pending_review"
    ])
]

# 6. Affichage des resultats

print("=" * 60)
print("MAINTENANCERAG AI - DOCUMENT VALIDATION")
print("=" * 60)

print("Pages du corpus :", len(corpus))
print("Pages du rapport :", len(df))
print("Pages a verifier :", len(pending_pages))

print("\nStatuts actuels :")
print(df["validation_decision"].value_counts())

print("\nChargement termine.")# 7. Creation des index de recherche

corpus_index = {
    page["page_id"]: page
    for page in corpus
}

documents = (
    manifest["documents"]
    if isinstance(manifest, dict)
    else manifest
)

document_index = {
    doc["document_id"]: doc
    for doc in documents
}

print("\nIndex du corpus :", len(corpus_index))
print("Index des documents :", len(document_index))

# 8. Affichage de la page originale

def display_original_page(page_id):

    page = corpus_index[page_id]

    document_id = page["document_id"]

    document = document_index[document_id]

    pdf_path = RAW_DIR / document["filename"]

    page_number = int(page_id.split("_P")[-1])

    with pymupdf.open(pdf_path) as pdf:

        pdf_page = pdf[page_number - 1]

        pixmap = pdf_page.get_pixmap(
            matrix=pymupdf.Matrix(2, 2)
        )

        output_dir = BASE_DIR / "screenshots"
        output_dir.mkdir(exist_ok=True)

        image_path = output_dir / f"{page_id}.png"

        pixmap.save(str(image_path))

    print("\nImage generee :", image_path)

    import os

    os.startfile(str(image_path))

    # 9. Test de l'affichage

display_original_page("DOC01_P401")# 9. Comparaison documentaire

def compare_page(page_id):

    page = corpus_index[page_id]

    print("\n" + "=" * 60)
    print("COMPARAISON DOCUMENTAIRE")
    print("=" * 60)

    print("Page :", page_id)
    print("Document :", page["document_id"])
    print("Statut :", page["indexing_status"])
    print("Nombre de mots :", len(page["text"].split()))

    # Affichage du PDF original
    display_original_page(page_id)

    # Affichage du texte nettoye
    print("\nTEXTE EXTRAIT :\n")
    print(page["text"])

    print("=" * 60)
   # 10. Saisie de la decision

def get_validation_decision():

    while True:

        print("\nDECISION DE VALIDATION")
        print("1 - Approuver")
        print("2 - A revoir")
        print("3 - Rejeter")
        print("4 - Ignorer")
        print("0 - Quitter")

        choice = input("\nVotre choix : ").strip()

        decisions = {
            "1": "approved",
            "2": "pending_review",
            "3": "rejected",
            "4": "skip",
            "0": "exit"
        }

        if choice in decisions:
            return decisions[choice]

        print("Choix invalide. Reessayez.")
      # 11. Enregistrement de la validation

def save_validation(page_id, decision):

    if decision not in [
        "approved",
        "pending_review",
        "rejected"
    ]:
        return

    mask = df["page_id"] == page_id

    if mask.sum() != 1:
        raise ValueError("Identifiant de page invalide.")

    checks = [
        "text_verified",
        "technical_codes_verified",
        "numeric_values_verified",
        "tables_verified",
        "safety_verified"
    ]

    if decision == "approved":

        confirmation = input(
            "Tous les controles applicables sont conformes ? (o/n) : "
        ).strip().lower()

        if confirmation != "o":
            print("Validation non enregistree.")
            return

        for column in checks:

            while True:
                result = input(
                    f"{column} (PASS/NA) : "
                ).strip().upper()

                if result in ["PASS", "NA"]:
                    df.loc[mask, column] = (
                        "NOT_APPLICABLE"
                        if result == "NA"
                        else "PASS"
                    )
                    break

    else:
        df.loc[mask, checks] = "NOT_CHECKED"

    comments = input("Commentaire : ").strip()

    df.loc[mask, "validation_decision"] = decision

    df.loc[mask, "validation_date"] = (
        date.today().isoformat()
    )

    df.loc[mask, "comments"] = comments

    df.to_csv(
        VALIDATION_PATH,
        sep=";",
        index=False,
        encoding="utf-8-sig"
    )

    print("\nValidation enregistree.")
    print("Page :", page_id)
    print("Decision :", decision)
   # 12. Session de validation documentaire

def validation_session():

    pending_pages = df[
        df["validation_decision"].isin([
            "pending_validation",
            "pending_review"
        ])
    ]["page_id"].tolist()

    total = len(pending_pages)

    print("\nSESSION DE VALIDATION")
    print("Pages restantes :", total)

    for i, page_id in enumerate(pending_pages, start=1):

        print("\n" + "=" * 60)
        print(f"Page {i}/{total} : {page_id}")
        print("=" * 60)

        compare_page(page_id)

        decision = get_validation_decision()

        if decision == "exit":
            print("Session interrompue.")
            break

        if decision == "skip":
            continue

        save_validation(page_id, decision)

    print("\nSESSION TERMINEE")

    print(df["validation_decision"].value_counts())


validation_session()