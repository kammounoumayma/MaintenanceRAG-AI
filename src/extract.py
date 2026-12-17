
import json
from pathlib import Path

import pymupdf
import pandas as pd
from tqdm import tqdm


# 1. Configuration des chemins

BASE_DIR = Path(__file__).resolve().parent.parent

RAW_DIR = BASE_DIR / "data" / "raw"
PROCESSED_DIR = BASE_DIR / "data" / "processed"

MANIFEST_PATH = BASE_DIR / "data" / "document_manifest.json"

PROCESSED_DIR.mkdir(parents=True, exist_ok=True)


# 2. Chargement du registre documentaire

with open(MANIFEST_PATH, "r", encoding="utf-8-sig") as file:
    manifest = json.load(file)


# 3. Initialisation des donnees

corpus = []
extraction_report = []

print("=" * 65)
print("MAINTENANCERAG AI - EXTRACTION DOCUMENTAIRE")
print("=" * 65)


# 4. Parcours des documents

for document in manifest["documents"]:

    document_id = document["document_id"]
    pdf_path = RAW_DIR / document["filename"]

    start = document["selected_pages"]["start"]
    end = document["selected_pages"]["end"]

    print(f"\nExtraction : {document_id}")
    print(f"Document : {document['title']}")

    with pymupdf.open(pdf_path) as pdf:

        if not (1 <= start <= end <= len(pdf)):
            raise ValueError(
                f"Plage invalide pour {document_id}"
            )

        for page_number in tqdm(
            range(start, end + 1),
            desc=document_id,
            unit="page"
        ):

            page = pdf[page_number - 1]

            # Extraction du texte brut
            text = page.get_text(sort=True).strip()

            # Creation des metadonnees
            record = {
                "page_id": f"{document_id}_P{page_number:03d}",
                "document_id": document_id,
                "filename": document["filename"],
                "title": document["title"],
                "reference": document["reference"],
                "publication_date": document["publication_date"],
                "manufacturer": manifest["manufacturer"],
                "equipment": manifest["equipment"],
                "category": document["category"],
                "language": manifest["language"],
                "pdf_page": page_number,
                "text": text
            }

            corpus.append(record)

            # Informations de controle
            extraction_report.append({
                "page_id": record["page_id"],
                "document_id": document_id,
                "pdf_page": page_number,
                "characters": len(text),
                "words": len(text.split()),
                "status": "OK" if text else "EMPTY"
            })


# 5. Enregistrement du corpus JSON

corpus_path = PROCESSED_DIR / "corpus_raw.json"

with open(corpus_path, "w", encoding="utf-8") as file:
    json.dump(
        corpus,
        file,
        ensure_ascii=False,
        indent=4
    )


# 6. Creation du rapport CSV

report_df = pd.DataFrame(extraction_report)

report_path = PROCESSED_DIR / "extraction_report.csv"

report_df.to_csv(
    report_path,
    index=False,
    encoding="utf-8-sig"
)


# 7. Rapport final

empty_pages = (report_df["status"] == "EMPTY").sum()

print("\n" + "=" * 65)
print("RAPPORT D'EXTRACTION")
print("=" * 65)

print(f"Documents traites : {len(manifest['documents'])}")
print(f"Pages extraites : {len(corpus)}")
print(f"Pages vides : {empty_pages}")
print(f"Nombre de caracteres : {report_df['characters'].sum()}")
print(f"Nombre de mots : {report_df['words'].sum()}")

print(f"\nCorpus JSON : {corpus_path.name}")
print(f"Rapport CSV : {report_path.name}")

print("\nExtraction terminee.")
print("=" * 65)
