
from pathlib import Path
import pymupdf

# Chemin racine du projet
BASE_DIR = Path(__file__).resolve().parent.parent

# Dossier des documents originaux
RAW_DIR = BASE_DIR / "data" / "raw"

# Recherche des fichiers PDF
pdf_files = sorted(RAW_DIR.glob("*.pdf"))

print("=" * 60)
print("MAINTENANCERAG AI - INSPECTION DOCUMENTAIRE")
print("=" * 60)

print(f"\nNombre de documents : {len(pdf_files)}")

total_pages = 0

for pdf_path in pdf_files:

    try:
        with pymupdf.open(pdf_path) as doc:

            page_count = len(doc)
            total_pages += page_count

            # Extraction du texte de la première page
            first_page_text = doc[0].get_text().strip()

            print("\n" + "-" * 60)
            print(f"Document : {pdf_path.name}")
            print(f"Nombre de pages : {page_count}")
            print(f"Taille : {pdf_path.stat().st_size / 1024**2:.2f} Mo")

            if first_page_text:
                print("Texte extractible : OUI")
            else:
                print("Texte extractible : NON")

            print("\nAperçu du texte :")
            print(first_page_text[:300])

    except Exception as error:
        print(f"Erreur : {pdf_path.name}")
        print(error)

print("\n" + "=" * 60)
print(f"Nombre total de pages : {total_pages}")
print("Inspection terminée.")
print("=" * 60)
