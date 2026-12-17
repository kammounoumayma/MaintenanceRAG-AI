
import json
from pathlib import Path
import pymupdf

# Configuration des chemins
BASE_DIR = Path(__file__).resolve().parent.parent
RAW_DIR = BASE_DIR / "data" / "raw"
MANIFEST_PATH = BASE_DIR / "data" / "document_manifest.json"

# Chargement du registre documentaire
with open(MANIFEST_PATH, "r", encoding="utf-8-sig") as file:
    manifest = json.load(file)

total_selected_pages = 0
total_original_pages = 0
errors = []
warnings = []

print("=" * 65)
print("MAINTENANCERAG AI - VALIDATION DU CORPUS")
print("=" * 65)

for document in manifest["documents"]:

    document_id = document["document_id"]
    filename = document["filename"]
    pdf_path = RAW_DIR / filename

    print(f"\n[{document_id}] {document['title']}")
    print("-" * 65)

    # 1. Verification de l'existence du fichier
    if not pdf_path.is_file():
        errors.append(f"{document_id} : fichier introuvable")
        print(f"[ERREUR] Fichier introuvable : {filename}")
        continue

    print("[OK] Fichier trouve")

    try:
        with pymupdf.open(pdf_path) as pdf:

            actual_pages = len(pdf)
            expected_pages = document["total_pages"]

            total_original_pages += actual_pages

            # 2. Verification du nombre de pages
            if actual_pages == expected_pages:
                print(f"[OK] Nombre de pages : {actual_pages}")
            else:
                errors.append(
                    f"{document_id} : nombre de pages incorrect"
                )
                print(
                    f"[ERREUR] Attendu : {expected_pages}, "
                    f"Reel : {actual_pages}"
                )

            # 3. Verification de la plage selectionnee
            start = document["selected_pages"]["start"]
            end = document["selected_pages"]["end"]

            if not (1 <= start <= end <= actual_pages):
                errors.append(
                    f"{document_id} : plage de pages invalide"
                )
                print("[ERREUR] Plage de pages invalide")
                continue

            selected_count = end - start + 1
            total_selected_pages += selected_count

            print(f"[OK] Pages selectionnees : {start}-{end}")
            print(f"[OK] Nombre de pages retenues : {selected_count}")

            # 4. Verification du texte extractible
            empty_pages = []

            for page_number in range(start, end + 1):

                page = pdf[page_number - 1]
                text = page.get_text().strip()

                if not text:
                    empty_pages.append(page_number)

            if empty_pages:
                warnings.append(
                    f"{document_id} : pages sans texte {empty_pages}"
                )
                print(f"[ATTENTION] Pages sans texte : {empty_pages}")
            else:
                print("[OK] Toutes les pages contiennent du texte")

    except Exception as error:
        errors.append(f"{document_id} : {error}")
        print(f"[ERREUR] {error}")

# 5. Verification de la taille du corpus
if not 15 <= total_selected_pages <= 40:
    errors.append("Le corpus doit contenir entre 15 et 40 pages")

# Rapport final
print("\n" + "=" * 65)
print("RAPPORT DE VALIDATION")
print("=" * 65)

print(f"Documents declares : {len(manifest['documents'])}")
print(f"Pages originales : {total_original_pages}")
print(f"Pages selectionnees : {total_selected_pages}")
print(f"Nombre d'erreurs : {len(errors)}")
print(f"Nombre d'avertissements : {len(warnings)}")

for error in errors:
    print(f"[ERREUR] {error}")

for warning in warnings:
    print(f"[ATTENTION] {warning}")

if errors:
    print("\nSTATUT : CORPUS NON VALIDE")
elif warnings:
    print("\nSTATUT : VALIDATION AVEC AVERTISSEMENTS")
else:
    print("\nSTATUT : CONTROLES AUTOMATIQUES VALIDES")

print("=" * 65)
