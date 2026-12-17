
import json
import re
from pathlib import Path

import pandas as pd


# 1. Configuration des chemins

BASE_DIR = Path(__file__).resolve().parent.parent

PROCESSED_DIR = BASE_DIR / "data" / "processed"
CORPUS_PATH = PROCESSED_DIR / "corpus_raw.json"
REPORT_PATH = PROCESSED_DIR / "quality_report.csv"

MANIFEST_PATH = BASE_DIR / "data" / "document_manifest.json"


# 2. Chargement des donnees

with open(CORPUS_PATH, "r", encoding="utf-8") as file:
    corpus = json.load(file)

with open(MANIFEST_PATH, "r", encoding="utf-8-sig") as file:
    manifest = json.load(file)

df = pd.DataFrame(corpus)

print("=" * 65)
print("MAINTENANCERAG AI - DATA QUALITY ASSESSMENT")
print("=" * 65)


# 3. Verification de la completude

expected_ids = {
    f"{doc['document_id']}_P{page:03d}"
    for doc in manifest["documents"]
    for page in range(
        doc["selected_pages"]["start"],
        doc["selected_pages"]["end"] + 1
    )
}

actual_ids = set(df["page_id"])

missing_pages = expected_ids - actual_ids
unexpected_pages = actual_ids - expected_ids

empty_pages = df["text"].fillna("").str.strip().eq("").sum()

print("\n1. COMPLETUDE")
print(f"Pages attendues : {len(expected_ids)}")
print(f"Pages disponibles : {len(df)}")
print(f"Pages manquantes : {len(missing_pages)}")
print(f"Pages inattendues : {len(unexpected_pages)}")
print(f"Pages vides : {empty_pages}")


# 4. Verification des doublons

duplicate_ids = df["page_id"].duplicated().sum()
duplicate_texts = df["text"].duplicated().sum()

print("\n2. UNICITE")
print(f"Identifiants dupliques : {duplicate_ids}")
print(f"Textes dupliques : {duplicate_texts}")


# 5. Verification des metadonnees

required_fields = [
    "page_id",
    "document_id",
    "filename",
    "title",
    "reference",
    "manufacturer",
    "equipment",
    "category",
    "language",
    "pdf_page",
    "text"
]

missing_metadata = 0

for field in required_fields:

    if field not in df.columns:
        missing_metadata += len(df)
        print(f"Champ absent : {field}")

    else:
        missing_metadata += (
            df[field].isna()
            | df[field].astype(str).str.strip().eq("")
        ).sum()

print("\n3. METADONNEES")
print(f"Valeurs obligatoires manquantes : {missing_metadata}")


# 6. Analyse statistique du texte

df["characters"] = df["text"].fillna("").str.len()

df["words"] = df["text"].fillna("").apply(
    lambda text: len(text.split())
)

print("\n4. STATISTIQUES TEXTUELLES")

print(f"Total caracteres : {df['characters'].sum()}")
print(f"Total mots : {df['words'].sum()}")

print(f"Moyenne mots/page : {df['words'].mean():.2f}")
print(f"Minimum mots/page : {df['words'].min()}")
print(f"Maximum mots/page : {df['words'].max()}")


# 7. Detection des caracteres suspects

def count_suspicious_characters(text):

    pattern = (
        r"[\uFFFD"
        r"\uE000-\uF8FF"
        r"\x00-\x08"
        r"\x0B\x0C"
        r"\x0E-\x1F]"
    )

    return len(re.findall(pattern, text))


df["suspicious_characters"] = (
    df["text"]
    .fillna("")
    .apply(count_suspicious_characters)
)

df["short_page"] = df["words"] < 30

print("\n5. QUALITE TEXTUELLE")

print(
    "Caracteres suspects :",
    df["suspicious_characters"].sum()
)

print(
    "Pages avec caracteres suspects :",
    (df["suspicious_characters"] > 0).sum()
)

print(
    "Pages courtes (moins de 30 mots) :",
    df["short_page"].sum()
)


# 8. Statistiques par document

summary = df.groupby("document_id").agg(
    pages=("page_id", "count"),
    characters=("characters", "sum"),
    words=("words", "sum"),
    suspicious_characters=("suspicious_characters", "sum")
)

print("\n6. STATISTIQUES PAR DOCUMENT")
print(summary.to_string())


# 9. Identification des pages a verifier

df["quality_status"] = "OK"

review_mask = (
    (df["suspicious_characters"] > 0)
    | df["short_page"]
    | df["text"].duplicated(keep=False)
)

df.loc[review_mask, "quality_status"] = "REVIEW"

df.loc[
    df["text"].fillna("").str.strip().eq(""),
    "quality_status"
] = "ERROR"

print("\n7. PAGES A VERIFIER")

review_pages = df[df["quality_status"] != "OK"]

if review_pages.empty:
    print("Aucune anomalie textuelle detectee.")

else:
    print(
        review_pages[
            [
                "page_id",
                "words",
                "suspicious_characters",
                "quality_status"
            ]
        ].to_string(index=False)
    )


# 10. Export du rapport

report_columns = [
    "page_id",
    "document_id",
    "pdf_page",
    "characters",
    "words",
    "suspicious_characters",
    "short_page",
    "quality_status"
]

df[report_columns].to_csv(
    REPORT_PATH,
    index=False,
    encoding="utf-8-sig"
)


# 11. Rapport final

print("\n" + "=" * 65)
print("RAPPORT FINAL DE QUALITE")
print("=" * 65)

print(f"Pages analysees : {len(df)}")

print(
    "Pages sans anomalie detectee :",
    (df["quality_status"] == "OK").sum()
)

print(
    "Pages a verifier :",
    (df["quality_status"] == "REVIEW").sum()
)

print(
    "Pages en erreur :",
    (df["quality_status"] == "ERROR").sum()
)

critical_errors = (
    len(missing_pages)
    + len(unexpected_pages)
    + empty_pages
    + duplicate_ids
    + missing_metadata
)

if critical_errors > 0:
    print("STATUT : ANOMALIES STRUCTURELLES")

elif not review_pages.empty:
    print("STATUT : VERIFICATION MANUELLE NECESSAIRE")

else:
    print("STATUT : CONTROLES AUTOMATIQUES VALIDES")

print(f"\nRapport genere : {REPORT_PATH.name}")
print("=" * 65)
