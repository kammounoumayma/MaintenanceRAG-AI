import json
import re
import unicodedata
from pathlib import Path

import pandas as pd
from tqdm import tqdm

# A.2. Configuration des chemins

BASE_DIR = Path(__file__).resolve().parent.parent

PROCESSED_DIR = BASE_DIR / "data" / "processed"

INPUT_PATH = PROCESSED_DIR / "corpus_raw.json"

OUTPUT_PATH = PROCESSED_DIR / "corpus_clean.json"

REPORT_PATH = PROCESSED_DIR / "preprocessing_report.csv"

# A.3. Chargement du corpus brut

with open(INPUT_PATH, "r", encoding="utf-8") as file:
    corpus = json.load(file)

print("=" * 60)
print("MAINTENANCERAG AI - DATA PREPROCESSING")
print("=" * 60)

print(f"Nombre de pages chargees : {len(corpus)}")
print("Chargement du corpus reussi.")

# B. Identification des pages d'introduction

INTRODUCTION_PAGES = {
    "DOC01_P400",
    "DOC02_P189"
}

# C.1. Fonction de nettoyage du texte

def clean_text(text):

    # 1. Normalisation Unicode
    text = unicodedata.normalize("NFC", text)

    # 2. Normalisation des sauts de ligne
    text = text.replace("\r\n", "\n")
    text = text.replace("\r", "\n")

    # 3. Suppression des espaces en fin de ligne
    text = "\n".join(
        line.rstrip(" \t")
        for line in text.split("\n")
    )

    # 4. Reduction des lignes vides excessives
    text = re.sub(r"\n{3,}", "\n\n", text)

    # 5. Suppression des espaces aux extremites
    return text.strip(" \t\n")

# C.3. Test de la fonction de nettoyage

sample = corpus[0]

original_text = sample["text"]
cleaned_text = clean_text(original_text)

print("\n" + "=" * 60)
print("TEST DU NETTOYAGE")
print("=" * 60)

print("Page :", sample["page_id"])

print("Caracteres avant :", len(original_text))
print("Caracteres apres :", len(cleaned_text))

print("Mots avant :", len(original_text.split()))
print("Mots apres :", len(cleaned_text.split()))

print("\nAVANT NETTOYAGE :")
print(repr(original_text[:500]))

print("\nAPRES NETTOYAGE :")
print(repr(cleaned_text[:500]))

# D.1. Detection des caracteres suspects

SUSPICIOUS_PATTERN = (
    r"[\uFFFD\uE000-\uF8FF"
    r"\x00-\x08\x0B\x0C\x0E-\x1F]"
)

def detect_suspicious_characters(text):

    characters = re.findall(SUSPICIOUS_PATTERN, text)

    return [
        f"U+{ord(char):04X}"
        for char in characters
    ]

# D.2. Traitement du corpus

clean_corpus = []
report = []

for record in tqdm(corpus, desc="Preprocessing", unit="page"):

    page_id = record["page_id"]

    original_text = record["text"]
    cleaned_text = clean_text(original_text)

    # Classification de la page
    if page_id in INTRODUCTION_PAGES:
        page_type = "chapter_introduction"
    else:
        page_type = "technical_content"

    # Detection des anomalies
    suspicious_chars = detect_suspicious_characters(
        cleaned_text
    )

    requires_review = bool(suspicious_chars)

    # Definition du statut d'indexation
    if requires_review:
        indexing_status = "pending_review"

    elif page_type == "chapter_introduction":
        indexing_status = "navigation_only"

    else:
        indexing_status = "pending_validation"

    # Conservation des metadonnees originales
    clean_record = record.copy()

    clean_record["text"] = cleaned_text
    clean_record["page_type"] = page_type
    clean_record["requires_review"] = requires_review
    clean_record["suspicious_unicode"] = suspicious_chars
    clean_record["indexing_status"] = indexing_status

    clean_corpus.append(clean_record)

    # Preparation du rapport
    report.append({
        "page_id": page_id,
        "document_id": record["document_id"],
        "page_type": page_type,
        "characters_before": len(original_text),
        "characters_after": len(cleaned_text),
        "words_before": len(original_text.split()),
        "words_after": len(cleaned_text.split()),
        "requires_review": requires_review,
        "indexing_status": indexing_status
    })


    # D.3. Verification du traitement

df = pd.DataFrame(report)

print("\n" + "=" * 60)
print("RAPPORT DE TRAITEMENT")
print("=" * 60)

print("Pages traitees :", len(clean_corpus))

print("\nClassification des pages :")
print(df["page_type"].value_counts())

print("\nStatuts d'indexation :")
print(df["indexing_status"].value_counts())

print("\nPages avec anomalies :")
print(df[df["requires_review"]][
    ["page_id", "indexing_status"]
])

# E.1. Export du corpus nettoye

with open(OUTPUT_PATH, "w", encoding="utf-8") as file:

    json.dump(
        clean_corpus,
        file,
        ensure_ascii=False,
        indent=4
    )

print("\nCorpus nettoye :", OUTPUT_PATH.name)

# E.2. Export du rapport de preprocessing

df.to_csv(
    REPORT_PATH,
    index=False,
    encoding="utf-8-sig"
)

print("Rapport genere :", REPORT_PATH.name)

print("\n" + "=" * 60)
print("PREPROCESSING TERMINE")
print("=" * 60)