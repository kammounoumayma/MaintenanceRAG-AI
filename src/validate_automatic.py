from pathlib import Path
import pandas as pd

# Chemins des fichiers
BASE_DIR = Path(__file__).resolve().parent.parent
PROCESSED_DIR = BASE_DIR / "data" / "processed"

VALIDATION_PATH = PROCESSED_DIR / "document_validation.csv"
OUTPUT_PATH = PROCESSED_DIR / "indexing_candidates.csv"

# Chargement du rapport
df = pd.read_csv(VALIDATION_PATH, sep=";")

# Verification des identifiants
assert len(df) == 34, "Nombre de pages incorrect"
assert df["page_id"].is_unique, "Identifiants dupliques"

# Conservation des decisions originales
df["indexing_decision"] = "excluded"

# Pages approuvees manuellement
df.loc[
    df["validation_decision"] == "approved",
    "indexing_decision"
] = "manual_approved"

# Pages candidates au prototype
mask = (
    (df["validation_decision"] == "pending_validation")
    & (df["page_type"] == "technical_content")
    & (df["word_count"] >= 30)
)

df.loc[mask, "indexing_decision"] = "provisional_candidate"

# Sauvegarde du nouveau rapport
df.to_csv(
    OUTPUT_PATH,
    sep=";",
    index=False,
    encoding="utf-8-sig"
)

print("=" * 60)
print("MAINTENANCERAG AI - AUTOMATIC SCREENING")
print("=" * 60)

print("Pages analysees :", len(df))

print("\nResultats :")
print(df["indexing_decision"].value_counts())

print("\nRapport genere :", OUTPUT_PATH.name)
print("=" * 60)