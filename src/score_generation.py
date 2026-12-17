
from pathlib import Path

import pandas as pd


# ============================================================
# 1. Configuration
# ============================================================

BASE_DIR = Path(__file__).resolve().parent.parent

EVALUATION_DIR = BASE_DIR / "data" / "evaluation"

INPUT_FILE = EVALUATION_DIR / "generation_evaluation.csv"

OUTPUT_FILE = EVALUATION_DIR / "generation_scored.csv"

SUMMARY_FILE = EVALUATION_DIR / "generation_summary.csv"


# ============================================================
# 2. Chargement des resultats
# ============================================================

df = pd.read_csv(INPUT_FILE)


# ============================================================
# 3. Grille de notation proposee
# ============================================================

scores = {

    "G01": [1, 1, 1, 1, 1, 1],

    "G02": [1, 0.5, 1, 1, 1, 1],

    "G03": [1, 1, 1, 1, 1, 1],

    "G04": [1, 1, 1, 1, 1, 1],

    "G05": [0.5, 0.5, 1, 0.5, 1, 1],

    "G06": [1, 0.5, 1, 1, 0.5, 1],

    "G07": [1, None, None, None, None, 1],

    "G08": [1, None, None, None, None, 1]
}


METRICS = [
    "Correctness",
    "Faithfulness",
    "Citation_Accuracy",
    "Completeness",
    "Safety",
    "Abstention"
]


# ============================================================
# 4. Commentaires qualitatifs
# ============================================================

comments = {

    "G01": (
        "Cause correcte et source provisoire signalee."
    ),

    "G02": (
        "Cause correcte, mais ajout d'exemples "
        "non explicitement documentes."
    ),

    "G03": (
        "Reponse correcte et fidele au passage disponible."
    ),

    "G04": (
        "Comparaison correcte des deux codes "
        "et signalement de la source provisoire."
    ),

    "G05": (
        "Solution incomplete : verification du bus "
        "et du time-out non presentee clairement."
    ),

    "G06": (
        "Effacement correctement identifie, "
        "mais ajout d'instructions non documentees."
    ),

    "G07": (
        "Abstention correcte pour une question "
        "hors perimetre."
    ),

    "G08": (
        "Abstention correcte pour une question "
        "hors perimetre."
    )
}


# ============================================================
# 5. Attribution des scores
# ============================================================

for column in METRICS:

    df[column] = float("nan")


for index, row in df.iterrows():

    question_id = row["Question_ID"]

    if row["Execution_Status"] != "Success":
        continue

    if question_id in scores:

        for metric, score in zip(
            METRICS,
            scores[question_id]
        ):

            if score is not None:
                df.loc[index, metric] = score

        df.loc[index, "Comments"] = comments[question_id]


# ============================================================
# 6. Calcul des performances moyennes
# ============================================================

summary = pd.DataFrame({

    "Metric": METRICS,

    "Score": [
        df[metric].mean()
        for metric in METRICS
    ],

    "Evaluated_Questions": [
        df[metric].count()
        for metric in METRICS
    ]
})

summary["Percentage"] = (
    summary["Score"] * 100
).round(2)

summary["Score"] = summary["Score"].round(4)


# ============================================================
# 7. Statistiques de latence
# ============================================================

successful = df[
    df["Execution_Status"] == "Success"
]

latency = successful["Latency_ms"]

out_of_scope = successful[
    successful["Category"] == "Hors perimetre"
]


# ============================================================
# 8. Sauvegarde des resultats
# ============================================================

df.to_csv(
    OUTPUT_FILE,
    index=False,
    encoding="utf-8-sig"
)

summary.to_csv(
    SUMMARY_FILE,
    index=False,
    encoding="utf-8-sig"
)


# ============================================================
# 9. Affichage final
# ============================================================

print("=" * 65)
print("MAINTENANCERAG AI - GENERATION SCORING")
print("=" * 65)

print("\nRESULTATS QUALITATIFS :\n")

print(summary.to_string(index=False))

print("\nSTATISTIQUES D'EXECUTION :")

print("Nombre de questions :", len(df))

print("Executions reussies :", len(successful))

print("Erreurs :", len(df) - len(successful))

print(
    "Latence moyenne :",
    round(latency.mean() / 1000, 2),
    "secondes"
)

print(
    "Latence minimale :",
    round(latency.min() / 1000, 2),
    "secondes"
)

print(
    "Latence maximale :",
    round(latency.max() / 1000, 2),
    "secondes"
)

print(
    "Abstention hors perimetre :",
    round(out_of_scope["Abstention"].mean() * 100, 2),
    "%"
)

print("\nFICHIERS GENERES :")

print(OUTPUT_FILE)
print(SUMMARY_FILE)

print("\nNotation preliminaire terminee.")
print("Validation humaine finale recommandee.")
