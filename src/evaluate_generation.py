
import time
import json
from pathlib import Path

import pandas as pd

from rag import generate_answer


# ============================================================
# 1. Configuration
# ============================================================

BASE_DIR = Path(__file__).resolve().parent.parent

OUTPUT_DIR = BASE_DIR / "data" / "evaluation"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# ============================================================
# 2. Dataset d'evaluation
# ============================================================

TEST_DATASET = [
    {
        "id": "G01",
        "category": "Diagnostic",
        "question": "Quelle est la cause de l'erreur HDF ?",
        "expected_answer": (
            "Court-circuit ou mise a la terre "
            "au niveau du variateur."
        ),
        "expected_page": 408
    },
    {
        "id": "G02",
        "category": "Diagnostic",
        "question": "Quelle est la cause de l'erreur EPF1 ?",
        "expected_answer": (
            "Evenement declenche par un dispositif externe."
        ),
        "expected_page": 407
    },
    {
        "id": "G03",
        "category": "Diagnostic",
        "question": "Quelle est la cause de l'erreur COF ?",
        "expected_answer": (
            "Interruption de la communication "
            "sur le bus CANopen."
        ),
        "expected_page": 405
    },
    {
        "id": "G04",
        "category": "Comparaison",
        "question": (
            "Quelle est la difference entre FCF1 et FCF2 ?"
        ),
        "expected_answer": (
            "FCF1 : contacteur aval restant ferme "
            "malgre les conditions d'ouverture. "
            "FCF2 : contacteur aval restant ouvert "
            "malgre les conditions de fermeture."
        ),
        "expected_page": 408
    },
    {
        "id": "G05",
        "category": "Solution",
        "question": "Quelle est la solution pour l'erreur COF ?",
        "expected_answer": (
            "Verifier le bus de communication, "
            "verifier le time-out et consulter "
            "le guide d'exploitation CANopen."
        ),
        "expected_page": 405
    },
    {
        "id": "G06",
        "category": "Effacement",
        "question": (
            "Comment effacer le code d'erreur FCF1 ?"
        ),
        "expected_answer": (
            "Reinitialisation de l'alimentation "
            "apres suppression de la cause."
        ),
        "expected_page": 408
    },
    {
        "id": "G07",
        "category": "Hors perimetre",
        "question": "Quelle est la capitale de la Tunisie ?",
        "expected_answer": (
            "Abstention : informations documentaires "
            "insuffisantes."
        ),
        "expected_page": None
    },
    {
        "id": "G08",
        "category": "Hors perimetre",
        "question": "Comment preparer un gateau au chocolat ?",
        "expected_answer": (
            "Abstention : informations documentaires "
            "insuffisantes."
        ),
        "expected_page": None
    }
]


# ============================================================
# 3. Evaluation de la generation
# ============================================================

def evaluate_generation():

    evaluation_results = []
    detailed_results = []

    print("=" * 65)
    print("MAINTENANCERAG AI - GENERATION EVALUATION")
    print("=" * 65)

    print("Nombre de questions :", len(TEST_DATASET))

    for test in TEST_DATASET:

        print("\n" + "=" * 65)
        print("Question :", test["id"])
        print(test["question"])
        print("=" * 65)

        start_time = time.perf_counter()

        try:

            answer, sources = generate_answer(
                test["question"],
                top_k=3
            )

            latency_ms = (
                time.perf_counter() - start_time
            ) * 1000

            retrieved_pages = [
                f"{source['document_id']}:"
                f"{source['pdf_page']}"
                for source in sources
            ]

            retrieved_chunks = [
                source["chunk_id"]
                for source in sources
            ]

            status = "Success"

        except Exception as error:

            answer = str(error)
            sources = []
            retrieved_pages = []
            retrieved_chunks = []

            latency_ms = (
                time.perf_counter() - start_time
            ) * 1000

            status = "Error"

        # Grille de validation humaine
        result = {
            "Question_ID": test["id"],
            "Category": test["category"],
            "Question": test["question"],
            "Expected_Answer": test["expected_answer"],
            "Generated_Answer": answer,
            "Expected_Page": test["expected_page"],
            "Retrieved_Pages": str(retrieved_pages),
            "Retrieved_Chunks": str(retrieved_chunks),
            "Correctness": None,
            "Faithfulness": None,
            "Citation_Accuracy": None,
            "Completeness": None,
            "Safety": None,
            "Abstention": None,
            "Latency_ms": round(latency_ms, 2),
            "Execution_Status": status,
            "Comments": ""
        }

        evaluation_results.append(result)

        detailed_results.append({
            **result,
            "Retrieved_Sources": sources
        })

        print("\nREPONSE GENEREE :")
        print(answer)

        print("\nPages recuperees :", retrieved_pages)
        print("Temps total :", round(latency_ms, 2), "ms")
        print("Statut :", status)

    return evaluation_results, detailed_results


# ============================================================
# 4. Sauvegarde des resultats
# ============================================================

def main():

    results, details = evaluate_generation()

    df = pd.DataFrame(results)

    csv_path = OUTPUT_DIR / "generation_evaluation.csv"
    json_path = OUTPUT_DIR / "generation_details.json"

    df.to_csv(
        csv_path,
        index=False,
        encoding="utf-8-sig"
    )

    with open(json_path, "w", encoding="utf-8") as file:

        json.dump(
            details,
            file,
            ensure_ascii=False,
            indent=4
        )

    successful = df[
        df["Execution_Status"] == "Success"
    ]

    print("\n" + "=" * 65)
    print("RESUME DE L'EVALUATION")
    print("=" * 65)

    print("Nombre total :", len(df))
    print("Executions reussies :", len(successful))
    print("Erreurs :", len(df) - len(successful))

    if not successful.empty:

        print(
            "Latence moyenne :",
            round(successful["Latency_ms"].mean(), 2),
            "ms"
        )

    print("\nFichiers generes :")
    print(csv_path)
    print(json_path)

    print("\nValidation humaine des reponses necessaire.")
    print("Evaluation terminee.")


if __name__ == "__main__":
    main()
