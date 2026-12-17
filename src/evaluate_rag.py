
import time
from pathlib import Path

import pandas as pd

from retrieval_v1 import retrieve as retrieve_v1
from retrieval import retrieve as retrieve_v2


# ============================================================
# 1. Configuration
# ============================================================

BASE_DIR = Path(__file__).resolve().parent.parent

OUTPUT_DIR = BASE_DIR / "data" / "evaluation"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

TOP_K = 3


# ============================================================
# 2. Dataset d'evaluation preliminaire
# ============================================================

TEST_DATASET = [
    {
        "id": "Q01",
        "question": "Quelle est la cause de l'erreur HDF ?",
        "relevant_pages": [408]
    },
    {
        "id": "Q02",
        "question": "Quelle est la cause de l'erreur EPF1 ?",
        "relevant_pages": [407]
    },
    {
        "id": "Q03",
        "question": "Quelle est la cause de l'erreur EEF1 ?",
        "relevant_pages": [406]
    },
    {
        "id": "Q04",
        "question": "Quelle est la cause de l'erreur CFF ?",
        "relevant_pages": [404]
    },
    {
        "id": "Q05",
        "question": "Quelle est la difference entre FCF1 et FCF2 ?",
        "relevant_pages": [408]
    },
    {
        "id": "Q06",
        "question": "Quelle est la cause de l'erreur COF ?",
        "relevant_pages": [405]
    },
    {
        "id": "Q07",
        "question": "Quelle est la solution pour l'erreur COF ?",
        "relevant_pages": [405]
    }
]


# ============================================================
# 3. Calcul des metriques
# ============================================================

def calculate_metrics(results, relevant_pages, k=3):

    expected = {
        ("DOC01", int(page))
        for page in relevant_pages
    }

    retrieved = [
        (
            result["document_id"],
            int(result["pdf_page"])
        )
        for result in results[:k]
    ]

    # Correspondances pertinentes
    matches = [
        int(page in expected)
        for page in retrieved
    ]

    # Hit@1
    hit_at_1 = int(bool(matches) and matches[0] == 1)

    # Hit@K
    hit_at_k = int(any(matches))

    # Pages pertinentes distinctes retrouvees
    relevant_found = set(retrieved) & expected

    # Precision au niveau des pages distinctes
    precision_at_k = len(relevant_found) / k

    # Recall@K
    recall_at_k = (
        len(relevant_found) / len(expected)
        if expected else 0.0
    )

    # Reciprocal Rank
    reciprocal_rank = 0.0

    for rank, match in enumerate(matches, start=1):

        if match == 1:
            reciprocal_rank = 1.0 / rank
            break

    return {
        "Hit@1": hit_at_1,
        "Hit@3": hit_at_k,
        "Precision@3": precision_at_k,
        "Recall@3": recall_at_k,
        "MRR@3": reciprocal_rank
    }


# ============================================================
# 4. Evaluation d'une methode
# ============================================================

def evaluate_method(method_name, retrieval_function):

    evaluation_results = []

    print("\n" + "=" * 65)
    print("EVALUATION :", method_name)
    print("=" * 65)

    # Warm-up : exclure le premier appel du chronometrage
    retrieval_function(
        "Erreur COF",
        top_k=TOP_K
    )

    for test in TEST_DATASET:

        question = test["question"]

        # Mesure du temps de recherche
        start_time = time.perf_counter()

        results = retrieval_function(
            question,
            top_k=TOP_K
        )

        end_time = time.perf_counter()

        latency_ms = (
            end_time - start_time
        ) * 1000

        # Calcul des metriques
        metrics = calculate_metrics(
            results,
            test["relevant_pages"],
            TOP_K
        )

        retrieved_pages = [
            f"{result['document_id']}:"
            f"{result['pdf_page']}"
            for result in results
        ]

        evaluation_results.append({
            "Method": method_name,
            "Question_ID": test["id"],
            "Question": question,
            "Expected_Pages": str(test["relevant_pages"]),
            "Retrieved_Pages": str(retrieved_pages),
            **metrics,
            "Latency_ms": latency_ms
        })

        print("\nQuestion :", test["id"])
        print(question)
        print("Pages attendues :", test["relevant_pages"])
        print("Pages retrouvees :", retrieved_pages)
        print("Hit@1 :", metrics["Hit@1"])
        print("Hit@3 :", metrics["Hit@3"])
        print("MRR@3 :", round(metrics["MRR@3"], 4))
        print("Temps :", round(latency_ms, 2), "ms")

    return pd.DataFrame(evaluation_results)


# ============================================================
# 5. Comparaison des deux versions
# ============================================================

def main():

    print("=" * 65)
    print("MAINTENANCERAG AI - RETRIEVAL EVALUATION")
    print("=" * 65)

    print("Nombre de questions :", len(TEST_DATASET))
    print("Top K :", TOP_K)

    # Evaluation V1
    df_v1 = evaluate_method(
        "V1_Semantic",
        retrieve_v1
    )

    # Evaluation V2
    df_v2 = evaluate_method(
        "V2_Hybrid",
        retrieve_v2
    )

    # Fusion des resultats
    df_results = pd.concat(
        [df_v1, df_v2],
        ignore_index=True
    )

    # Calcul des performances moyennes
    metric_columns = [
        "Hit@1",
        "Hit@3",
        "Precision@3",
        "Recall@3",
        "MRR@3",
        "Latency_ms"
    ]

    summary = (
        df_results
        .groupby("Method")[metric_columns]
        .mean()
        .round(4)
    )

    # Sauvegarde des resultats
    df_results.to_csv(
        OUTPUT_DIR / "evaluation_details.csv",
        index=False,
        encoding="utf-8-sig"
    )

    summary.to_csv(
        OUTPUT_DIR / "evaluation_summary.csv",
        encoding="utf-8-sig"
    )

    # Affichage final
    print("\n" + "=" * 65)
    print("COMPARAISON FINALE V1 VS V2")
    print("=" * 65)

    print(summary.to_string())

    print("\nFichiers generes :")
    print(OUTPUT_DIR / "evaluation_details.csv")
    print(OUTPUT_DIR / "evaluation_summary.csv")

    print("\nEvaluation terminee avec succes.")


if __name__ == "__main__":
    main()
