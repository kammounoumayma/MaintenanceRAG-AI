
from pathlib import Path

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt


# ============================================================
# 1. Configuration
# ============================================================

BASE_DIR = Path(__file__).resolve().parent.parent

EVALUATION_DIR = BASE_DIR / "data" / "evaluation"

FIGURES_DIR = EVALUATION_DIR / "figures"

FIGURES_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 11,
    "axes.titlesize": 14,
    "axes.labelsize": 11,
    "figure.dpi": 120
})


# ============================================================
# 2. Chargement des resultats
# ============================================================

retrieval = pd.read_csv(
    EVALUATION_DIR / "evaluation_summary.csv"
)

generation = pd.read_csv(
    EVALUATION_DIR / "generation_summary.csv"
)

details = pd.read_csv(
    EVALUATION_DIR / "generation_scored.csv"
)


# ============================================================
# 3. Fonction de sauvegarde
# ============================================================

def save_figure(filename):

    plt.tight_layout()

    path = FIGURES_DIR / filename

    plt.savefig(
        path,
        dpi=300,
        bbox_inches="tight",
        facecolor="white"
    )

    plt.close()

    print("Graphique genere :", path.name)


# ============================================================
# 4. Comparaison Semantic vs Hybrid Retrieval
# ============================================================

def plot_retrieval_comparison():

    metrics = [
        "Hit@1",
        "Hit@3",
        "Precision@3",
        "Recall@3",
        "MRR@3"
    ]

    v1 = retrieval.loc[
        retrieval["Method"] == "V1_Semantic",
        metrics
    ].iloc[0] * 100

    v2 = retrieval.loc[
        retrieval["Method"] == "V2_Hybrid",
        metrics
    ].iloc[0] * 100

    x = np.arange(len(metrics))

    width = 0.35

    fig, ax = plt.subplots(figsize=(11, 6))

    bars1 = ax.bar(
        x - width / 2,
        v1,
        width,
        label="V1 - Semantic Retrieval",
        color="#94A3B8"
    )

    bars2 = ax.bar(
        x + width / 2,
        v2,
        width,
        label="V2 - Hybrid Retrieval",
        color="#2563EB"
    )

    ax.bar_label(
        bars1,
        fmt="%.2f",
        padding=3,
        fontsize=9
    )

    ax.bar_label(
        bars2,
        fmt="%.2f",
        padding=3,
        fontsize=9
    )

    ax.set_title(
        "MaintenanceRAG AI - Comparaison des performances"
    )

    ax.set_ylabel("Score (%)")

    ax.set_xticks(x)
    ax.set_xticklabels(metrics)

    ax.set_ylim(0, 115)

    ax.legend(loc="upper center")

    ax.grid(axis="y", alpha=0.2)
    ax.set_axisbelow(True)

    save_figure("01_retrieval_comparison.png")


# ============================================================
# 5. Qualite des reponses generees
# ============================================================

def plot_generation_quality():

    labels = generation["Metric"].str.replace(
        "_", " ", regex=False
    )

    values = generation["Percentage"]

    fig, ax = plt.subplots(figsize=(10, 6))

    colors = [
        "#D97706" if value < 80 else "#2563EB"
        for value in values
    ]

    bars = ax.barh(
        labels,
        values,
        color=colors
    )

    ax.bar_label(
        bars,
        fmt="%.2f%%",
        padding=5
    )

    ax.set_title(
        "MaintenanceRAG AI - Qualite des reponses\n"
        "Notation qualitative preliminaire"
    )

    ax.set_xlabel("Score (%)")

    ax.set_xlim(0, 115)

    ax.invert_yaxis()

    ax.grid(axis="x", alpha=0.2)
    ax.set_axisbelow(True)

    save_figure("02_generation_quality.png")


# ============================================================
# 6. Comparaison de la latence de recherche
# ============================================================

def plot_retrieval_latency():

    labels = [
        "Semantic Retrieval V1",
        "Hybrid Retrieval V2"
    ]

    values = [
        retrieval.loc[
            retrieval["Method"] == "V1_Semantic",
            "Latency_ms"
        ].iloc[0],

        retrieval.loc[
            retrieval["Method"] == "V2_Hybrid",
            "Latency_ms"
        ].iloc[0]
    ]

    fig, ax = plt.subplots(figsize=(8, 5))

    bars = ax.bar(
        labels,
        values,
        color=["#94A3B8", "#2563EB"],
        width=0.5
    )

    ax.bar_label(
        bars,
        fmt="%.2f ms",
        padding=5
    )

    ax.set_title(
        "MaintenanceRAG AI - Latence de recherche"
    )

    ax.set_ylabel("Temps moyen (ms)")

    ax.set_ylim(0, max(values) * 1.25)

    ax.grid(axis="y", alpha=0.2)
    ax.set_axisbelow(True)

    save_figure("03_retrieval_latency.png")


# ============================================================
# 7. Temps de generation par question
# ============================================================

def plot_generation_latency():

    successful = details[
        details["Execution_Status"] == "Success"
    ]

    questions = successful["Question_ID"]

    seconds = successful["Latency_ms"] / 1000

    average = seconds.mean()

    fig, ax = plt.subplots(figsize=(10, 6))

    bars = ax.bar(
        questions,
        seconds,
        color="#2563EB",
        width=0.6
    )

    ax.bar_label(
        bars,
        fmt="%.2f",
        padding=4,
        fontsize=10
    )

    ax.axhline(
        average,
        color="#DC2626",
        linestyle="--",
        linewidth=1.5,
        label=f"Moyenne : {average:.2f} s"
    )

    ax.set_title(
        "MaintenanceRAG AI - Temps de reponse par question"
    )

    ax.set_xlabel("Identifiant de la question")

    ax.set_ylabel("Temps total (secondes)")

    ax.set_ylim(0, seconds.max() * 1.25)

    ax.legend()

    ax.grid(axis="y", alpha=0.2)
    ax.set_axisbelow(True)

    save_figure("04_generation_latency.png")


# ============================================================
# 8. Execution principale
# ============================================================

def main():

    print("=" * 65)
    print("MAINTENANCERAG AI - VISUALISATION DES RESULTATS")
    print("=" * 65)

    plot_retrieval_comparison()

    plot_generation_quality()

    plot_retrieval_latency()

    plot_generation_latency()

    print("\n" + "=" * 65)
    print("VISUALISATION TERMINEE")
    print("=" * 65)

    print("\nNombre de graphiques generes : 4")

    print("\nDossier de destination :")
    print(FIGURES_DIR)


if __name__ == "__main__":
    main()
