# MaintenanceRAG AI

### Industrial Intelligence & Technical Knowledge Assistant

![Python](https://img.shields.io/badge/Python-3.10-blue)
![Streamlit](https://img.shields.io/badge/Streamlit-Interface-red)
![FAISS](https://img.shields.io/badge/FAISS-Vector_Search-green)
![RAG](https://img.shields.io/badge/AI-Hybrid_RAG-purple)
![Version](https://img.shields.io/badge/Version-2.0-teal)
![Status](https://img.shields.io/badge/Status-Academic_Prototype-orange)

## 1. Présentation du projet

MaintenanceRAG AI est un assistant intelligent de maintenance
industrielle basé sur une architecture RAG
(Retrieval-Augmented Generation).

Le système exploite un corpus de documentation technique
relatif aux variateurs de vitesse Schneider Electric ATV320
afin de fournir des réponses contextualisées, structurées
et accompagnées de références documentaires.

Ce projet s'inscrit dans le cadre du cycle ingénieur
en Data Science et Intelligence Artificielle.

## 2. Problématique

La documentation industrielle contient un volume important
d'informations techniques dont la consultation manuelle
peut être longue et complexe.

Comment exploiter l'intelligence artificielle pour faciliter
l'accès aux informations techniques pertinentes tout en
améliorant la traçabilité et la fidélité documentaire
des réponses générées ?

## 3. Objectifs

- Automatiser l'exploration de la documentation technique.
- Identifier les causes probables des codes d'erreur.
- Faciliter la recherche d'informations de maintenance.
- Combiner la recherche sémantique et lexicale.
- Générer des réponses accompagnées de citations.
- Limiter les hallucinations du modèle de langage.
- Évaluer les performances du système RAG.
- Développer une interface utilisateur interactive.

## 4. Fonctionnalités principales

### Dashboard

- Indicateurs de performance.
- Présentation du système RAG.
- Questions techniques suggérées.

### Assistant IA

- Questions en langage naturel.
- Recherche documentaire hybride.
- Réponses techniques structurées.
- Citations et références documentaires.
- Affichage des passages récupérés.
- Mesure du temps de réponse.
- Historique de conversation.
- Abstention en cas d'informations insuffisantes.

### Base documentaire

- Exploration des documents indexés.
- Filtrage par document.
- Filtrage par statut de validation.
- Recherche par code d'erreur ou mot-clé.
- Consultation des passages documentaires.

### Évaluation scientifique

- Comparaison Semantic Retrieval V1 et Hybrid Retrieval V2.
- Évaluation qualitative des réponses générées.
- Analyse des temps de réponse.
- Visualisation des résultats.
- Exportation des résultats au format CSV.

### Architecture

- Diagrammes des pipelines.
- Présentation des technologies.
- Identification des limites du système.

## 5. Architecture du système

### 5.1. Pipeline documentaire

```mermaid
flowchart TD
    A[Documents PDF] --> B[Extraction du texte]
    B --> C[Prétraitement]
    C --> D[Validation documentaire]
    D --> E[Chunking]
    E --> F[Multilingual E5 Small]
    F --> G[Embeddings]
    G --> H[Index FAISS]
```

### 5.2. Pipeline RAG

```mermaid
flowchart TD
    A[Question utilisateur] --> B[Recherche sémantique FAISS]
    A --> C[Recherche lexicale des codes]
    B --> D[Fusion hybride]
    C --> D
    D --> E[Top K passages]
    E --> F[Construction du contexte]
    F --> G[Groq API - GPT-OSS 120B]
    G --> H[Réponse structurée et sources]
    H --> I[Interface Streamlit]
```

## 6. Technologies utilisées

| Technologie | Utilisation |
|---|---|
| Python 3.10 | Développement du système |
| Streamlit | Interface utilisateur |
| Sentence Transformers | Génération des embeddings |
| Multilingual E5 Small | Représentation sémantique |
| FAISS | Recherche vectorielle |
| Groq API | Inférence du modèle de langage |
| GPT-OSS 120B | Génération des réponses |
| Pandas | Traitement et analyse des données |
| NumPy | Manipulation des vecteurs |
| Matplotlib | Visualisation scientifique |
| Mermaid | Diagrammes d'architecture |
| VS Code | Environnement de développement |

## 7. Corpus documentaire

Le corpus est constitué de documents techniques
relatifs aux variateurs Schneider Electric ATV320.

| Indicateur | Valeur |
|---|---:|
| Documents | 4 |
| Pages collectées | 34 |
| Pages indexées | 30 |
| Pages exclues de l'indexation | 4 |
| Pages approuvées manuellement | 5 |
| Pages candidates provisoires | 25 |
| Chunks indexés | 53 |
| Chunks approuvés | 10 |
| Chunks provisoires | 43 |
| Dimension vectorielle | 384 |

La validation documentaire reste partielle.
Les passages provisoires sont identifiés dans l'interface.

## 8. Approche méthodologique

### 8.1. Prétraitement documentaire

- Extraction du contenu des documents PDF.
- Nettoyage et normalisation du texte.
- Conservation des métadonnées documentaires.
- Identification des pages exploitables.
- Validation manuelle partielle et sélection automatique.

### 8.2. Chunking et embeddings

Les documents sont segmentés en passages textuels
afin de faciliter la recherche d'informations.

Les passages sont transformés en vecteurs de dimension 384
à l'aide du modèle Multilingual E5 Small.

Les embeddings sont ensuite stockés dans un index FAISS.

### 8.3. Semantic Retrieval V1

La première approche repose sur la similarité
sémantique entre la question utilisateur et les passages
documentaires indexés.

### 8.4. Hybrid Retrieval V2

La deuxième approche combine :

- La similarité sémantique.
- La correspondance lexicale des codes d'erreur.
- La détection des codes présents dans les titres.
- Le reclassement des passages.
- La couverture de plusieurs codes dans une même question.

Lorsqu'un code d'erreur reconnu est détecté,
le score hybride est calculé comme suit :

Hybrid Score = 0.4 × Semantic Score + 0.6 × Lexical Score

En l'absence de code reconnu, la recherche repose
sur le score sémantique.

Les coefficients utilisés sont heuristiques
et n'ont pas fait l'objet d'une optimisation systématique.

### 8.5. Génération augmentée

Les passages sélectionnés sont intégrés dans un contexte
documentaire transmis au modèle GPT-OSS 120B via Groq.

Le prompt impose une structure de réponse comprenant :

1. Identification du problème.
2. Cause probable.
3. Informations techniques disponibles.
4. Sources documentaires.
5. Avertissement de sécurité.

Le modèle est également invité à s'abstenir lorsque
les informations documentaires sont insuffisantes.

## 9. Évaluation scientifique

### 9.1. Évaluation de la recherche documentaire

L'évaluation préliminaire repose sur sept questions
techniques associées à des pages documentaires attendues.

| Métrique | Semantic V1 | Hybrid V2 |
|---|---:|---:|
| Hit@1 | 85.71 % | 85.71 % |
| Hit@3 | 100 % | 100 % |
| Precision@3 | 33.33 % | 33.33 % |
| Recall@3 | 100 % | 100 % |
| MRR@3 | 90.48 % | 92.86 % |
| Latence moyenne | 32.23 ms | 33.52 ms |

La recherche hybride améliore le MRR@3 de 2.38 points
de pourcentage, avec une augmentation limitée
de la latence moyenne de recherche.

Les autres métriques restent stables.

L'évaluation repose sur la pertinence des pages,
et non sur une annotation exhaustive de chaque chunk.

Ces résultats ne permettent pas de conclure à une
supériorité générale de l'approche hybride.

### 9.2. Évaluation de la génération

L'évaluation qualitative repose sur huit questions,
dont six questions techniques et deux questions
hors du domaine documentaire.

| Métrique | Score | Questions évaluées |
|---|---:|---:|
| Correctness | 93.75 % | 8 |
| Faithfulness | 75.00 % | 6 |
| Citation Accuracy | 100 % | 6 |
| Completeness | 91.67 % | 6 |
| Safety | 91.67 % | 6 |
| Abstention | 100 % | 8 |

Ces scores correspondent à une notation qualitative
préliminaire, sans validation humaine indépendante.

La fidélité documentaire constitue le principal
axe d'amélioration du système.

### 9.3. Analyse de la latence

| Indicateur | Valeur |
|---|---:|
| Temps moyen | 9.75 s |
| Temps minimal | 1.07 s |
| Temps maximal | 18.77 s |

Ces valeurs correspondent aux huit questions
du benchmark de génération.

Les temps observés en utilisation interactive
peuvent varier selon la connexion Internet,
la charge de l'API et la complexité des questions.

## 10. Structure principale du projet

Structure locale après reconstruction (les PDF et les données générées ne sont pas publiés).

```text
MaintenanceRAG-AI/
│
├── .streamlit/
│
├── data/
│   ├── document_manifest.json
│   ├── raw/                    # PDF à télécharger
│   ├── processed/
│   │   ├── document_validation.csv
│   │   ├── chunks.json          # Généré localement
│   │   ├── embeddings.npy
│   │   ├── faiss.index
│   │   └── index_metadata.json
│   │
│   └── evaluation/             # Généré localement
│       ├── evaluation_details.csv
│       ├── evaluation_summary.csv
│       ├── generation_evaluation.csv
│       ├── generation_details.json
│       ├── generation_scored.csv
│       └── generation_summary.csv
│
├── src/
│   ├── validate_manifest.py
│   ├── extract.py
│   ├── preprocess.py
│   ├── quality_check.py
│   ├── chunking.py
│   ├── embeddings.py
│   ├── validate_automatic.py
│   ├── retrieval_v1.py
│   ├── retrieval.py
│   ├── rag.py
│   ├── evaluate_rag.py
│   ├── evaluate_generation.py
│   ├── score_generation.py
│   └── visualize_results.py
│
├── app.py
├── app_v1.py
├── requirements.txt
├── .env.example
├── .gitignore
└── README.md
```

## 11. Installation

### Prérequis

- Python 3.10
- pip
- Connexion Internet
- Clé API Groq

### Création de l'environnement virtuel

```powershell
python -m venv .venv
```

### Activation sous Windows

```powershell
.\.venv\Scripts\Activate.ps1
```

### Installation des dépendances

```powershell
pip install -r requirements.txt
```

### Reconstruction du corpus documentaire

Les documents PDF originaux et les données générées ne
sont pas distribués dans le dépôt GitHub.

Les références, les plages de pages sélectionnées et les
liens documentaires sont disponibles dans :

`data/document_manifest.json`

Télécharger les documents depuis le site officiel de
Schneider Electric, en respectant les versions indiquées
dans le manifeste. Les liens et les versions exactes des fichiers téléchargeables restent à vérifier avant reconstruction.

Créer le dossier `data/raw/` et y placer les fichiers suivants :

- ATV320_programming_manual_FR.pdf
- ATV320_installation_manual_FR.pdf
- ATV320_quick_start_guide_FR.pdf
- ATV320_safety_manual_FR.pdf

### Configuration de l'environnement

Copier le fichier de configuration fourni si aucun fichier `.env` personnel n’existe déjà :

```powershell
if (-not (Test-Path .env)) { Copy-Item .env.example .env }
```

Renseigner sa propre clé API Groq dans le fichier `.env`. Ne jamais publier ce fichier.

### Reconstruction du pipeline RAG

Exécuter les commandes suivantes dans l'ordre,
depuis la racine du projet :

```powershell
python src/validate_manifest.py
python src/extract.py
python src/preprocess.py
python src/quality_check.py
python src/validate_automatic.py
python src/chunking.py
python src/embeddings.py
```

Le fichier `data/processed/document_validation.csv`
est fourni dans le dépôt afin de conserver les décisions
de validation documentaire du prototype initial.

Il ne doit pas être écrasé lors de la reconstruction.

### Paramètres du pipeline

| Paramètre | Valeur |
|---|---|
| Pages collectées | 34 |
| Pages indexées | 30 |
| Chunk size | 450 tokens |
| Overlap | 75 tokens |
| Nombre de chunks attendu | 53 |
| Modèle d'embeddings | intfloat/multilingual-e5-small |
| Dimension vectorielle | 384 |
| Normalisation | L2 |
| Index vectoriel | FAISS IndexFlatIP |
| Top-k | 3 |
| Fournisseur LLM | Groq |
| Modèle LLM | openai/gpt-oss-120b |

La reconstruction nécessite une connexion Internet pour
le téléchargement initial du modèle d'embeddings.

Les résultats attendus correspondent aux versions
documentaires et à l'environnement du prototype initial.
La reconstruction complète dans un environnement vierge reste à vérifier.

## 12. Exécution de l'application

```powershell
python -m streamlit run app.py --server.fileWatcherType none
```

Accéder à l'application :

http://localhost:8501

## 13. Reproduction des évaluations

### Évaluation de la recherche

```powershell
python src/evaluate_rag.py
```

### Évaluation de la génération

```powershell
python src/evaluate_generation.py
```

### Calcul des scores qualitatifs

Après vérification des réponses et adaptation des scores :

```powershell
python src/score_generation.py
```

Le script de notation contient les scores proposés pour les réponses du benchmark initial. Après une nouvelle génération, vérifier les réponses et adapter les scores dans le script avant de l’exécuter ; il ne constitue pas un évaluateur automatique.

### Visualisation des résultats

```powershell
python src/visualize_results.py
```

## 14. Exemples de questions

- Quelle est la cause de l'erreur COF ?
- Quelle est la différence entre FCF1 et FCF2 ?
- Quelle est la cause de l'erreur HDF ?
- Comment effacer le code d'erreur FCF1 ?
- Quelles sont les vérifications associées au code COF ?

## 15. Limites du système

- Taille limitée du corpus documentaire.
- Validation manuelle partielle des sources.
- Benchmark de petite taille et non indépendant.
- Notation qualitative préliminaire.
- Possibilité d'extrapolations du modèle de langage.
- Dépendance à une API distante.
- Variabilité des temps de réponse.
- Historique affiché mais non transmis au LLM.
- Absence de certification industrielle.
- Découpage par tokens pouvant couper certains mots aux frontières des passages.
- Absence de seuil indépendant de pertinence pour déclencher l’abstention.

## 16. Perspectives d'amélioration

- Extension du corpus à d'autres équipements industriels.
- Validation complète des documents par des experts.
- Construction d'un benchmark indépendant.
- Optimisation des coefficients de recherche hybride.
- Intégration d'un modèle de reranking.
- Amélioration de la fidélité documentaire.
- Intégration d'une mémoire conversationnelle.
- Évaluation automatique complémentaire.
- Déploiement sécurisé de l'application.

## 17. Avertissement de sécurité

MaintenanceRAG AI est un prototype académique.

Il ne remplace ni la documentation officielle du fabricant,
ni l'expertise d'un technicien qualifié.

Toute intervention industrielle doit respecter les
procédures de sécurité, de mise hors tension et de
consignation applicables.

Les réponses générées doivent être vérifiées avant
toute utilisation technique.

## 18. Auteur

**Oumayma Kammoun**

Cycle Ingénieur - Data Science & Intelligence Artificielle

École Polytechnique de Sousse

Année universitaire : 2026-2027

## 19. Références documentaires

- Documentation technique Schneider Electric ATV320.
- Manuel de référence NVE41296_05.
- Documentation FAISS.
- Documentation Sentence Transformers.
- Documentation Multilingual E5.
- Documentation Groq.
- Documentation Streamlit.

Les documents techniques restent la propriété
de leurs titulaires respectifs. Leur redistribution
doit respecter les conditions de licence applicables.

---

MaintenanceRAG AI | Version 2.0 | Academic Research Project
