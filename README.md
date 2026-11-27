# Reproduction — LLM + ML + MCDM pour la modération de contenu

Projet du module **Outils d'aide à la décision** (EMI, Génie Modélisation et Informatique Scientifique, 2026-2027),
encadré par Pr. Youssef Lamrani. Réalisé par Hafsa Kaddouri, Marwa Ouchker et Hafssa Rhers.

Article reproduit : N. Fuentes *et al.* (2026), *When Large Language Models and Machine Learning Meet Multi-Criteria Decision Making: Fully Integrated Approach for Social Media Moderation*, Computers, Materials & Continua 86(1). doi:10.32604/cmc.2025.068104

## Application en ligne

**Assistant de modération :** https://VOTRE-LIEN.streamlit.app

Un modérateur soumet une publication ; le LLM la note sur les 9 catégories, le *k*-means la rattache à l'un des 8 profils de l'article, et TODIM classe les 8 actions de modération pour ce profil.

- **Exemple de la base** : choisir une des 502 publications de l'article (notes de GPT-4). Fonctionne sans LLM.
- **Coller un post** : le texte est noté par gpt-oss-120b via l'API Groq.

## Pipeline

| Phase | Étape | Méthode | Notebook | Code |
|---|---|---|---|---|
| I | 1. Types de contenu sensible (52 posts) | LLM — Box 1 | `01_phase1_step1_types` | `src/phase1_llm.py` |
| I | 2. Catégories (9) | LLM — Box 2 | `02_phase1_step2_categories` | `src/phase1_llm.py` |
| I | 3. Scores des 502 posts | LLM — Box 3 | `03_phase1_step3_scoring` | `src/phase1_scoring.py` |
| II | 4. Clusters (k = 8) | k-means + Davies-Bouldin | `04_phase2_kmeans` | `src/phase2_clustering.py` |
| III | 5–9. Action de modération par cluster | TODIM | `05_phase3_todim` | `src/phase3_todim.py` |
| III | 10. Comparaison | TOPSIS, PROMETHEE II, ELECTRE II, Spearman | `06_comparative_analysis` | `src/mcdm_baselines.py` |

## Organisation

```
app/               application Streamlit (+ requirements.txt de l'application)
data/raw/          données de l'article (supplementary materials), NE PAS MODIFIER
data/processed/    nos données générées (étapes 1 et 2)
prompts/           prompts Box 1 à 7 de l'article
notebooks/         un notebook par étape (Colab)
src/               le code réutilisable (les notebooks et l'application l'importent)
outputs/llm_cache/ réponses du LLM sauvegardées (évite de relancer)
outputs/           figures et tableaux de résultats
tests/             48 tests (TODIM et méthodes de comparaison vs calculs des auteurs)
report/            article original + rapport
```

## Données de l'article (data/raw)

| Fichier | Contenu |
|---|---|
| `table_S1_posts_52.xlsx` | 52 posts (étape 1) |
| `table_S2_types_227.xlsx` | 227 types de contenu sensible |
| `table_S3_scores_502.xlsx` | 502 posts × 9 scores |
| `calculation_mcdm.xlsx` | clusters, poids, matrices des experts, calculs TODIM/ELECTRE/PROMETHEE, classements |
| `rapidminer_kmeans.rmp` | paramètres k-means (k=8, 10 runs, Euclidienne, 100 itér., pas de normalisation, seed 5000) |

Points d'attention repérés dans S3 : scores > 1 (posts 7 et 296 : 9, 3, 7 ; 2) et 4 posts en double avec des scores différents.

## Lancer l'application en local

```bash
pip install -r app/requirements.txt
# Clé Groq (mode « Coller un post ») : variable d'environnement, jamais dans le code
export GROQ_API_KEY="gsk_..."            # PowerShell : $env:GROQ_API_KEY="gsk_..."
streamlit run app/streamlit_app.py       # depuis la racine du projet
```

## Lancer les notebooks sur Colab

1. Mettre ce dossier dans `Mon Drive/llm-mcdm-moderation`.
2. Ouvrir `notebooks/00_setup_colab_ollama.ipynb`, choisir le GPU T4, tout exécuter.
3. Ouvrir le notebook de l'étape voulue. Les variantes Groq lisent la clé `GROQ_API_KEY` dans les secrets de Colab.
4. Tests : `pytest -q tests`.
