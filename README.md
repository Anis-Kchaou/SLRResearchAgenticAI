# SLRResearchAI — assistant agentique RAG pour la revue systématique de littérature

Le système **ne se contente pas de récupérer des documents** : il analyse les informations manquantes, adapte sa
stratégie de recherche, vérifie les preuves et **s'abstient** lorsque les sources sont insuffisantes
(« Information insuffisante dans le corpus. Je ne peux pas fournir une réponse fiable. »).

Ce dépôt implémente le cahier des charges du PDF (`architecture.pdf`) et le diagramme d'architecture
(Orchestrateur → Planner → Search → Screening → Ingestion → Index hybride → Retrieval hybride → Self-RAG/CRAG →
Extraction → Synthèse → Vérificateur → Rapport final). Voir [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md).

## Démarrage rapide (Ollama local)

```bash
python -m venv .venv
source .venv/bin/activate          # Windows PowerShell : .venv\Scripts\Activate.ps1
pip install -e .                   # noyau : numpy + pypdf + python-dotenv + pydantic
ollama pull llama3.1:8b             # seulement si le modèle n'apparaît pas dans `ollama list`
ollama list                        # vérifier que llama3.1:8b est installé
python -m slr.cli ingest --sample  # indexe 8 articles SYNTHÉTIQUES de démonstration
python -m slr.cli ask "How do transformers compare with convolutional networks in accuracy and training cost?"
python -m slr.cli ask "Quel est le coût énergétique de l'entraînement des réseaux convolutifs ?" --mode agentic
python -m slr.cli review "image classification with CNN vs transformer models"
python -m slr.cli eval             # compare RAG fixe / hybride / agentique / agentique+reranking
python -m unittest discover -s tests -t .      # ou : pip install -e ".[dev]" && pytest
```

> `ingest --sample` écrit dans `data/slr.db` (SQLite). Vos propres PDF : `python -m slr.cli ingest mes_pdfs/ --bib refs.bib`.
> Pendant `ask` et `review`, le CLI affiche les étapes, les outils réellement appelés (LLM/modèle, recherche, retrieval, reranker) et leurs résultats. La page Recherche de Streamlit affiche ces détails en direct, en local comme via l'API (SSE).
> Ollama (`llama3.1:8b`) est le fournisseur par défaut. Le fichier `.env` est chargé automatiquement ; créez-le depuis `.env.example` si nécessaire. Pour revenir aux heuristiques hors-ligne, définissez `SLR_LLM_PROVIDER=offline`.
> Le délai LLM par défaut est de 120 s pour laisser le temps au modèle local de répondre ; changez `SLR_LLM_TIMEOUT_S` dans `.env` si nécessaire. Les tâches demandant une sortie structurée utilisent le mode JSON d'Ollama.

### API et interface

```bash
pip install -e ".[api,ui]"
uvicorn slr.api.main:app --reload                 # http://localhost:8000/docs
streamlit run slr/ui/streamlit_app.py             # Accueil/import, Recherche, Corpus
# UI branchée sur l'API : SLR_API_URL=http://localhost:8000 (PowerShell : $env:SLR_API_URL="http://localhost:8000")
```

### Autres fournisseurs LLM et vrais embeddings

```bash
pip install -e ".[llm,ml]"
export SLR_LLM_PROVIDER=anthropic ANTHROPIC_API_KEY=...        # ou openai / OPENAI_API_KEY
export SLR_EMBEDDER=sentence-transformers SLR_RERANKER=cross-encoder SLR_ONLINE_SEARCH=1
```

Pour utiliser un autre modèle Ollama, téléchargez-le (par exemple `ollama pull qwen3:8b`), puis configurez le projet avant de lancer l'API ou l'interface :

```powershell
$env:SLR_LLM_PROVIDER="ollama"
$env:SLR_LLM_MODEL="qwen3:8b"
$env:SLR_OLLAMA_BASE_URL="http://localhost:11434"
```

Le nom du modèle doit correspondre à un modèle installé dans Ollama. Si l'API SLR tourne dans Docker,
remplacez `localhost` par une adresse joignable depuis le conteneur (par exemple `host.docker.internal`).

## Fonctionnalités (cahier des charges du PDF)

| § PDF | Fonctionnalité | Où |
|---|---|---|
| 1 | Import PDF, BibTeX, CSV, DOI/URL, plusieurs fichiers ; chunks avec `paper_id, title, authors, year, page, section, text, doi` | `slr/ingestion/` |
| 2A | Recherche hybride `0.4 × lexical + 0.6 × sémantique` (+ variante RRF) | `retrieval/fusion.py`, `hybrid.py` |
| 2B | Reranking top-20 → top-5 | `retrieval/reranker.py` |
| 2C | Filtres : année, auteur, méthode, domaine, type d'étude, source, qualité | `index/hybrid_index.py` (`Filters`) |
| 2D | Multi-requêtes : reformulations, synonymes, traduction FR→EN, recherche parallèle, fusion | `retrieval/multiquery.py` |
| 3 | Agents spécialisés : planner, search, evidence verifier, synthesizer, critic (via CRAG + vérificateur) | `slr/agents/` |
| 4 | Synthèse : tableau comparatif, méthodes, datasets, métriques, avantages/limites, contradictions, tendances, lacunes, recommandations — toujours citée | `agents/report.py` |
| 5 | Benchmark (20 questions FR/EN, 3 difficultés, questions sans réponse) ; Precision@k, Recall@k, MRR, nDCG, couverture de facettes, citations, hallucinations, faithfulness, complétude, abstention, coût | `slr/evaluation/`, `data/benchmark/` |
| 6 | Interface simplifiée : accueil/import, recherche, consultation du corpus (pages avancées conservées séparément) | `slr/ui/` |
| 7 | Sécurité : secrets hors Git, validation PDF, taille max, PDF corrompus, timeouts, erreurs API, anti-injection, séparation instructions/documents, abstention | `slr/security.py`, `slr/llm.py` |
| 8 | Architecture Streamlit → FastAPI → orchestration → ingestion/retrieval → vecteurs → LLM+vérificateur → SQLite | `slr/service.py`, `slr/api/` |
| 9 | Tests : import PDF, chunking, hybride, citations, hallucinations, documents vides, sans réponse, budget, reproductibilité, bout en bout | `tests/` |

## Techniques et outils (résumé)

* **BM25 Okapi** (index inversé maison) pour les mots exacts ; **embeddings denses** pour le sens (repli hors-ligne : hashing trick ; production : `sentence-transformers` multilingue) ; stockage vectoriel **NumPy exact** ou **FAISS** (`IndexFlatIP`).
* **Fusion** : pondérée (min-max) et **Reciprocal Rank Fusion** `Σ 1/(k+rang)`.
* **Reranking** : cross-scorer lexical IDF (repli) ou **cross-encoder**.
* **Self-RAG / CRAG** : grade de pertinence par chunk → *correct / ambigu / incorrect* → retrieval ciblé sur les **facettes manquantes** → sinon **abstention**.
* **Vérification d'ancrage** : chunk existe, page exacte, nombres présents, couverture lexicale ; les claims non fondés sont retirés.
* **Orchestration** : graphe d'états avec état partagé, routage conditionnel, **budget** ; `to_langgraph()` pour LangGraph.
* **Contrat des RQ** : chaque question de recherche est validée par Pydantic ; son identifiant suit le format `RQ.1`, `RQ.2`, etc. (regex `^RQ\.[1-9]\d*$`).
* **Sécurité** : anti-injection, anti-SSRF, validation de fichiers, timeouts, repli sur heuristique si le LLM échoue.
* **Outils** : Python, NumPy, pypdf, SQLite, FastAPI, Streamlit, (FAISS, sentence-transformers, LangGraph, Anthropic/OpenAI en option), unittest/pytest, Docker, GitHub Actions.

## Résultats d'exemple (corpus synthétique, mode hors-ligne)

Voir `docs/eval_sample/eval_report.md`. Sur 20 questions : l'agentique atteint 100 % d'abstention correcte (4 questions hors corpus)
contre 75 % pour le RAG fixe/hybride, pour environ 2,7× plus d'appels LLM et 3,9× plus de recherches.

## Limites — à lire avant de présenter les chiffres

* Le corpus de démonstration est **fictif** (8 faux articles). Les chiffres ne prouvent rien scientifiquement.
* En mode `offline`, le « LLM » est une heuristique **extractive** : hallucination 0 % et faithfulness 100 % sont donc **triviales**.
  Les métriques de génération ne deviennent informatives qu'avec un vrai LLM (`SLR_LLM_PROVIDER=anthropic|openai`).
* Les seuils (`relevance_threshold`, etc.) et le mini-thésaurus de domaine ont été **ajustés sur ce petit benchmark** : recalibrez-les sur votre corpus réel et un benchmark plus large (50 questions, annotations humaines).
* Le hashing embedder n'est pas un encodeur sémantique ; le glossaire FR→EN est minimal. Utilisez un modèle multilingue.
* La recherche en ligne ingère les **résumés** (pas le texte intégral) ; le téléchargement automatique des PDF open-access n'est pas implémenté.
* `to_langgraph()`, les clients OpenAlex/Crossref/Semantic Scholar réels, l'API FastAPI et l'UI Streamlit n'ont pas pu être exécutés dans l'environnement de génération (pas de réseau / paquets) ; les parseurs de réponses sont testés avec des fausses réponses.
