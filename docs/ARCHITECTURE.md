# Architecture

## 1. Du diagramme au code

| Bloc du diagramme | Module | Technique |
|---|---|---|
| Orchestrateur (état partagé, routage, budget) | `slr/orchestration/{pipeline,graph,state,budget}.py` | graphe d'états (MiniGraph, adaptateur LangGraph `to_langgraph()`), routage conditionnel, budget d'appels/recherches/tokens |
| Planner (Sujet → RQ, PICO) | `slr/agents/planner.py` | décomposition en questions de recherche, extraction PICO, détection de facettes |
| Search (ReAct : OpenAlex, Crossref, S2) | `slr/agents/search.py` | boucle Thought→Action→Observation, clients HTTP bornés, repli sur sources indisponibles |
| Screening (règles + LLM + dédup) | `slr/agents/screening.py` | règles d'inclusion/exclusion, jugement de pertinence, dédoublonnage DOI + similarité de titre |
| Ingestion (parsing, chunking) | `slr/ingestion/*` | pypdf, nettoyage (dé-césure, en-têtes), sections, chunks par phrases avec chevauchement |
| Index hybride (FAISS + BM25 + SQLite) | `slr/index/*` | BM25 maison, vecteurs NumPy/FAISS, métadonnées SQLite |
| Retrieval hybride (RRF + reranker) | `slr/retrieval/*` | fusion pondérée 0.4/0.6, RRF, multi-requêtes parallèle, filtres, reranking |
| Self-RAG / CRAG | `slr/agents/selfrag.py` | grade de pertinence, statut correct/ambigu/incorrect, retrieval ciblé sur facettes manquantes |
| Extraction (preuves + citations) | `slr/agents/extraction.py` | phrases verbatim, fiches d'étude (méthode, dataset, résultat, limites) |
| Synthèse (réponse par RQ) | `slr/agents/synthesis.py` | citations `[titre, page N, chunk ID]`, contenu documentaire encadré par `<document>` |
| Vérificateur (ancrage des claims) | `slr/agents/verifier.py` | contrôles déterministes : chunk, page, nombres, couverture lexicale |
| Rapport final (RQ + citations) | `slr/agents/report.py` | tableau comparatif, tendances, lacunes, recommandations, flux de screening |

## 2. Pile technique (couche « recommandée » du PDF)

```
Streamlit (slr/ui)  ->  FastAPI (slr/api)  ->  SLRService (slr/service.py)
                                                   |-- IngestionPipeline  |-- HybridRetriever
                                                   |-- HybridIndex (BM25 + vecteurs) + SQLite
                                                   `-- SLRPipeline (agents) + LLMGateway + EvidenceVerifier
```

## 3. Flux d'une question (mode `agentic_rerank`)

```mermaid
flowchart TD
  Q[Question] --> P[Planner: facettes, langue]
  P --> R1[Multi-requêtes x4 -> hybride -> RRF -> top-20]
  R1 --> RR[Reranker -> top-5]
  RR --> G{Self-RAG / CRAG}
  G -- correct --> E[Extraction]
  G -- ambigu / facette manquante --> R2[Retrieval ciblé, 1 tour max]
  R2 --> RR
  G -- incorrect après rattrapage --> A[Abstention]
  E --> S[Synthèse citée]
  S --> V[Vérificateur]
  V -- claims non fondés retirés --> F[Rapport final]
  V -- plus aucun claim --> A
  A --> F
```

## 4. Modes comparés

| Mode | Retrieval | Planner | Multi-requêtes | Reranker | Self-RAG/CRAG | Vérificateur | Abstention |
|---|---|---|---|---|---|---|---|
| `fixed` | sémantique top-5 | non | non | non | non | non | non |
| `hybrid` | pondéré 0.4/0.6 | non | non | non | non | non | non |
| `agentic` | hybride + RRF | oui | oui | non | oui | oui | oui |
| `agentic_rerank` | hybride + RRF | oui | oui | oui | oui | oui | oui |

## 5. Garde-fous

* Budget par question (`max_llm_calls`, `max_searches`, `max_tokens`) : `BudgetExceeded` est intercepté, le rapport est marqué « résultat partiel ».
* Le LLM n'a jamais le dernier mot : le vérificateur est déterministe et retire les affirmations non fondées.
* Les erreurs LLM (timeout, JSON invalide) retombent sur l'heuristique déterministe ; elles sont journalisées dans `LLMGateway.errors`.
* Anti-injection : phrases suspectes retirées à l'ingestion + contenu encadré `<document>` + consigne système dédiée.
* Anti-SSRF : refus des schémas non http(s) et des adresses privées/locales ; taille et timeout bornés.
