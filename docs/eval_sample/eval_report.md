# Évaluation comparative (k=5)

| Métrique | fixed | hybrid | agentic | agentic_rerank |
|---|---|---|---|---|
| Precision@k | 0.4125 | 0.4625 | 0.4625 | 0.4625 |
| Recall@k | 0.8438 | 0.8594 | 0.9062 | 0.8906 |
| MRR | 0.7917 | 0.8281 | 0.8302 | 0.8906 |
| nDCG@k | 0.9033 | 0.9783 | 0.9832 | 0.9888 |
| Doc recall | 0.9115 | 0.9323 | 0.9479 | 0.9167 |
| Facet coverage | 0.9792 | 1.0 | 1.0 | 1.0 |
| Completeness | 0.75 | 0.75 | 0.7812 | 0.7812 |
| Citation accuracy | 1.0 | 1.0 | 1.0 | 1.0 |
| Hallucination rate | 0.0 | 0.0 | 0.0 | 0.0 |
| Faithfulness | 1.0 | 1.0 | 1.0 | 1.0 |
| Correct abstention | 0.75 | 0.75 | 1 | 1 |
| False abstention | 0 | 0 | 0 | 0 |
| LLM calls / q | 1.85 | 1.85 | 5 | 5 |
| Tokens / q | 245 | 248.4 | 740.35 | 751.65 |
| Searches / q | 1 | 1 | 3.9 | 3.9 |
| Latency (s) | 0.0012 | 0.0012 | 0.0042 | 0.0067 |

> Les métriques de génération sont calculées en mode hors-ligne (LLM extractif déterministe) : elles valident la mécanique du pipeline. Pour des résultats scientifiques, relancer avec un vrai LLM (`SLR_LLM_PROVIDER=anthropic`) et un corpus réel.
