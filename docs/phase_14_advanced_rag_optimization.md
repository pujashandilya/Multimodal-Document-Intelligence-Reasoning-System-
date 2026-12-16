
# Phase 14: Advanced RAG Optimization and Reranking

## 1. Objective

The objective of Phase 14 was to improve retrieval relevance by introducing a Cross-Encoder reranking mechanism into the existing multimodal RAG pipeline.

The existing FAISS retrieval system was retained. A Cross-Encoder was added as a second-stage ranking component for general queries.

## 2. Existing Retrieval Architecture

The retrieval system contains five FAISS indexes:

| Retrieval index | Vectors |
|---|---:|
| Document index | 2,646 |
| Financial table index | 280 |
| Original visual index | 223 |
| Visual section index | 445 |
| Targeted visual index | 3 |
| Total | 3,597 |

All indexes use 384-dimensional embeddings generated using:

`BAAI/bge-small-en-v1.5`

## 3. Cross-Encoder Reranker

Model:

`cross-encoder/ms-marco-MiniLM-L-6-v2`

Implementation:

`src/retrieval/reranker.py`

The Cross-Encoder evaluates query-document pairs jointly and generates relevance scores.

Unlike bi-encoder retrieval, which independently embeds queries and documents, the Cross-Encoder processes each query-document pair together.

The reranker:

1. Receives the user query and retrieved candidates.
2. Constructs query-document pairs.
3. Includes structured financial metadata for financial table records.
4. Generates relevance scores.
5. Sorts candidates by descending relevance score.
6. Returns the final top-k results.

The model runs on CPU for local development.

## 4. Retrieval Pipeline Optimization

The retrieval candidate pool was increased from the original top 5 per channel to at least 20 candidates per channel.

The updated pipeline:

1. Generates the query embedding.
2. Searches document, financial table and visual indexes.
3. Combines the retrieved candidates.
4. Removes duplicate records.
5. Applies Cross-Encoder reranking for general queries.
6. Returns the final top 5 results.

## 5. Visual Retrieval Priority

During initial evaluation, unrestricted Cross-Encoder reranking reduced the unified retrieval hit rate from 100% to 85.71%.

The value creation model query (EVAL004) lost its correct page 58 result after global reranking.

To address this, the retrieval pipeline was modified to preserve the existing visual retrieval ordering for visual page-retrieval queries.

General queries continue to use Cross-Encoder reranking.

This selective strategy restored the original benchmark retrieval performance.

## 6. Evaluation and Benchmarking

The existing seven-question evaluation dataset was used to compare baseline FAISS retrieval against the updated retrieval pipeline.

### Baseline vs. Reranked Retrieval

| Metric | Baseline | Updated pipeline |
|---|---:|---:|
| Unified Hit Rate@5 | 100% | 100% |
| Questions retrieved correctly | 7/7 | 7/7 |

Change in unified question hits: 0.

### Independent Source Recall

- Retrieved expected sources: 6
- Total expected sources: 7
- Independent source Recall@5: 85.71%

### Visual Retrieval Evaluation

| Visual retrieval channel | Hit rate |
|---|---:|
| Original page index | 66.67% |
| Visual section index | 66.67% |
| Targeted visual index | 33.33% |
| Combined visual union | 100% |

### Category-wise Results

| Category | Baseline | Updated pipeline |
|---|---:|---:|
| Numerical financial | 2/2 | 2/2 |
| Financial comparison | 1/1 | 1/1 |
| Visual page retrieval | 2/2 | 2/2 |
| Document factual | 1/1 | 1/1 |
| CSR disclosure | 1/1 | 1/1 |

## 7. Evaluation Observations

- The Cross-Encoder was successfully integrated.
- The reranker preserves 100% unified Hit Rate@5 on the seven-question benchmark.
- Visual retrieval priority was retained to prevent regression.
- Independent source Recall@5 remains 85.71%.
- The benchmark does not establish universal retrieval accuracy.
- Equal baseline and updated hit rates do not demonstrate an improvement in ranking quality.

## 8. Files Created or Modified

Created:

- `src/retrieval/reranker.py`
- `docs/phase_14_advanced_rag_optimization.md`

Modified:

- `src/retrieval/retriever.py`
- `src/evaluation/run_retrieval_evaluation.py`

Evaluation output:

- `data/evaluation/retrieval_evaluation_results.json`

## 9. Limitations

1. Evaluation uses only seven benchmark questions.
2. The Cross-Encoder runs on CPU.
3. Visual page-retrieval queries preserve the existing retrieval ordering rather than undergoing global Cross-Encoder reranking.
4. The 100% unified Hit Rate@5 should not be interpreted as 100% general retrieval accuracy.
5. Further evaluation with a larger benchmark is needed to establish ranking improvements.

## 10. Phase 14 Conclusion

Phase 14 successfully integrated a Cross-Encoder reranking component into the existing multimodal RAG pipeline.

The updated selective reranking strategy retained the baseline unified retrieval performance of 100% Hit Rate@5 across the seven-question benchmark while preserving visual retrieval priority.

The retrieval system is ready to proceed to Phase 15, subject to committing and pushing the Phase 14 changes.
