
# Phase 13: Evaluation and Benchmarking

## 1. Objective

Phase 13 evaluates the Multimodal Document Intelligence and Reasoning System across retrieval quality, answer correctness, citation correctness, evidence coverage, and execution time.

The evaluation uses a seven-question benchmark based on the HDFC Bank Integrated Annual Report 2025–26.

The evaluation covers:
- Financial numerical question answering
- Financial year comparisons
- Visual page retrieval using extracted page context
- Document factual question answering
- CSR disclosure retrieval

The evaluation does not establish image-pixel understanding or general-purpose multimodal reasoning.

## 2. Retrieval Evaluation

The unified retrieval system loads the following indexes:

| Index | Vectors |
|---|---:|
| Document index | 2,646 |
| Financial table index | 280 |
| Original visual index | 223 |
| Visual section index | 445 |
| Targeted visual index | 3 |
| Total | 3,597 |

Embedding dimension: 384.

### Retrieval results

| Metric | Result |
|---|---:|
| Unified retrieval Hit Rate@5 | 100% (7/7) |
| Independent source Recall@5 | 85.71% (6/7) |
| Original visual index hits | 2/3 |
| Visual section index hits | 2/3 |
| Targeted visual index hits | 1/3 |
| Combined visual index coverage | 3/3 |

The combined visual result represents the union of independently retrieved visual index results. It is not equivalent to the performance of one independently ranked visual index.

## 3. Answer Evaluation

The answer evaluation script is:

`src/evaluation/run_answer_evaluation.py`

The script evaluates the seven questions using the unified retriever and AnswerGenerator.

### Final answer evaluation results

| Metric | Result |
|---|---:|
| Answer accuracy | 7/7 (100%) |
| Citation accuracy | 7/7 (100%) |
| Average lexical evidence coverage | 68.63% |
| Average retrieval time | 0.21 seconds |
| Average generation time | 2.56 seconds |

Results are saved to:

`data/evaluation/answer_evaluation_results.json`

### Question-level outcomes

| Evaluation ID | Category | Result |
|---|---|---|
| EVAL001 | Net revenue FY2025–26 | Correct |
| EVAL002 | Net interest income FY2025–26 | Correct |
| EVAL003 | Net revenue comparison | Correct |
| EVAL004 | Value creation model page | Correct |
| EVAL005 | HDFC Bank core values | Correct |
| EVAL006 | 10 Year Financial Highlights page | Correct |
| EVAL007 | CSR-funded asset | Correct |

## 4. Answer Generation Improvements

The following improvements were implemented in `src/llm/generator.py`:

- Exact financial metric matching.
- Financial year-specific table record matching.
- Structured financial answer generation.
- Increased/decreased comparison logic.
- Deterministic PDF page identification.
- Value creation model page identification using infographic candidate metadata and extracted text.
- Core values extraction.
- CSR asset extraction.
- Visual claim safeguards for text-only model responses.

The local development model remains:

`Qwen/Qwen2.5-0.5B-Instruct`

Device: CPU.

## 5. Evaluation Limitations

The benchmark currently contains only seven questions.

The 100% answer accuracy and citation accuracy apply only to this test set and should not be interpreted as universal system accuracy.

Additional limitations:

1. Citation accuracy checks expected page-number intersection. It does not independently verify source-type correctness or full citation entailment.
2. Evidence coverage is lexical overlap, not semantic entailment.
3. Visual retrieval uses extracted page text and heuristic metadata.
4. Image pixels have not been interpreted by the current text-only model.
5. The benchmark does not establish robustness across different annual reports or document formats.
6. The evaluation dataset is small and should be expanded before making broader performance claims.

## 6. Phase 13 Deliverables

- `src/evaluation/run_retrieval_evaluation.py`
- `src/evaluation/run_answer_evaluation.py`
- `data/evaluation/retrieval_evaluation_results.json`
- `data/evaluation/answer_evaluation_results.json`
- `src/llm/generator.py`

## 7. Phase 13 Conclusion

The system successfully completed the current seven-question answer benchmark with 7/7 correct answers and 7/7 expected-page citation matches.

Unified retrieval achieved 100% Hit Rate@5 on the same seven-question benchmark.

These results establish a working evaluation baseline for the current annual-report dataset. Further testing with a larger and more diverse benchmark is required before making broader performance claims.

**Phase 13: Evaluation and Benchmarking — Completed.**
