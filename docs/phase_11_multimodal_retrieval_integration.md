
# Phase 11: Multimodal Retrieval Integration

## 1. Objective

Integrate document text, structured financial tables, and visual page context into a unified retrieval-augmented generation (RAG) pipeline.

The objective is to retrieve relevant evidence from multiple sources and provide grounded answers with supporting document references.

## 2. Architecture

The unified retrieval pipeline consists of three independent FAISS indexes:

| Evidence Type | Embedding Model | Vectors |
|---|---|---:|
| Document chunks | BAAI/bge-small-en-v1.5 | 2,646 |
| Financial table chunks | BAAI/bge-small-en-v1.5 | 280 |
| Visual page contexts | BAAI/bge-small-en-v1.5 | 223 |
| **Total** | | **3,149** |

Embedding dimension: 384

Distance metric: L2

Index type: FAISS IndexFlatL2

## 3. Visual Retrieval Preprocessing

Implemented:

- Page-level grouping of visual records.
- Preservation of associated image metadata.
- Selection of rendered page images as primary assets when available.
- Preparation of searchable visual page context.
- Removal of duplicate page-level search text.

Validation results:

- 223 page-level visual records.
- 223 unique pages.
- 620 preserved page-to-asset associations.
- Zero missing primary image files.
- Zero missing associated asset files.
- Zero duplicate search texts.

## 4. Visual Embeddings and Indexing

Generated visual embeddings using:

`BAAI/bge-small-en-v1.5`

Embedding output:

- Shape: (223, 384)
- Data type: float32

Created a separate FAISS visual index containing 223 vectors.

## 5. Unified Retriever

Updated `src/retrieval/retriever.py` to support:

- Document retrieval.
- Financial table retrieval.
- Visual context retrieval.
- Combined retrieval across all three indexes.
- Distance-based ranking of retrieved results.

Total indexed vectors: 3,149.

## 6. RAG Integration

Updated `src/llm/generator.py` to support:

- Document evidence formatting.
- Financial table evidence formatting.
- Visual page-context formatting.
- Structured financial question answering.
- Qwen-based document question answering.
- Visual evidence limitations and output safeguards.

Local language model:

`Qwen/Qwen2.5-0.5B-Instruct`

Inference device: CPU

The generator uses deterministic financial table answering when an exact metric and financial year can be matched.

## 7. End-to-End Validation

### Test 1: Value creation strategy

Question:

"What does HDFC Bank's annual report say about its value creation strategy and business growth?"

Result:

- Document, financial table and visual records retrieved.
- Five combined results returned.
- Text-based answer generated.
- Visual evidence limitation included in the response.

Note: The current model does not inspect image pixels. Visual retrieval provides page-level text and metadata, not actual image understanding.

### Test 2: Financial metric retrieval

Question:

"What was HDFC Bank's net revenues in financial year 2025-26?"

Result:

- Metric: Net revenues
- Financial year: FY 2025-26
- Reported value: ₹1,91,218.60 crore
- PDF page: 234
- Chunk ID: table_050

The structured financial answering pipeline returned the expected value and source reference.

## 8. Current Limitations

- Visual retrieval is based on extracted page text and metadata.
- Actual image understanding is not implemented.
- Chart numerical extraction and image-based visual question answering remain future improvements.
- The current local model is a small CPU-compatible model.
- Some generated narrative claims require further evidence-level verification.

## 9. Phase Outcome

Phase 11 establishes a unified retrieval architecture integrating:

1. Document text.
2. Structured financial tables.
3. Visual page context.

The system can retrieve and combine evidence from all three sources and generate document-grounded answers.

The next phase will focus on dataset preparation, model selection, GPU inference and optional LoRA fine-tuning.
