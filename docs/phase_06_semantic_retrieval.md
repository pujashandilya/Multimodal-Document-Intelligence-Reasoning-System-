
# Phase 6: Semantic Retrieval

## 1. Objective

Implement semantic search over document chunks using query embeddings and the FAISS vector index.

The goal is to retrieve relevant document content based on meaning rather than relying only on exact keyword matching.

## 2. Technology Used

- SentenceTransformers
- `BAAI/bge-small-en-v1.5`
- FAISS
- NumPy
- Python

## 3. Implementation

The retrieval component is implemented in:

`src/retrieval/retriever.py`

The original retrieval pipeline performs the following operations:

1. Accepts a user query.
2. Converts the query into a 384-dimensional embedding using BGE-small.
3. Searches the document FAISS index using L2 distance.
4. Retrieves the nearest document vectors.
5. Maps the retrieved vector results to their corresponding document chunks.
6. Returns relevant text and source metadata for downstream processing.

## 4. Retrieval Process

The semantic retrieval workflow:

1. User submits a natural-language query.
2. The query embedding model generates its vector representation.
3. FAISS searches the document index.
4. The nearest matching chunks are retrieved.
5. Retrieved chunks are passed to the RAG pipeline.

## 5. Retrieval Metric

The project uses `IndexFlatL2`, which performs exact nearest-neighbour search using squared L2 distance.

Lower L2 distance indicates a closer vector match.

## 6. Retrieved Information

The retrieval results preserve information required by later stages, including:

- Retrieved text.
- Page number.
- Chunk ID.
- Similarity distance.

This metadata supports evidence presentation and source citations in the RAG pipeline.

## 7. Expansion in Later Phases

The original document-only retriever was extended in later phases to support:

- Document retrieval.
- Financial table retrieval.
- Visual page-context retrieval.

The unified retrieval implementation supports separate searches and combines the results into a ranked set of candidates.

These multimodal retrieval capabilities were added later and are documented in Phase 11.

## 8. Phase Outcome

The project can retrieve relevant document chunks using natural-language queries and semantic similarity.

This retrieval layer provides the context required for Retrieval-Augmented Generation (RAG).
