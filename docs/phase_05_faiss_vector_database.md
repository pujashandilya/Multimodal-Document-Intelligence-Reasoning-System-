
# Phase 5: FAISS Vector Database

## 1. Objective

Store document embeddings in a vector index to enable efficient similarity-based retrieval.

The project uses FAISS (Facebook AI Similarity Search) to index and search high-dimensional vectors.

## 2. Technology Used

- FAISS
- NumPy
- BGE-small embeddings (`BAAI/bge-small-en-v1.5`)

Embedding dimension: `384`

## 3. Implementation

The vector store implementation is located in:

`src/retrieval/vector_store.py`

This component provides the functionality to:

1. Create a FAISS vector index.
2. Add document embeddings to the index.
3. Search the index using query embeddings.
4. Retrieve the most similar vectors.

## 4. Index Configuration

The project uses:

`faiss.IndexFlatL2`

This index performs exact nearest-neighbour search using squared L2 distance.

The document index contains:

| Property | Value |
|---|---:|
| Index type | IndexFlatL2 |
| Embedding dimension | 384 |
| Document vectors | 2,646 |

## 5. Saved Index

The document FAISS index is stored at:

`data/processed/faiss_index.bin`

This index is loaded by the retrieval component in later phases.

## 6. Integration with the RAG Pipeline

The FAISS index connects the embedding generation stage with semantic retrieval.

The retrieval process follows these steps:

1. Convert the user query into a BGE embedding.
2. Search the FAISS index using the query vector.
3. Retrieve the nearest document vectors.
4. Map retrieved results back to their corresponding document chunks.
5. Pass the retrieved context to the RAG pipeline.

## 7. Expansion in Later Phases

The original document index was later extended with separate indexes for:

- Financial table chunks: 280 vectors.
- Visual page-context records: 223 vectors.

The three indexes use the same 384-dimensional embedding space.

The combined retrieval system contains 3,149 vectors.

These additional indexes were implemented in Phases 9 and 11; they are not part of the original Phase 5 implementation.

## 8. Phase Outcome

The document embeddings are stored in a searchable FAISS index.

This provides the vector search foundation required for semantic retrieval and the RAG pipeline.
