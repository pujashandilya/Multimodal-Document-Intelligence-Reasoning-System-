
# Phase 4: Embedding Generation

## 1. Objective

Convert document text chunks into numerical vector representations using a sentence-transformer embedding model.

These embeddings capture semantic information from the document and enable similarity-based retrieval.

## 2. Embedding Model

The project uses:

`BAAI/bge-small-en-v1.5`

Embedding dimension:

`384`

The same embedding model is used across document, financial table, and visual page-context retrieval.

## 3. Implementation

The embedding generation component is implemented in:

`src/embeddings/embedding_generator.py`

The implementation:

1. Loads the BGE-small embedding model.
2. Takes document chunks as input.
3. Extracts the text from each chunk.
4. Generates vector embeddings using SentenceTransformer.
5. Converts the generated embeddings into NumPy arrays.
6. Saves the embeddings for downstream indexing.

## 4. Embedding Representation

Each document chunk is represented by a 384-dimensional vector.

The resulting embeddings are numerical representations used for semantic similarity search.

## 5. Output

The embedding generation stage produces NumPy embedding arrays.

These arrays are consumed by the FAISS vector indexing pipeline in Phase 5.

## 6. Integration with Later Phases

The BGE embedding model is also used for:

- Financial table embeddings.
- Visual page-context embeddings.
- Query embedding generation.
- Unified multimodal retrieval.

Using the same embedding model maintains a consistent vector dimension across the three retrieval indexes.

## 7. Validation

The embedding model was subsequently validated during later project phases.

Confirmed embedding outputs:

| Data Type | Embedding Shape |
|---|---|
| Financial table chunks | (280, 384) |
| Visual page contexts | (223, 384) |

The visual embedding output was validated as float32.

The document index contains 2,646 vectors with a dimension of 384.

## 8. Phase Outcome

The embedding generation stage establishes the semantic representation layer of the project.

Document text can now be represented as vectors and used for similarity-based retrieval through FAISS.

## 9. Documentation Limitations

The original document embedding output filename and initial generation statistics are not confirmed in the available project history.

The confirmed model and embedding dimensions are documented without inventing additional configuration details.
