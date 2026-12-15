
# Phase 3: Document Chunking

## 1. Objective

Convert the page-level text extracted from PDF documents into smaller, manageable text chunks.

Chunking prepares the extracted document content for embedding generation, semantic search, and retrieval-augmented generation (RAG).

## 2. Input

The chunking pipeline uses the extracted PDF content generated in Phase 2.

Input file:

`data/processed/extracted_pages.json`

Source document:

HDFC Bank Integrated Annual Report 2025–26.

## 3. Implementation

The document chunking pipeline was implemented as part of the preprocessing stage.

The implementation is responsible for:

1. Loading extracted page-level text.
2. Processing the document content.
3. Splitting the content into smaller text chunks.
4. Maintaining the association between chunks and their source PDF pages.
5. Preparing chunk records for embedding generation.

## 4. Chunk Metadata

The document chunks are used downstream with metadata that includes:

- Chunk ID
- Source document
- PDF page number
- Extracted text
- Source type

This metadata helps preserve document traceability during retrieval and answer generation.

## 5. Output

The chunking stage prepares document chunks for the embedding pipeline.

These chunks are subsequently embedded and indexed using the BGE embedding model and FAISS vector database.

## 6. Integration with Later Phases

Document chunks are used in:

- Phase 4: Embedding generation.
- Phase 5: FAISS vector indexing.
- Phase 6: Semantic retrieval.
- Phase 7: RAG and LLM integration.
- Phase 8: Evidence and citation generation.
- Phase 11: Unified multimodal retrieval.

## 7. Phase Outcome

The document chunking stage establishes the intermediate representation between PDF text extraction and vector-based semantic retrieval.

It enables the project to process long documents as smaller retrievable text units.

## 8. Documentation Limitations

The exact chunk size, overlap configuration, splitting algorithm, and initial chunk count are not confirmed in the available project history.

These implementation details are intentionally not specified here rather than being guessed.
