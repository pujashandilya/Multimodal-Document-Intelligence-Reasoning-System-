
# Phase 8: Evidence and Citation System

## 1. Objective

Improve the reliability and traceability of generated answers by preserving source references and extracting supporting evidence from retrieved document chunks.

This phase adds an evidence and citation layer to the RAG pipeline.

## 2. Implementation

The evidence and citation functionality is implemented in:

`src/retrieval/citation.py`

It contains two components:

- `CitationFormatter`
- `EvidenceFormatter`

## 3. CitationFormatter

The `CitationFormatter` class provides a method to format source information from retrieved results.

Method:

`format_sources(results)`

For each retrieved result, it extracts:

- `page_number`
- `chunk_id`

This allows the generated answer to be associated with its original document sources.

## 4. EvidenceFormatter

The `EvidenceFormatter` class extracts supporting text from retrieved results.

Method:

`extract_evidence(results, max_chars=250)`

For each result, it extracts:

- `page_number`
- Evidence text

The evidence text is limited to 250 characters by default.

This provides concise supporting excerpts from the retrieved document chunks.

## 5. Integration with RAG

The evidence and citation layer supports the RAG pipeline by providing source metadata and relevant text excerpts.

The workflow is:

1. Retrieve relevant document chunks.
2. Extract source page numbers and chunk IDs.
3. Extract supporting evidence snippets.
4. Associate the retrieved evidence with the generated answer.
5. Present source information to improve answer traceability.

## 6. Why This Matters

A RAG system should not only generate an answer; it should also help users identify the document content supporting that answer.

The citation and evidence components provide a foundation for:

- Source traceability.
- Evidence-based responses.
- Easier answer verification.
- More transparent document question answering.

## 7. Phase Outcome

The project now has dedicated components for formatting source references and extracting evidence from retrieved document chunks.

This improves the traceability of document-grounded responses and prepares the pipeline for structured financial and multimodal retrieval in later phases.
