
# Phase 9: Table Extraction and Understanding

## 1. Objective

Extend the document intelligence pipeline to extract, process, and retrieve structured information from tables in PDF documents.

This phase focuses on financial tables in the HDFC Bank Integrated Annual Report 2025–26.

## 2. Technology Used

- PyMuPDF
- pdfplumber
- Pandas
- SentenceTransformers
- FAISS
- NumPy
- Python

## 3. Table Extraction

Implementation:

`src/preprocessing/table_extractor.py`

The extraction pipeline identifies candidate tables from the PDF and filters them to retain valid tables.

### Extraction Statistics

| Metric | Result |
|---|---:|
| Total PDF pages | 629 |
| Candidate tables | 885 |
| Valid tables | 189 |
| Rejected candidates | 696 |

The extracted tables are saved for downstream processing.

## 4. Table Chunking

Implementation:

`src/preprocessing/table_chunker.py`

The extracted tables are converted into structured text chunks so they can be embedded and searched.

The financial highlights table was used for structured financial retrieval.

The resulting table chunk count was:

`280`

## 5. Table Embedding Generation

Implementation:

`src/embeddings/table_embedding_generator.py`

The project uses the same embedding model as the document retrieval pipeline:

`BAAI/bge-small-en-v1.5`

Embedding dimension:

`384`

Confirmed embedding output:

`(280, 384)`

Data type: `float32`

## 6. Table FAISS Index

Implementation:

`src/retrieval/build_table_index.py`

The table embeddings are stored in a separate FAISS index.

Configuration:

- Index type: `IndexFlatL2`
- Embedding dimension: `384`
- Number of vectors: `280`

The table index is saved at:

`data/processed/table_faiss_index.bin`

## 7. Integration with Document Retrieval

The retriever was extended to search both document chunks and financial table chunks.

This allows the system to retrieve:

- Relevant narrative information from document text.
- Structured financial information from extracted tables.

The generator was also extended to support structured financial answers.

## 8. Financial Question Answering

The system was tested using financial questions from the annual report.

Examples included:

- Net revenues.
- Net interest income.
- Profit after tax (PAT).
- Deposits.
- Return on equity (ROE).
- Earnings per share (EPS).
- Financial-year comparisons between FY 2024–25 and FY 2025–26.

A validated example:

**Question:** What were HDFC Bank's net revenues in FY 2025–26?

**Retrieved answer:** ₹1,91,218.60 crore.

**Source:** Page 234, table chunk `table_050`.

The EPS unit and the meaning of the `(H)1` notation were not independently verified, so they should not be treated as confirmed interpretations.

## 9. Combined Retrieval Statistics

After adding table retrieval, the project contained:

| Retrieval Source | Vectors |
|---|---:|
| Document chunks | 2,646 |
| Financial table chunks | 280 |
| Combined | 2,926 |

All vectors use a 384-dimensional embedding space.

## 10. Dependency Validation

The project dependencies were reviewed and consolidated.

The requirements file included:

- numpy
- pandas
- faiss-cpu
- sentence-transformers
- torch
- transformers
- accelerate
- pdfplumber
- PyMuPDF

The following validation command was run:

`python -m pip check`

Result: No broken requirements were reported.

## 11. Phase Outcome

The system can now extract financial tables, convert them into searchable text chunks, generate embeddings, and retrieve structured financial information through a dedicated FAISS index.

This phase extends the original document-based RAG pipeline with structured table retrieval.
