# Multimodal Document Intelligence & Reasoning System

An end-to-end document intelligence system designed to process complex PDF documents and generate evidence-backed answers using Retrieval-Augmented Generation (RAG).

The system progressively integrates text, tables, and visual information to support document-level understanding and reasoning.

## Features

- PDF ingestion and text extraction
- Intelligent document chunking
- Semantic embeddings using Sentence Transformers
- FAISS-based vector indexing
- Semantic document retrieval
- LLM-powered question answering using Qwen
- Evidence-backed responses with citations
- Financial table extraction and structured table retrieval
- Embedded image extraction from PDFs
- PDF page rendering for visual inspection
- Visual metadata generation
- Rule-based visual candidate classification

## Technology Stack

- **Language:** Python
- **PDF Processing:** PyMuPDF, pdfplumber
- **Data Processing:** NumPy, Pandas
- **Embeddings:** Sentence Transformers (BAAI/bge-small-en-v1.5)
- **Vector Database:** FAISS
- **Deep Learning:** PyTorch
- **LLM:** Qwen2.5 Instruct
- **Model Framework:** Hugging Face Transformers
- **Version Control:** Git and GitHub

## Project Architecture

```text
Multimodal-Document-Intelligence-Reasoning-System/
│
├── app/
├── configs/
├── data/
│   ├── raw/
│   └── processed/
│
├── docs/
├── notebooks/
│
├── src/
│   ├── ingestion/
│   ├── preprocessing/
│   ├── embeddings/
│   ├── retrieval/
│   ├── generation/
│   └── utils/
│
├── tests/
│
├── requirements.txt
├── README.md
└── .gitignore