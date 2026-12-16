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



## Phase 11: Multimodal Retrieval Integration

Integrated document text, financial tables, and visual page context into a unified RAG retrieval pipeline.

### Key Implementations

- Unified retrieval across three FAISS indexes.
- Page-level visual context preprocessing.
- Visual embeddings using BAAI/bge-small-en-v1.5.
- Combined document, table, and visual retrieval.
- Distance-based result ranking.
- RAG generator integration with Qwen2.5-0.5B-Instruct.
- Structured financial question answering.
- Evidence-grounded responses and visual interpretation safeguards.

### Retrieval Statistics

| Component | Vectors |
|---|---:|
| Document | 2,646 |
| Financial Tables | 280 |
| Visual Context | 223 |
| **Total** | **3,149** |

Embedding dimension: 384

### Validation

- Value creation and business growth query tested.
- FY 2025–26 net revenues retrieved correctly: ₹1,91,218.60 crore.
- Supporting PDF page and chunk references validated.

**Limitation:** Visual retrieval currently uses extracted page text and metadata. Actual image-pixel understanding is not yet implemented.

### Phase 12: Dataset Preparation and QLoRA Fine-Tuning
- Prepared financial table QA datasets (249 training, 28 validation examples).
- Selected Qwen2.5-1.5B-Instruct for GPU fine-tuning.
- Applied 4-bit NF4 quantization and LoRA/PEFT.
- Completed 5 epochs of QLoRA fine-tuning on Google Colab Tesla T4.
- Saved final and best-available LoRA adapters.
- Performed initial base-versus-fine-tuned model comparison.
- Broader held-out evaluation pending.

**Status:** Fine-tuning completed; broader evaluation pending.