
# Phase 2: PDF Ingestion Pipeline

## 1. Objective

Implement the PDF ingestion pipeline to load PDF documents and extract their page-level text for downstream processing.

This phase establishes the document input layer of the Multimodal Document Intelligence & Reasoning System.

## 2. Technology Used

| Component | Purpose |
|---|---|
| Python | Pipeline implementation |
| PyMuPDF | PDF processing and page extraction |
| pathlib | File and directory path handling |
| JSON | Storage of extracted page content |

## 3. Source Document

The pipeline was tested using:

**HDFC Bank Integrated Annual Report 2025–26**

Source file:

`data/raw/sample.pdf`

Document length: 629 pages.

## 4. Implementation

The PDF ingestion module was implemented in:

`src/ingestion/pdf_ingestor.py`

The pipeline performs the following operations:

1. Loads the source PDF.
2. Reads the document page by page.
3. Extracts text from individual pages.
4. Associates extracted text with its PDF page number.
5. Stores the extracted page-level content in JSON format.

## 5. Output

Extracted document data is stored at:

`data/processed/extracted_pages.json`

The processed output is used by subsequent document chunking and retrieval stages.

## 6. Validation Results

The PDF ingestion pipeline was executed successfully on the HDFC Bank annual report.

| Validation | Result |
|---|---|
| Source PDF | HDFC Bank Annual Report 2025–26 |
| Total PDF pages | 629 |
| Page-level extraction | Executed |
| Extracted output | extracted_pages.json |
| Output location | data/processed/ |

The pipeline was also executed again during Phase 9 validation to confirm that PDF ingestion continued to work after later project changes.

## 7. Implementation Considerations

- Page-level extraction preserves the association between extracted text and its original PDF page.
- The extracted JSON acts as an intermediate input for downstream processing.
- The original PDF is retained separately from processed output.

## 8. Phase Outcome

The PDF ingestion pipeline was implemented and validated on a 629-page annual report.

The project now has a reusable document ingestion layer for subsequent chunking, embedding generation, indexing, and retrieval.

## 9. Limitations

This phase focuses on PDF text extraction.

Advanced table extraction, visual asset extraction, OCR, and image understanding are handled in later project phases.
