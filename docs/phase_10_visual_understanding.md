
# Phase 10: Chart and Image Understanding

## 1. Objective

The objective of Phase 10 is to extend the existing document-processing pipeline to handle visual content present in PDF documents.

This phase focuses on:

- Inspecting PDF pages for embedded images and vector graphics.
- Extracting unique embedded images.
- Rendering selected PDF pages into high-resolution images.
- Recording visual metadata.
- Extracting associated page text.
- Assigning rule-based visual candidate categories.

This phase establishes the visual-processing foundation for multimodal retrieval in Phase 11.

## 2. Dataset

**Source document:** HDFC Bank Integrated Annual Report 2025–26

- Total PDF pages: 629
- Pages containing embedded images: 223
- Pages containing vector drawings: 627
- Total embedded image instances: 764
- Unique embedded images extracted: 577

Vector drawings are PDF graphical elements. They may represent table borders, decorative shapes, or other graphics and should not automatically be interpreted as charts.

## 3. Technology Used

- Python
- PyMuPDF
- pdfplumber
- JSON
- pathlib

No additional dependencies were introduced specifically for Phase 10.

## 4. Implementation

### Step 10.1: PDF Visual Inspection

Inspected PDF pages to understand the visual content and identify representative pages for testing.

Selected pages:

| Page | Content |
|---|---|
| 58 | Value creation infographic |
| 234 | Ten-year financial highlights table |
| 300 | CSR disclosure tables |

The inspection also established that vector drawing counts alone are insufficient for identifying charts.

### Step 10.2: Visual Content Detection

Used PyMuPDF to inspect:

- Embedded image references.
- Image-containing pages.
- Vector drawing counts.
- Text blocks.

The inspection results helped identify representative pages and understand the document's visual structure.

### Step 10.3: Image Extraction and Page Rendering

Implemented:

`src/preprocessing/visual_extractor.py`

The `PDFVisualExtractor` class supports:

1. Extracting unique embedded images using PyMuPDF image XREFs.
2. Tracking the PDF pages associated with each image.
3. Rendering selected PDF pages at 150 DPI.
4. Saving visual metadata in JSON format.

Output directories:

```text
data/processed/images/
│
├── embedded/
│   └── Extracted embedded images
│
├── rendered_pages/
│   ├── page_0058.png
│   ├── page_0234.png
│   └── page_0300.png
│
└── visual_metadata.json
```

Results:

- Unique embedded images extracted: 577
- Selected pages rendered: 3
- Rendering resolution: 150 DPI

### Step 10.4: Visual Metadata Extraction

Metadata is stored in:

`data/processed/images/visual_metadata.json`

The metadata includes:

- `visual_id`
- `visual_type`
- `extraction_method`
- `page_numbers`
- `image_path`
- `filename`
- `extension`
- `width`
- `height`

Additional fields include the image XREF for embedded images and DPI for rendered pages.

Validation confirmed 580 visual metadata records:

- 577 embedded image records.
- 3 rendered page records.
- 0 missing image files.

### Step 10.5: Visual Context Preparation

Implemented:

`src/preprocessing/visual_context_extractor.py`

The `PDFVisualContextExtractor` class:

1. Loads visual metadata.
2. Extracts text from the PDF pages associated with each visual.
3. Assigns candidate categories using predefined keyword rules.
4. Stores the resulting visual context in JSON format.

Output:

`data/processed/images/visual_context.json`

Candidate categories include:

- `infographic_candidate`
- `table_candidate`
- `chart_candidate`
- `embedded_image_unclassified`

Classification rules prioritize infographic and table keywords. Chart classification uses more specific terms such as bar chart, line chart, pie chart, graph, chart legend, x-axis, and y-axis.

Representative validation results:

| PDF Page | Expected Classification |
|---|---|
| 58 | infographic_candidate |
| 234 | table_candidate |
| 300 | table_candidate |

These labels are rule-based candidates derived from associated page text. They are not the result of a visual recognition model.

### Step 10.6: Validation and Testing

Implemented:

`tests/test_visual_pipeline.py`

The validation script checks:

- Source PDF availability and page count.
- Visual metadata file availability.
- Total visual record count.
- Embedded image count and file existence.
- Rendered page count and page numbers.
- Metadata integrity and dimensions.
- Valid page references.
- Visual context record count.
- Non-empty extracted page text.
- Expected candidate classifications for selected pages.

Validation command:

```powershell
python -m py_compile tests/test_visual_pipeline.py
python tests/test_visual_pipeline.py
```

**Validation result: PASSED**

Expected results:

```text
========== PHASE 10 VALIDATION ==========

Source PDF pages: 629
Visual metadata records: 580
Embedded images: 577
Missing embedded files: 0
Rendered pages: 3
Rendered page numbers: [58, 234, 300]

Visual metadata integrity: PASSED
Visual context records: 580
Empty page texts: 0

Page 58 classification: infographic_candidate - PASSED
Page 234 classification: table_candidate - PASSED
Page 300 classification: table_candidate - PASSED

========== VALIDATION SUCCESSFUL ==========
```

## 5. Current Pipeline

```text
Source PDF
    |
    v
PDF Visual Inspection
    |
    v
Embedded Image Detection
    |
    v
Unique Image Extraction
    |
    v
Selected Page Rendering
    |
    v
Visual Metadata Generation
    |
    v
Associated Page Text Extraction
    |
    v
Rule-Based Candidate Classification
    |
    v
visual_context.json
    |
    v
Validation
```

## 6. Current Limitations

Phase 10 establishes visual extraction and context preparation. It does not yet provide complete visual understanding.

Current limitations:

1. No automated chart recognition model.
2. No numerical chart data extraction.
3. No visual question answering.
4. No OCR-based interpretation of image-only chart labels.
5. No chart-region segmentation or bounding-box extraction.
6. Candidate classification relies on associated page text and predefined keywords.
7. Embedded images are currently assigned the `embedded_image_unclassified` category.
8. Page-level context does not guarantee that every embedded image has been individually interpreted.

These limitations are intentional and will guide subsequent development.

## 7. Phase 10 Deliverables

| Deliverable | Status |
|---|---|
| PDF visual inspection | Completed |
| Visual content detection | Completed |
| Embedded image extraction | Completed |
| Selected page rendering | Completed |
| Visual metadata generation | Completed |
| Visual context preparation | Completed |
| Candidate classification | Completed |
| Automated validation | Passed |
| Technical documentation | Prepared |

## 8. Next Phase

**Phase 11: Multimodal Retrieval Integration**

The next phase will focus on integrating visual information with the existing document and table retrieval pipeline.

The objective is to move toward a unified retrieval system that can work with textual, tabular, and visual document information.
