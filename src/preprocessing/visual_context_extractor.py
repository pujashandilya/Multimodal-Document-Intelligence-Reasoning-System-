
import json
from pathlib import Path

import pymupdf


class PDFVisualContextExtractor:
    """
    Associate extracted visual metadata with surrounding
    PDF page text and generate candidate visual categories.
    """

    # ==================================================
    # 1. INITIALIZATION
    # ==================================================

    def __init__(
        self,
        pdf_path,
        metadata_path="data/processed/images/visual_metadata.json",
        output_path="data/processed/images/visual_context.json"
    ):

        self.pdf_path = Path(pdf_path)
        self.metadata_path = Path(metadata_path)
        self.output_path = Path(output_path)

        if not self.pdf_path.is_file():
            raise FileNotFoundError(
                f"PDF file not found: {self.pdf_path}"
            )

        if not self.metadata_path.is_file():
            raise FileNotFoundError(
                f"Visual metadata not found: {self.metadata_path}"
            )

    # ==================================================
    # 2. LOAD VISUAL METADATA
    # ==================================================

    def load_visual_metadata(self):

        with open(
            self.metadata_path,
            "r",
            encoding="utf-8"
        ) as file:

            metadata = json.load(file)

        if "visuals" not in metadata:
            raise ValueError(
                "Invalid metadata: 'visuals' field missing."
            )

        return metadata

    # ==================================================
    # 3. EXTRACT PAGE TEXT
    # ==================================================

    def extract_page_text(self, page_numbers):

        page_texts = {}

        with pymupdf.open(self.pdf_path) as doc:

            for page_number in sorted(set(page_numbers)):

                if (
                    not isinstance(page_number, int)
                    or isinstance(page_number, bool)
                    or page_number < 1
                    or page_number > len(doc)
                ):

                    print(
                        f"Warning: Invalid page number: "
                        f"{page_number}"
                    )
                    continue

                page = doc[page_number - 1]

                text = page.get_text("text").strip()

                page_texts[page_number] = text

        return page_texts

    # ==================================================
    # 4. CANDIDATE VISUAL CLASSIFICATION
    # ==================================================

    
    @staticmethod
    def classify_visual(visual, page_text):

        text = page_text.lower()

        if visual["visual_type"] == "embedded_image":
            return "embedded_image_unclassified"

        infographic_keywords = [
            "inputs",
            "outcomes",
            "value creation model",
            "our value creation model",
            "capitals",
            "risks & sdgs",
            "strategic pillars"
        ]

        table_keywords = [
            "10 year financial highlights",
            "financial highlights",
            "particulars",
            "total assets",
            "total liabilities",
            "financial year",
            "preceding financial years",
            "(` crore)",
            "(₹ crore)"
        ]

        chart_keywords = [
            "bar chart",
            "line chart",
            "pie chart",
            "area chart",
            "scatter plot",
            "histogram",
            "graph",
            "chart legend",
            "x-axis",
            "y-axis"
        ]

        if any(
            keyword in text
            for keyword in infographic_keywords
        ):
            return "infographic_candidate"

        if any(
            keyword in text
            for keyword in table_keywords
        ):
            return "table_candidate"

        if any(
            keyword in text
            for keyword in chart_keywords
        ):
            return "chart_candidate"

        return "general_visual"


    # ==================================================
    # 5. BUILD VISUAL CONTEXT
    # ==================================================

    def build_visual_context(self, metadata):

        visuals = metadata["visuals"]

        all_page_numbers = []

        for visual in visuals:

            all_page_numbers.extend(
                visual.get("page_numbers", [])
            )

        page_texts = self.extract_page_text(
            all_page_numbers
        )

        visual_contexts = []

        for visual in visuals:

            page_numbers = visual.get(
                "page_numbers",
                []
            )

            associated_pages = []

            for page_number in page_numbers:

                page_text = page_texts.get(
                    page_number,
                    ""
                )

                associated_pages.append({
                    "page_number": page_number,
                    "page_text": page_text,
                    "candidate_category": (
                        self.classify_visual(
                            visual,
                            page_text
                        )
                    )
                })

            visual_contexts.append({

                "visual_id": visual["visual_id"],

                "visual_type": visual["visual_type"],

                "extraction_method": (
                    visual["extraction_method"]
                ),

                "image_path": visual["image_path"],

                "width": visual["width"],

                "height": visual["height"],

                "extension": visual["extension"],

                "associated_pages": associated_pages

            })

        return {
            "source_pdf": metadata["source_pdf"],
            "total_visuals": len(visual_contexts),
            "visuals": visual_contexts
        }

    # ==================================================
    # 6. SAVE VISUAL CONTEXT
    # ==================================================

    def save_visual_context(self, visual_context):

        self.output_path.parent.mkdir(
            parents=True,
            exist_ok=True
        )

        with open(
            self.output_path,
            "w",
            encoding="utf-8"
        ) as file:

            json.dump(
                visual_context,
                file,
                indent=4,
                ensure_ascii=False
            )

        print("\nVisual context saved successfully.")
        print("Output:", self.output_path)

    # ==================================================
    # 7. VALIDATE VISUAL CONTEXT
    # ==================================================

    @staticmethod
    def validate_visual_context(visual_context):

        visuals = visual_context["visuals"]

        missing_page_references = 0
        empty_page_texts = 0

        for visual in visuals:

            for page in visual["associated_pages"]:

                if not page["page_number"]:
                    missing_page_references += 1

                if not page["page_text"]:
                    empty_page_texts += 1

        report = {
            "valid": (
                len(visuals) == visual_context["total_visuals"]
                and missing_page_references == 0
            ),
            "total_visuals": len(visuals),
            "missing_page_references": missing_page_references,
            "empty_page_texts": empty_page_texts
        }

        return report


# ==================================================
# 8. STANDALONE EXECUTION
# ==================================================

if __name__ == "__main__":

    extractor = PDFVisualContextExtractor(
        pdf_path="data/raw/sample.pdf"
    )

    metadata = extractor.load_visual_metadata()

    visual_context = extractor.build_visual_context(
        metadata
    )

    extractor.save_visual_context(
        visual_context
    )

    report = extractor.validate_visual_context(
        visual_context
    )

    print("\n========== VISUAL CONTEXT REPORT ==========")

    print(
        "Total visuals:",
        report["total_visuals"]
    )

    print(
        "Missing page references:",
        report["missing_page_references"]
    )

    print(
        "Pages with empty text:",
        report["empty_page_texts"]
    )

    print(
        "Validation status:",
        report["valid"]
    )
