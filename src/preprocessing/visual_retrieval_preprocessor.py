
import json
from collections import defaultdict
from pathlib import Path

from src.utils.file_utils import load_json


class VisualRetrievalPreprocessor:

    def __init__(
        self,
        input_path="data/processed/images/visual_context.json",
        output_path="data/processed/images/visual_chunks.json"
    ):
        self.input_path = Path(input_path)
        self.output_path = Path(output_path)

        print("\nINITIALIZING VISUAL RETRIEVAL PREPROCESSOR")

        if not self.input_path.exists():
            raise FileNotFoundError(
                f"Visual context file not found: {self.input_path}"
            )

        print("Input:", self.input_path)
        print("Output:", self.output_path)

    def load_visual_context(self):
        data = load_json(self.input_path)

        if not isinstance(data, dict):
            raise ValueError(
                "Visual context must be a JSON dictionary."
            )

        visuals = data.get("visuals")

        if not isinstance(visuals, list):
            raise ValueError(
                "Visual context must contain a visuals list."
            )

        print("\nVISUAL CONTEXT LOADED")
        print("Original visual records:", len(visuals))

        return data

    @staticmethod
    def normalize_page_references(associated_pages):
        normalized_pages = []

        for page in associated_pages:
            page_number = page.get("page_number")

            if page_number is None:
                continue

            normalized_pages.append({
                "page_number": int(page_number),
                "page_text": str(
                    page.get("page_text", "")
                ).strip(),
                "candidate_category": page.get(
                    "candidate_category",
                    "unclassified"
                )
            })

        return normalized_pages

    @staticmethod
    def normalize_visual_asset(visual):
        return {
            "visual_id": visual.get("visual_id"),
            "visual_type": visual.get(
                "visual_type",
                "unknown"
            ),
            "extraction_method": visual.get(
                "extraction_method",
                "unknown"
            ),
            "image_path": visual.get("image_path"),
            "width": visual.get("width"),
            "height": visual.get("height"),
            "extension": visual.get("extension")
        }

    def group_visuals_by_page(self, visuals):
        page_groups = defaultdict(list)

        for visual in visuals:
            associated_pages = self.normalize_page_references(
                visual.get("associated_pages", [])
            )

            if not associated_pages:
                raise ValueError(
                    "Visual has no valid page references: "
                    f"{visual.get('visual_id')}"
                )

            for page in associated_pages:
                page_number = page["page_number"]

                page_groups[page_number].append({
                    "visual": visual,
                    "page": page
                })

        return page_groups

    def create_page_record(self, page_number, page_items, source_pdf):

        page_texts = []
        candidate_categories = []
        visual_assets = []
        visual_types = []

        for item in page_items:
            page = item["page"]
            visual = item["visual"]

            page_text = page["page_text"]

            if page_text and page_text not in page_texts:
                page_texts.append(page_text)

            category = page["candidate_category"]

            if category not in candidate_categories:
                candidate_categories.append(category)

            visual_type = visual.get(
                "visual_type",
                "unknown"
            )

            if visual_type not in visual_types:
                visual_types.append(visual_type)

            asset = self.normalize_visual_asset(visual)

            if not asset["visual_id"]:
                raise ValueError(
                    "Visual asset is missing visual_id."
                )

            visual_assets.append(asset)

        # Prefer a rendered page as the primary image.
        primary_asset = next(
            (
                asset for asset in visual_assets
                if asset["visual_type"] == "rendered_page"
            ),
            visual_assets[0]
        )

        # Build one searchable text record per page.
        text_parts = [
            f"Page number: {page_number}",
            f"Visual categories: {', '.join(candidate_categories)}",
            f"Visual types: {', '.join(visual_types)}"
        ]

        if page_texts:
            text_parts.append(
                "Page content:\n" + "\n".join(page_texts)
            )

        search_text = "\n".join(text_parts).strip()

        if not search_text:
            raise ValueError(
                f"Search text is empty for page {page_number}."
            )

        visual_id = f"visual_page_{page_number:04d}"

        return {
            "chunk_id": visual_id,
            "visual_id": visual_id,
            "source_type": "visual",
            "visual_type": "page_context",
            "visual_types": visual_types,
            "extraction_method": "page_grouped",
            "source_document": source_pdf,

            "page_number": page_number,
            "page_numbers": [page_number],

            "candidate_categories": candidate_categories,

            "image_path": primary_asset["image_path"],
            "width": primary_asset["width"],
            "height": primary_asset["height"],
            "extension": primary_asset["extension"],

            "visual_assets": visual_assets,
            "text": search_text,
            "search_text": search_text
        }

    def process_visuals(self, data):

        source_pdf = data.get(
            "source_pdf",
            "unknown.pdf"
        )

        visuals = data["visuals"]

        page_groups = self.group_visuals_by_page(visuals)

        visual_chunks = []

        for page_number in sorted(page_groups):
            page_record = self.create_page_record(
                page_number,
                page_groups[page_number],
                source_pdf
            )

            visual_chunks.append(page_record)

        return visual_chunks

    def save_visual_chunks(self, visual_chunks):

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
                visual_chunks,
                file,
                indent=4,
                ensure_ascii=False
            )

        print("\nVISUAL CHUNKS SAVED")
        print("Output:", self.output_path)
        print("Page-level records:", len(visual_chunks))

    def validate_visual_chunks(self, visual_chunks):

        if not visual_chunks:
            raise ValueError(
                "No page-level visual records were generated."
            )

        page_numbers = [
            chunk["page_number"]
            for chunk in visual_chunks
        ]

        if len(page_numbers) != len(set(page_numbers)):
            raise ValueError(
                "Duplicate page-level records detected."
            )

        required_fields = [
            "chunk_id",
            "visual_id",
            "source_type",
            "visual_type",
            "page_number",
            "page_numbers",
            "image_path",
            "visual_assets",
            "text",
            "search_text"
        ]

        for chunk in visual_chunks:

            for field in required_fields:
                if field not in chunk:
                    raise ValueError(
                        f"Missing field '{field}' in "
                        f"{chunk.get('visual_id')}"
                    )

            if chunk["source_type"] != "visual":
                raise ValueError(
                    "Invalid source_type."
                )

            if chunk["visual_type"] != "page_context":
                raise ValueError(
                    "Invalid visual_type."
                )

            if not chunk["text"].strip():
                raise ValueError(
                    f"Empty text for page {chunk['page_number']}."
                )

            if chunk["page_numbers"] != [
                chunk["page_number"]
            ]:
                raise ValueError(
                    "Page number mismatch."
                )

            if not chunk["visual_assets"]:
                raise ValueError(
                    f"No visual assets for page {chunk['page_number']}."
                )

        total_assets = sum(
            len(chunk["visual_assets"])
            for chunk in visual_chunks
        )

        print("\nVISUAL CHUNK VALIDATION PASSED")
        print("Unique page-level records:", len(visual_chunks))
        print("Preserved visual assets:", total_assets)

        print(
            "Pages with rendered images:",
            sum(
                1 for chunk in visual_chunks
                if "rendered_page" in chunk["visual_types"]
            )
        )

        print(
            "Pages with embedded images:",
            sum(
                1 for chunk in visual_chunks
                if "embedded_image" in chunk["visual_types"]
            )
        )

    def run(self):

        data = self.load_visual_context()

        visual_chunks = self.process_visuals(data)

        self.validate_visual_chunks(visual_chunks)

        self.save_visual_chunks(visual_chunks)

        print(
            "\nPAGE-LEVEL VISUAL PREPROCESSING COMPLETED"
        )

        return visual_chunks


if __name__ == "__main__":

    preprocessor = VisualRetrievalPreprocessor()

    visual_chunks = preprocessor.run()

    print("\nFIRST PAGE-LEVEL VISUAL RECORD")

    print(
        json.dumps(
            visual_chunks[0],
            indent=4,
            ensure_ascii=False
        )[:3000]
    )
