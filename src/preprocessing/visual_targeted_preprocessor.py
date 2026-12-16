
import json
import re
from pathlib import Path


class VisualTargetedPreprocessor:

    def __init__(
        self,
        input_path="data/processed/images/visual_sections.json",
        output_path="data/processed/images/visual_targeted_chunks.json"
    ):

        self.input_path = Path(input_path)
        self.output_path = Path(output_path)

        self.target_phrases = {
            "value_creation_model": [
                "our value creation model",
                "value creation model"
            ],
            "core_values": [
                "core values"
            ]
        }

    @staticmethod
    def normalize_text(text):

        text = text.lower()
        text = re.sub(r"\s+", " ", text)

        return text.strip()

    def load_sections(self):

        if not self.input_path.exists():
            raise FileNotFoundError(self.input_path)

        with open(
            self.input_path,
            "r",
            encoding="utf-8"
        ) as file:

            sections = json.load(file)

        print("Visual sections loaded:", len(sections))

        return sections

    def extract_targeted_records(self, sections):

        targeted_records = []

        for section in sections:

            text = self.normalize_text(
                section.get("search_text", "")
            )

            matched_categories = []

            for category, phrases in self.target_phrases.items():

                if any(phrase in text for phrase in phrases):
                    matched_categories.append(category)

            if not matched_categories:
                continue

            record = {
                "chunk_id": section["chunk_id"] + "_targeted",
                "parent_chunk_id": section["chunk_id"],
                "source_type": "visual",
                "visual_type": "targeted_page_context",
                "source_document": section.get("source_document"),
                "page_number": section.get("page_number"),
                "image_path": section.get("image_path"),
                "visual_assets": section.get("visual_assets", []),
                "matched_categories": matched_categories,
                "text": section.get("text", ""),
                "search_text": (
                    "Page number: "
                    + str(section.get("page_number"))
                    + "\nTopics: "
                    + ", ".join(matched_categories)
                    + "\n"
                    + section.get("search_text", "")
                )
            }

            targeted_records.append(record)

        return targeted_records

    def validate_records(self, records):

        if not records:
            raise ValueError(
                "No targeted visual records were generated."
            )

        ids = [record["chunk_id"] for record in records]

        if len(ids) != len(set(ids)):
            raise ValueError("Duplicate targeted record IDs found.")

        for record in records:

            if not record["search_text"].strip():
                raise ValueError("Empty targeted search text found.")

            if record["page_number"] is None:
                raise ValueError("Missing page number.")

        print("\nTARGETED RECORD VALIDATION PASSED")
        print("Total targeted records:", len(records))

    def save_records(self, records):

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
                records,
                file,
                indent=4,
                ensure_ascii=False
            )

        print("\nTARGETED VISUAL RECORDS SAVED")
        print("Output:", self.output_path)

    def run(self):

        print("\nINITIALIZING TARGETED VISUAL PREPROCESSOR")

        sections = self.load_sections()

        records = self.extract_targeted_records(sections)

        self.validate_records(records)

        self.save_records(records)

        print("\nTARGETED VISUAL PREPROCESSING COMPLETED")

        for record in records:

            print(
                record["chunk_id"],
                "| Page:",
                record["page_number"],
                "| Categories:",
                record["matched_categories"]
            )


if __name__ == "__main__":

    preprocessor = VisualTargetedPreprocessor()
    preprocessor.run()
