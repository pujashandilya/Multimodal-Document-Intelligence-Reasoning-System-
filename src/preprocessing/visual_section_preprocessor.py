
import json
from pathlib import Path

from sentence_transformers import SentenceTransformer


class VisualSectionPreprocessor:

    def __init__(
        self,
        input_path="data/processed/images/visual_chunks.json",
        output_path="data/processed/images/visual_sections.json",
        model_name="BAAI/bge-small-en-v1.5",
        section_tokens=350,
        overlap_tokens=50
    ):
        self.input_path = Path(input_path)
        self.output_path = Path(output_path)

        self.model = SentenceTransformer(model_name)
        self.tokenizer = self.model.tokenizer

        self.max_sequence_length = self.model.max_seq_length

        self.section_tokens = section_tokens
        self.overlap_tokens = overlap_tokens

        if section_tokens + 40 > self.max_sequence_length:
            raise ValueError(
                "Section size is too large for the model."
            )

        if overlap_tokens >= section_tokens:
            raise ValueError(
                "Overlap must be smaller than section size."
            )

        print("\nINITIALIZING VISUAL SECTION PREPROCESSOR")
        print("Model:", model_name)
        print("Maximum sequence length:", self.max_sequence_length)
        print("Section tokens:", section_tokens)
        print("Overlap tokens:", overlap_tokens)

    def load_visual_chunks(self):

        if not self.input_path.exists():
            raise FileNotFoundError(self.input_path)

        with open(
            self.input_path,
            "r",
            encoding="utf-8"
        ) as file:
            chunks = json.load(file)

        if not isinstance(chunks, list) or not chunks:
            raise ValueError("Visual chunks must be a non-empty list.")

        print("\nVISUAL PAGE RECORDS LOADED:", len(chunks))

        return chunks

    def split_into_token_sections(self, text):

        token_ids = self.tokenizer.encode(
            text,
            add_special_tokens=False
        )

        sections = []

        start = 0

        while start < len(token_ids):

            end = min(
                start + self.section_tokens,
                len(token_ids)
            )

            section_ids = token_ids[start:end]

            section_text = self.tokenizer.decode(
                section_ids,
                skip_special_tokens=True,
                clean_up_tokenization_spaces=True
            )

            if section_text.strip():
                sections.append(section_text.strip())

            if end == len(token_ids):
                break

            start = end - self.overlap_tokens

        return sections

    def create_section_records(self, visual_chunks):

        section_records = []

        for page in visual_chunks:

            original_text = page.get("search_text", "")

            if not original_text.strip():
                raise ValueError(
                    f"Empty search text on page {page['page_number']}"
                )

            sections = self.split_into_token_sections(
                original_text
            )

            total_sections = len(sections)

            for index, section_text in enumerate(
                sections,
                start=1
            ):

                metadata = (
                    f"Page number: {page['page_number']}\n"
                    f"Visual categories: "
                    f"{', '.join(page.get('candidate_categories', []))}\n"
                    f"Visual types: "
                    f"{', '.join(page.get('visual_types', []))}\n"
                    f"Section: {index}/{total_sections}\n"
                )

                searchable_text = (
                    metadata + "\n" + section_text
                ).strip()

                section_record = dict(page)

                section_record.update({
                    "chunk_id": (
                        f"{page['visual_id']}"
                        f"_section_{index:03d}"
                    ),
                    "parent_chunk_id": page["chunk_id"],
                    "section_index": index,
                    "section_count": total_sections,
                    "text": searchable_text,
                    "search_text": searchable_text
                })

                section_records.append(section_record)

        return section_records

    def validate_sections(self, sections, original_chunks):

        if not sections:
            raise ValueError("No visual sections generated.")

        page_numbers = {
            chunk["page_number"]
            for chunk in original_chunks
        }

        section_pages = {
            section["page_number"]
            for section in sections
        }

        if page_numbers != section_pages:
            raise ValueError(
                "Some original pages are missing from sections."
            )

        ids = [
            section["chunk_id"]
            for section in sections
        ]

        if len(ids) != len(set(ids)):
            raise ValueError("Duplicate section IDs detected.")

        for section in sections:

            if not section["search_text"].strip():
                raise ValueError(
                    f"Empty section: {section['chunk_id']}"
                )

        print("\nSECTION VALIDATION PASSED")
        print("Original pages:", len(page_numbers))
        print("Generated sections:", len(sections))

    def save_sections(self, sections):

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
                sections,
                file,
                indent=4,
                ensure_ascii=False
            )

        print("\nVISUAL SECTIONS SAVED")
        print("Output:", self.output_path)

    def run(self):

        visual_chunks = self.load_visual_chunks()

        sections = self.create_section_records(
            visual_chunks
        )

        self.validate_sections(
            sections,
            visual_chunks
        )

        self.save_sections(sections)

        print("\nVISUAL SECTION PREPROCESSING COMPLETED")

        return sections


if __name__ == "__main__":

    preprocessor = VisualSectionPreprocessor()
    sections = preprocessor.run()

    print("\nFIRST SECTION:")
    print(
        json.dumps(
            sections[0],
            indent=4,
            ensure_ascii=False
        )[:2000]
    )
