
import json
from pathlib import Path

from src.utils.file_utils import load_json


class TableChunker:
    """
    Convert extracted financial tables into
    retrieval-ready text chunks.
    """

    def __init__(
        self,
        input_path="data/processed/financial_highlights_page234.json",
        output_path="data/processed/table_chunks.json"
    ):

        self.input_path = Path(input_path)
        self.output_path = Path(output_path)

    # --------------------------------------------------
    # 1. LOAD FINANCIAL TABLE
    # --------------------------------------------------

    def load_financial_table(self):

        if not self.input_path.is_file():
            raise FileNotFoundError(
                f"Financial table not found: {self.input_path}"
            )

        data = load_json(self.input_path)

        if not isinstance(data, dict):
            raise ValueError(
                "Financial table must contain a JSON object."
            )

        return data

    # --------------------------------------------------
    # 2. CREATE TABLE CHUNKS
    # --------------------------------------------------

    def create_chunks(self, data):

        chunks = []

        financial_years = data["financial_years"]

        for row in data["rows"]:

            metric = row["metric"]
            values = row["values"]

            for year in financial_years:

                value = values.get(year)

                if value is None or not str(value).strip():
                    continue

                chunk_id = f"table_{len(chunks) + 1:03d}"

                text = (
                    f"HDFC Bank {metric} "
                    f"in financial year {year} "
                    f"was {value} {data['unit']}."
                )

                chunks.append({

                    "chunk_id": chunk_id,

                    "source_type": "financial_table",

                    "table_id": data["table_id"],

                    "metric": metric,

                    "year": year,

                    "value": value,

                    "unit": data["unit"],

                    "source_document": data["source_document"],

                    "page_number": data["pdf_page"],

                    "printed_pages": data.get(
                        "printed_pages", []
                    ),

                    "text": text

                })

        return chunks

    # --------------------------------------------------
    # 3. SAVE TABLE CHUNKS
    # --------------------------------------------------

    def save_chunks(self, chunks):

        self.output_path.parent.mkdir(
            parents=True,
            exist_ok=True
        )

        with self.output_path.open(
            "w",
            encoding="utf-8"
        ) as file:

            json.dump(
                chunks,
                file,
                ensure_ascii=False,
                indent=2
            )

    # --------------------------------------------------
    # 4. DISPLAY SUMMARY
    # --------------------------------------------------

    @staticmethod
    def display_summary(chunks):

        print("\n" + "=" * 60)

        print("FINANCIAL TABLE CHUNKING SUMMARY")

        print("=" * 60)

        print("Total table chunks:", len(chunks))

        print(
            "Unique metrics:",
            len(set(chunk["metric"] for chunk in chunks))
        )

        print(
            "Financial years:",
            len(set(chunk["year"] for chunk in chunks))
        )

        print("\nSample chunk:")

        if chunks:
            print(json.dumps(
                chunks[0],
                ensure_ascii=False,
                indent=2
            ))

    # --------------------------------------------------
    # 5. EXECUTION PIPELINE
    # --------------------------------------------------

    def run(self):

        print("\nLOADING FINANCIAL TABLE...")

        data = self.load_financial_table()

        print("Creating retrieval-ready table chunks...")

        chunks = self.create_chunks(data)

        if not chunks:
            raise ValueError(
                "No table chunks were generated."
            )

        self.save_chunks(chunks)

        self.display_summary(chunks)

        print("\nOutput file:", self.output_path)

        print("\nTABLE CHUNKING COMPLETED SUCCESSFULLY.")


# --------------------------------------------------
# MAIN EXECUTION
# --------------------------------------------------

if __name__ == "__main__":

    chunker = TableChunker()

    chunker.run()
