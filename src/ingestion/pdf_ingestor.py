import json
import pymupdf as fitz
from pathlib import Path


class PDFIngestor:
    def save_to_json(self, pages, output_path):
        with open(output_path, "w", encoding="utf-8") as file:
            json.dump(
            pages,
            file,
            ensure_ascii=False,
            indent=4
        )

    def __init__(self, pdf_path):
        self.pdf_path = pdf_path

    def extract_pages(self):

        document = fitz.open(self.pdf_path)

        pages = []

        for page_num in range(len(document)):

            page = document.load_page(page_num)

            text = page.get_text()

            pages.append(
                {
                    "page_number": page_num + 1,
                    "text": text,
                    "char_count": len(text)
                }
            )

        document.close()

        return pages


if __name__ == "__main__":

    pdf_path = "data/raw/sample.pdf"

    output_path = "data/processed/extracted_pages.json"

    ingestor = PDFIngestor(pdf_path)

    pages = ingestor.extract_pages()

    ingestor.save_to_json(
        pages,
        output_path
    )

    print(
        f"Successfully extracted {len(pages)} pages"
    )