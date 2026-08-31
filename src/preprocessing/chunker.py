class DocumentChunker:

    def __init__(
        self,
        chunk_size=1000,
        chunk_overlap=200
    ):

        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap


    def create_chunks(
        self,
        pages
    ):

        chunks = []

        chunk_id = 0

        for page in pages:

            text = page["text"]

            page_number = page["page_number"]

            start = 0

            while start < len(text):

                end = start + self.chunk_size

                chunk_text = text[start:end]

                chunks.append(
                    {
                        "chunk_id": chunk_id,
                        "page_number": page_number,
                        "source_document": "sample.pdf",
                        "text": chunk_text,
                        "char_count": len(chunk_text)
                    }
                )

                chunk_id += 1

                start += (
                    self.chunk_size
                    - self.chunk_overlap
                )

        return chunks
    def save_chunks(
            self,
            chunks,
            output_path
    ):

        with open(
        output_path,
        "w",
        encoding="utf-8"
        ) as file:

            json.dump(
            chunks,
            file,
            ensure_ascii=False,
            indent=4
        )


    def get_statistics(
    self,
    chunks
    ):

        total_chunks = len(chunks)

        avg_chunk_size = sum(
            chunk["char_count"]
            for chunk in chunks
        ) / total_chunks
 
        return {
            "total_chunks": total_chunks,
            "average_chunk_size": avg_chunk_size
        }

import json
from src.utils.file_utils import load_json

if __name__ == "__main__":

    pages = load_json(
        "data/processed/extracted_pages.json"
    )

    chunker = DocumentChunker()

    chunks = chunker.create_chunks(
        pages
    )

    chunker.save_chunks(
        chunks,
        "data/processed/chunks.json"
    )

    stats = chunker.get_statistics(
    chunks
)

    print("\nStatistics")

    print(stats)

    print(
        f"Total Chunks Created: {len(chunks)}"
    )

    print("\nFirst Chunk Preview:\n")

    print(chunks[0]["text"][:500])