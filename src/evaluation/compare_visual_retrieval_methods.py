
import json
from pathlib import Path

import faiss
import numpy as np
from sentence_transformers import SentenceTransformer


BASE = Path("data/processed/images")

MODEL_NAME = "BAAI/bge-small-en-v1.5"

INDEX_CONFIGS = {
    "Original page index": (
        BASE / "visual_faiss_index.bin",
        BASE / "visual_chunks.json"
    ),
    "Section index": (
        BASE / "visual_section_faiss_index.bin",
        BASE / "visual_sections.json"
    ),
    "Targeted index": (
        BASE / "visual_targeted_faiss_index.bin",
        BASE / "visual_targeted_chunks.json"
    )
}

QUERIES = [
    "Which PDF page contains HDFC Bank value creation model?",
    "What are the core values listed in HDFC Bank value creation model?"
]


def load_json(path):

    with open(path, "r", encoding="utf-8") as file:
        return json.load(file)


def main():

    print("\nLOADING EMBEDDING MODEL")

    model = SentenceTransformer(MODEL_NAME)

    indexes = {}

    print("\nLOADING RETRIEVAL INDEXES")

    for name, (index_path, chunks_path) in INDEX_CONFIGS.items():

        index = faiss.read_index(str(index_path))
        chunks = load_json(chunks_path)

        if index.ntotal != len(chunks):
            raise ValueError(
                f"{name}: index and chunk count mismatch."
            )

        indexes[name] = (index, chunks)

        print(
            name,
            "| Vectors:", index.ntotal
        )

    for query in QUERIES:

        print("\n" + "=" * 80)
        print("QUERY:", query)
        print("=" * 80)

        query_embedding = model.encode(
            [query],
            convert_to_numpy=True
        ).astype(np.float32)

        for name, (index, chunks) in indexes.items():

            print("\n---", name, "---")

            distances, indices = index.search(
                query_embedding,
                min(5, index.ntotal)
            )

            for rank, (distance, idx) in enumerate(
                zip(distances[0], indices[0]),
                start=1
            ):

                chunk = chunks[int(idx)]

                print(
                    f"Rank {rank} | "
                    f"Page {chunk['page_number']} | "
                    f"Distance {float(distance):.4f}"
                )

                print(
                    "Chunk:",
                    chunk["chunk_id"]
                )

                if "matched_categories" in chunk:
                    print(
                        "Categories:",
                        chunk["matched_categories"]
                    )

                print(
                    "Text:",
                    chunk.get("search_text", "")[-350:]
                )


if __name__ == "__main__":
    main()
