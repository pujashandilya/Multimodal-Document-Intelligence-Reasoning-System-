
import json
from pathlib import Path

import faiss
import numpy as np
from sentence_transformers import SentenceTransformer


SECTIONS_PATH = Path(
    "data/processed/images/visual_sections.json"
)

EMBEDDINGS_PATH = Path(
    "data/processed/images/visual_section_embeddings.npy"
)

INDEX_PATH = Path(
    "data/processed/images/visual_section_faiss_index.bin"
)

MODEL_NAME = "BAAI/bge-small-en-v1.5"

QUERIES = [
    "Which PDF page contains HDFC Bank value creation model?",
    "What are the core values listed in HDFC Bank value creation model?"
]


def main():

    print("\nLOADING VISUAL SECTION DATA")

    with open(SECTIONS_PATH, "r", encoding="utf-8") as file:
        sections = json.load(file)

    embeddings = np.load(EMBEDDINGS_PATH)
    index = faiss.read_index(str(INDEX_PATH))

    if len(sections) != index.ntotal:
        raise ValueError("Section and index counts do not match.")

    if len(embeddings) != index.ntotal:
        raise ValueError("Embedding and index counts do not match.")

    print("Sections:", len(sections))
    print("Index vectors:", index.ntotal)

    print("\nLOADING EMBEDDING MODEL")

    model = SentenceTransformer(MODEL_NAME)

    for query in QUERIES:

        print("\n" + "=" * 75)
        print("QUERY:", query)
        print("=" * 75)

        query_embedding = model.encode(
            [query],
            convert_to_numpy=True
        ).astype(np.float32)

        distances, indices = index.search(
            query_embedding,
            5
        )

        print("\nTOP 5 VISUAL SECTION RESULTS")

        for rank, (distance, idx) in enumerate(
            zip(distances[0], indices[0]),
            start=1
        ):

            section = sections[int(idx)]

            print(f"\nRank: {rank}")
            print("Page:", section["page_number"])
            print("Section ID:", section["chunk_id"])
            print("Distance:", round(float(distance), 4))
            print("Section text:")
            print(section["search_text"][-700:])


if __name__ == "__main__":
    main()
