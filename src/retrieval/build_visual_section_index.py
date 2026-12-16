
import json
from pathlib import Path

import faiss
import numpy as np


class VisualSectionIndexBuilder:

    def __init__(
        self,
        embeddings_path=(
            "data/processed/images/visual_section_embeddings.npy"
        ),
        sections_path=(
            "data/processed/images/visual_sections.json"
        ),
        index_path=(
            "data/processed/images/visual_section_faiss_index.bin"
        )
    ):

        self.embeddings_path = Path(embeddings_path)
        self.sections_path = Path(sections_path)
        self.index_path = Path(index_path)

    def load_data(self):

        if not self.embeddings_path.exists():
            raise FileNotFoundError(self.embeddings_path)

        if not self.sections_path.exists():
            raise FileNotFoundError(self.sections_path)

        embeddings = np.load(self.embeddings_path)

        with open(
            self.sections_path,
            "r",
            encoding="utf-8"
        ) as file:
            sections = json.load(file)

        if embeddings.ndim != 2:
            raise ValueError(
                "Embeddings must be a 2D array."
            )

        if len(embeddings) != len(sections):
            raise ValueError(
                "Embedding count and section count mismatch."
            )

        if embeddings.shape[0] == 0:
            raise ValueError("No embeddings found.")

        if not np.isfinite(embeddings).all():
            raise ValueError(
                "Embeddings contain invalid values."
            )

        section_ids = [
            section["chunk_id"]
            for section in sections
        ]

        if len(section_ids) != len(set(section_ids)):
            raise ValueError(
                "Duplicate section IDs detected."
            )

        print("\nVISUAL SECTION DATA LOADED")
        print("Total sections:", len(sections))
        print("Embedding shape:", embeddings.shape)
        print("Embedding dimension:", embeddings.shape[1])

        return embeddings.astype(np.float32), sections

    def build_index(self, embeddings):

        dimension = embeddings.shape[1]

        index = faiss.IndexFlatL2(dimension)

        index.add(embeddings)

        if index.ntotal != len(embeddings):
            raise ValueError(
                "FAISS vector count mismatch."
            )

        return index

    def save_index(self, index):

        self.index_path.parent.mkdir(
            parents=True,
            exist_ok=True
        )

        faiss.write_index(
            index,
            str(self.index_path)
        )

        print("\nVISUAL SECTION FAISS INDEX SAVED")
        print("Path:", self.index_path)

    def run(self):

        embeddings, sections = self.load_data()

        index = self.build_index(embeddings)

        self.save_index(index)

        print("\nVISUAL SECTION INDEX BUILD COMPLETED")
        print("Total vectors:", index.ntotal)
        print("Vector dimension:", index.d)

        return index


if __name__ == "__main__":

    builder = VisualSectionIndexBuilder()

    builder.run()
