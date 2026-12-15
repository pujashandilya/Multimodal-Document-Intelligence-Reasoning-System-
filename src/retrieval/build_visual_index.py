
import json
from pathlib import Path

import faiss
import numpy as np


class VisualIndexBuilder:

    def __init__(
        self,
        embeddings_path="data/processed/images/visual_embeddings.npy",
        chunks_path="data/processed/images/visual_chunks.json",
        index_path="data/processed/images/visual_faiss_index.bin"
    ):
        self.embeddings_path = Path(embeddings_path)
        self.chunks_path = Path(chunks_path)
        self.index_path = Path(index_path)

    def load_data(self):

        embeddings = np.load(self.embeddings_path)

        with open(
            self.chunks_path,
            "r",
            encoding="utf-8"
        ) as file:
            visual_chunks = json.load(file)

        if embeddings.ndim != 2:
            raise ValueError("Embeddings must be a 2D array.")

        if len(embeddings) != len(visual_chunks):
            raise ValueError(
                "Embedding count and visual record count mismatch."
            )

        if not np.isfinite(embeddings).all():
            raise ValueError("Embeddings contain invalid values.")

        print("\nVISUAL DATA LOADED")
        print("Vectors:", embeddings.shape[0])
        print("Dimensions:", embeddings.shape[1])

        return embeddings.astype(np.float32), visual_chunks

    def build_index(self, embeddings):

        dimension = embeddings.shape[1]

        index = faiss.IndexFlatL2(dimension)
        index.add(embeddings)

        if index.ntotal != embeddings.shape[0]:
            raise ValueError("FAISS vector count mismatch.")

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

        print("\nVISUAL FAISS INDEX SAVED")
        print("Path:", self.index_path)

    def run(self):

        embeddings, visual_chunks = self.load_data()

        index = self.build_index(embeddings)

        self.save_index(index)

        print("\nVISUAL INDEX BUILD COMPLETED")
        print("Total vectors:", index.ntotal)
        print("Vector dimension:", index.d)

        return index


if __name__ == "__main__":

    builder = VisualIndexBuilder()
    builder.run()
