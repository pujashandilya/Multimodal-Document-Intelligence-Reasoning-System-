
import json
from pathlib import Path

import faiss
import numpy as np


class VisualTargetedIndexBuilder:

    def __init__(
        self,
        embeddings_path="data/processed/images/visual_targeted_embeddings.npy",
        chunks_path="data/processed/images/visual_targeted_chunks.json",
        index_path="data/processed/images/visual_targeted_faiss_index.bin"
    ):

        self.embeddings_path = Path(embeddings_path)
        self.chunks_path = Path(chunks_path)
        self.index_path = Path(index_path)

    def load_data(self):

        if not self.embeddings_path.exists():
            raise FileNotFoundError(self.embeddings_path)

        if not self.chunks_path.exists():
            raise FileNotFoundError(self.chunks_path)

        embeddings = np.load(self.embeddings_path)

        with open(
            self.chunks_path,
            "r",
            encoding="utf-8"
        ) as file:
            chunks = json.load(file)

        if embeddings.ndim != 2:
            raise ValueError("Embeddings must be 2D.")

        if len(embeddings) != len(chunks):
            raise ValueError("Embedding and chunk counts mismatch.")

        if not np.isfinite(embeddings).all():
            raise ValueError("Invalid embedding values detected.")

        print("\nTARGETED DATA LOADED")
        print("Total chunks:", len(chunks))
        print("Embedding shape:", embeddings.shape)

        return embeddings.astype(np.float32)

    def build_index(self, embeddings):

        dimension = embeddings.shape[1]

        index = faiss.IndexFlatL2(dimension)

        index.add(embeddings)

        if index.ntotal != len(embeddings):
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

        print("\nTARGETED FAISS INDEX SAVED")
        print("Path:", self.index_path)

    def run(self):

        embeddings = self.load_data()

        index = self.build_index(embeddings)

        self.save_index(index)

        print("\nTARGETED INDEX BUILD COMPLETED")
        print("Total vectors:", index.ntotal)
        print("Vector dimension:", index.d)


if __name__ == "__main__":

    builder = VisualTargetedIndexBuilder()
    builder.run()
