import faiss
import numpy as np
class VectorStore:

    def __init__(self):

        self.index = None


    def create_index(
            self,
            embeddings
    ):

        dimension = embeddings.shape[1]
        self.index = faiss.IndexFlatL2(
            dimension
        )
        self.index.add(
        embeddings.astype("float32")
        )

        return self.index


    def save_index(
            self,
            path
    ):
        faiss.write_index(
        self.index,
        path
        )


    def load_index(
            self,
            path
    ):
        self.index = faiss.read_index(
            path
        )

        return self.index



if __name__ == "__main__":

    embeddings = np.load(
        "data/processed/embeddings.npy"
    )

    store = VectorStore()

    index = store.create_index(
        embeddings
    )

    store.save_index(
        "data/processed/faiss_index.bin"
    )

    print(
        f"Vectors Stored: {index.ntotal}"
    )
    print(
        f"Dimension: {embeddings.shape[1]}"
    )

    print(
        f"Stored Vectors: {index.ntotal}"
    )

    store = VectorStore()
    loaded_index = store.load_index(
        "data/processed/faiss_index.bin"
    )
    print(
        loaded_index.ntotal
        )
    