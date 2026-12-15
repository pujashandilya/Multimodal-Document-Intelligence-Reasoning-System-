
import numpy as np
import faiss
from pathlib import Path

from src.retrieval.vector_store import VectorStore
from src.utils.file_utils import load_json


class TableIndexBuilder:
    """
    Build and verify a separate FAISS index
    for financial table embeddings.
    """

    def __init__(
        self,
        embeddings_path="data/processed/table_embeddings.npy",
        chunks_path="data/processed/table_chunks.json",
        index_path="data/processed/table_faiss_index.bin"
    ):

        self.embeddings_path = Path(embeddings_path)
        self.chunks_path = Path(chunks_path)
        self.index_path = Path(index_path)

        self.vector_store = VectorStore()

    # --------------------------------------------------
    # 1. LOAD TABLE EMBEDDINGS
    # --------------------------------------------------

    def load_embeddings(self):

        if not self.embeddings_path.is_file():
            raise FileNotFoundError(
                f"Embeddings not found: {self.embeddings_path}"
            )

        embeddings = np.load(self.embeddings_path)

        if embeddings.ndim != 2:
            raise ValueError(
                "Embeddings must be a 2D array."
            )

        if embeddings.shape[0] == 0:
            raise ValueError(
                "No embeddings found."
            )

        if not np.isfinite(embeddings).all():
            raise ValueError(
                "Embeddings contain invalid values."
            )

        return embeddings.astype("float32")

    # --------------------------------------------------
    # 2. LOAD TABLE CHUNKS
    # --------------------------------------------------

    def load_chunks(self):

        if not self.chunks_path.is_file():
            raise FileNotFoundError(
                f"Table chunks not found: {self.chunks_path}"
            )

        chunks = load_json(self.chunks_path)

        if not isinstance(chunks, list) or not chunks:
            raise ValueError(
                "Table chunks must be a non-empty list."
            )

        return chunks

    # --------------------------------------------------
    # 3. VALIDATE INPUT DATA
    # --------------------------------------------------

    @staticmethod
    def validate_data(embeddings, chunks):

        if embeddings.shape[0] != len(chunks):
            raise ValueError(
                "Embedding count does not match chunk count. "
                f"Embeddings: {embeddings.shape[0]}, "
                f"Chunks: {len(chunks)}"
            )

        if embeddings.shape[1] != 384:
            raise ValueError(
                f"Expected 384 dimensions, "
                f"found {embeddings.shape[1]}."
            )

        chunk_ids = [
            chunk.get("chunk_id")
            for chunk in chunks
        ]

        if None in chunk_ids:
            raise ValueError(
                "Some chunks are missing chunk_id."
            )

        if len(chunk_ids) != len(set(chunk_ids)):
            raise ValueError(
                "Duplicate table chunk IDs detected."
            )

    # --------------------------------------------------
    # 4. BUILD FAISS INDEX
    # --------------------------------------------------

    def build_index(self, embeddings):

        print("\nBUILDING TABLE FAISS INDEX...")

        index = self.vector_store.create_index(
            embeddings
        )

        return index

    # --------------------------------------------------
    # 5. SAVE FAISS INDEX
    # --------------------------------------------------

    def save_index(self, index):

        self.index_path.parent.mkdir(
            parents=True,
            exist_ok=True
        )

        self.vector_store.save_index(
            str(self.index_path)
        )

        print("\nTABLE FAISS INDEX SAVED.")

    # --------------------------------------------------
    # 6. VERIFY SAVED INDEX
    # --------------------------------------------------

    def verify_index(self, expected_count):

        print("\nVERIFYING SAVED TABLE INDEX...")

        loaded_index = faiss.read_index(
            str(self.index_path)
        )

        if loaded_index.ntotal != expected_count:
            raise ValueError(
                "FAISS vector count mismatch. "
                f"Expected: {expected_count}, "
                f"Found: {loaded_index.ntotal}"
            )

        if loaded_index.d != 384:
            raise ValueError(
                f"Expected index dimension 384, "
                f"found {loaded_index.d}."
            )

        if not isinstance(
            loaded_index,
            faiss.IndexFlatL2
        ):
            raise ValueError(
                "Unexpected FAISS index type."
            )

        return loaded_index

    # --------------------------------------------------
    # 7. EXECUTION PIPELINE
    # --------------------------------------------------

    def run(self):

        print("\nLOADING TABLE EMBEDDINGS...")

        embeddings = self.load_embeddings()

        print("Embedding shape:", embeddings.shape)

        print("\nLOADING TABLE CHUNKS...")

        chunks = self.load_chunks()

        print("Total table chunks:", len(chunks))

        print("\nVALIDATING INPUT DATA...")

        self.validate_data(
            embeddings,
            chunks
        )

        print("Input validation: PASSED")

        index = self.build_index(
            embeddings
        )

        self.save_index(index)

        verified_index = self.verify_index(
            len(chunks)
        )

        print("\n" + "=" * 55)
        print("TABLE FAISS INDEX SUMMARY")
        print("=" * 55)

        print("Total vectors:", verified_index.ntotal)
        print("Vector dimension:", verified_index.d)
        print("Index type:", type(verified_index).__name__)

        print("\nOriginal document index:")
        print("data/processed/faiss_index.bin")

        print("\nNew table index:")
        print(self.index_path)

        print("\nTABLE INDEX BUILD COMPLETED SUCCESSFULLY.")


# --------------------------------------------------
# MAIN EXECUTION
# --------------------------------------------------

if __name__ == "__main__":

    builder = TableIndexBuilder()

    builder.run()
