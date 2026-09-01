import numpy as np
from sentence_transformers import SentenceTransformer


class EmbeddingGenerator:

    def __init__(self):

        self.model = SentenceTransformer(
            "BAAI/bge-small-en-v1.5"
        )

    def generate_embeddings(
    self,
    chunks
    ):
        texts = [
        chunk["text"]
        for chunk in chunks
        ]
        embeddings = self.model.encode(
            texts,
            show_progress_bar=True,
            convert_to_numpy=True
        )

        return embeddings


    def save_embeddings(
            self,
            embeddings,
            output_path
    ):
        np.save(
        output_path,
        embeddings
        )


from src.utils.file_utils import load_json

if __name__ == "__main__":

    chunks = load_json(
        "data/processed/chunks.json"
    )

    generator = EmbeddingGenerator()

    embeddings = generator.generate_embeddings(
        chunks
    )

    print(embeddings.shape)

    print(
    f"Total Vectors: {embeddings.shape[0]}"
    )

    print(
    f"Vector Dimension: {embeddings.shape[1]}"
    )

    generator.save_embeddings(
        embeddings,
        "data/processed/embeddings.npy"
    )

    print("Embeddings saved successfully")

    print(
        f"Generated {len(embeddings)} embeddings"
    )

    print(
        f"Embedding Dimension: {len(embeddings[0])}"
    )
