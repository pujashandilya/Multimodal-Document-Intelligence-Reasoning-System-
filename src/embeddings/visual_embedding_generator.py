
import json
from pathlib import Path

import numpy as np
from sentence_transformers import SentenceTransformer


class VisualEmbeddingGenerator:

    def __init__(
        self,
        model_name="BAAI/bge-small-en-v1.5"
    ):
        print("\nINITIALIZING VISUAL EMBEDDING GENERATOR")

        self.model = SentenceTransformer(model_name)
        self.embedding_dimension = self.model.get_sentence_embedding_dimension()

        print("Model:", model_name)
        print("Embedding dimension:", self.embedding_dimension)

    def load_visual_chunks(self, input_path):

        input_path = Path(input_path)

        if not input_path.exists():
            raise FileNotFoundError(
                f"Visual chunks not found: {input_path}"
            )

        with open(input_path, "r", encoding="utf-8") as file:
            visual_chunks = json.load(file)

        if not isinstance(visual_chunks, list) or not visual_chunks:
            raise ValueError("Visual chunks must be a non-empty list.")

        print("\nVISUAL CHUNKS LOADED")
        print("Total page-level records:", len(visual_chunks))

        return visual_chunks

    def generate_embeddings(self, visual_chunks):

        texts = [
            chunk["search_text"]
            for chunk in visual_chunks
        ]

        if not all(text.strip() for text in texts):
            raise ValueError("Empty search text found.")

        print("\nGENERATING VISUAL CONTEXT EMBEDDINGS")

        embeddings = self.model.encode(
            texts,
            show_progress_bar=True,
            convert_to_numpy=True,
            normalize_embeddings=False
        )

        embeddings = np.asarray(
            embeddings,
            dtype=np.float32
        )

        if embeddings.ndim != 2:
            raise ValueError("Invalid embedding dimensions.")

        if embeddings.shape[0] != len(visual_chunks):
            raise ValueError("Embedding count does not match visual records.")

        if embeddings.shape[1] != self.embedding_dimension:
            raise ValueError("Unexpected embedding dimension.")

        if not np.isfinite(embeddings).all():
            raise ValueError("Embeddings contain invalid numerical values.")

        return embeddings

    def save_embeddings(self, embeddings, output_path):

        output_path = Path(output_path)
        output_path.parent.mkdir(
            parents=True,
            exist_ok=True
        )

        np.save(output_path, embeddings)

        print("\nVISUAL EMBEDDINGS SAVED")
        print("Output:", output_path)

    def run(
        self,
        input_path="data/processed/images/visual_chunks.json",
        output_path="data/processed/images/visual_embeddings.npy"
    ):

        visual_chunks = self.load_visual_chunks(input_path)

        embeddings = self.generate_embeddings(visual_chunks)

        self.save_embeddings(embeddings, output_path)

        print("\nVISUAL EMBEDDING GENERATION COMPLETED")
        print("Total vectors:", embeddings.shape[0])
        print("Vector dimension:", embeddings.shape[1])
        print("Data type:", embeddings.dtype)

        return embeddings


if __name__ == "__main__":

    generator = VisualEmbeddingGenerator()

    embeddings = generator.run()

    print("\nFINAL EMBEDDING SHAPE:", embeddings.shape)
