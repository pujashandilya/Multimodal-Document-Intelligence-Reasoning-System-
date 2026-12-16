
import json
from pathlib import Path

import numpy as np
from sentence_transformers import SentenceTransformer


class VisualTargetedEmbeddingGenerator:

    def __init__(
        self,
        chunks_path="data/processed/images/visual_targeted_chunks.json",
        output_path="data/processed/images/visual_targeted_embeddings.npy",
        model_name="BAAI/bge-small-en-v1.5"
    ):

        self.chunks_path = Path(chunks_path)
        self.output_path = Path(output_path)
        self.model_name = model_name

        print("\nINITIALIZING TARGETED EMBEDDING GENERATOR")

        self.model = SentenceTransformer(self.model_name)

    def load_chunks(self):

        if not self.chunks_path.exists():
            raise FileNotFoundError(self.chunks_path)

        with open(
            self.chunks_path,
            "r",
            encoding="utf-8"
        ) as file:

            chunks = json.load(file)

        if not chunks:
            raise ValueError("No targeted chunks found.")

        print("Targeted chunks loaded:", len(chunks))

        return chunks

    def generate_embeddings(self, chunks):

        texts = [
            chunk["search_text"]
            for chunk in chunks
        ]

        max_length = self.model.max_seq_length

        for i, text in enumerate(texts):

            token_count = len(
                self.model.tokenizer.encode(
                    text,
                    add_special_tokens=True,
                    truncation=False
                )
            )

            if token_count > max_length:
                raise ValueError(
                    f"Chunk {i} exceeds model token limit: "
                    f"{token_count} > {max_length}"
                )

        print("\nTOKEN VALIDATION PASSED")
        print("Maximum sequence length:", max_length)

        print("\nGENERATING TARGETED EMBEDDINGS")

        embeddings = self.model.encode(
            texts,
            batch_size=8,
            show_progress_bar=True,
            convert_to_numpy=True,
            normalize_embeddings=False
        )

        embeddings = np.asarray(
            embeddings,
            dtype=np.float32
        )

        if embeddings.shape[0] != len(chunks):
            raise ValueError("Embedding count mismatch.")

        if not np.isfinite(embeddings).all():
            raise ValueError("Invalid embedding values detected.")

        self.output_path.parent.mkdir(
            parents=True,
            exist_ok=True
        )

        np.save(
            self.output_path,
            embeddings
        )

        print("\nTARGETED EMBEDDINGS SAVED")
        print("Output:", self.output_path)
        print("Total vectors:", embeddings.shape[0])
        print("Embedding dimension:", embeddings.shape[1])
        print("Data type:", embeddings.dtype)

        return embeddings

    def run(self):

        chunks = self.load_chunks()

        embeddings = self.generate_embeddings(chunks)

        print("\nTARGETED EMBEDDING GENERATION COMPLETED")
        print("Final shape:", embeddings.shape)


if __name__ == "__main__":

    generator = VisualTargetedEmbeddingGenerator()
    generator.run()
