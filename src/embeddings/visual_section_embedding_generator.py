
import json
from pathlib import Path

import numpy as np
from sentence_transformers import SentenceTransformer


class VisualSectionEmbeddingGenerator:

    def __init__(
        self,
        model_name="BAAI/bge-small-en-v1.5"
    ):
        print("\nINITIALIZING VISUAL SECTION EMBEDDING GENERATOR")

        self.model = SentenceTransformer(model_name)

        self.embedding_dimension = (
            self.model.get_sentence_embedding_dimension()
        )

        self.max_sequence_length = self.model.max_seq_length

        print("Model:", model_name)
        print("Embedding dimension:", self.embedding_dimension)
        print("Maximum sequence length:", self.max_sequence_length)

    def load_sections(self, input_path):

        input_path = Path(input_path)

        if not input_path.exists():
            raise FileNotFoundError(
                f"Visual sections not found: {input_path}"
            )

        with open(
            input_path,
            "r",
            encoding="utf-8"
        ) as file:
            sections = json.load(file)

        if not isinstance(sections, list) or not sections:
            raise ValueError(
                "Visual sections must be a non-empty list."
            )

        print("\nVISUAL SECTIONS LOADED")
        print("Total sections:", len(sections))

        return sections

    def validate_token_lengths(self, sections):

        for section in sections:

            token_ids = self.model.tokenizer.encode(
                section["search_text"],
                add_special_tokens=True,
                truncation=False
            )

            if len(token_ids) > self.max_sequence_length:
                raise ValueError(
                    f"Section exceeds model limit: "
                    f"{section['chunk_id']} "
                    f"({len(token_ids)} tokens)"
                )

        print("Token length validation: PASSED")

    def generate_embeddings(self, sections):

        texts = [
            section["search_text"]
            for section in sections
        ]

        if not all(text.strip() for text in texts):
            raise ValueError(
                "Empty search text found."
            )

        self.validate_token_lengths(sections)

        print("\nGENERATING VISUAL SECTION EMBEDDINGS")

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
            raise ValueError(
                "Invalid embedding dimensions."
            )

        if embeddings.shape[0] != len(sections):
            raise ValueError(
                "Embedding count does not match section count."
            )

        if embeddings.shape[1] != self.embedding_dimension:
            raise ValueError(
                "Unexpected embedding dimension."
            )

        if not np.isfinite(embeddings).all():
            raise ValueError(
                "Embeddings contain invalid numerical values."
            )

        return embeddings

    def save_embeddings(self, embeddings, output_path):

        output_path = Path(output_path)

        output_path.parent.mkdir(
            parents=True,
            exist_ok=True
        )

        np.save(
            output_path,
            embeddings
        )

        print("\nVISUAL SECTION EMBEDDINGS SAVED")
        print("Output:", output_path)

    def run(
        self,
        input_path="data/processed/images/visual_sections.json",
        output_path="data/processed/images/visual_section_embeddings.npy"
    ):

        sections = self.load_sections(input_path)

        embeddings = self.generate_embeddings(sections)

        self.save_embeddings(
            embeddings,
            output_path
        )

        print("\nVISUAL SECTION EMBEDDING GENERATION COMPLETED")
        print("Total vectors:", embeddings.shape[0])
        print("Vector dimension:", embeddings.shape[1])
        print("Data type:", embeddings.dtype)

        return embeddings


if __name__ == "__main__":

    generator = VisualSectionEmbeddingGenerator()

    embeddings = generator.run()

    print(
        "\nFINAL EMBEDDING SHAPE:",
        embeddings.shape
    )
