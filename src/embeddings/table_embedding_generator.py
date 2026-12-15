
import numpy as np

from src.utils.file_utils import load_json
from src.embeddings.embedding_generator import EmbeddingGenerator


def main():

    input_path = "data/processed/table_chunks.json"
    output_path = "data/processed/table_embeddings.npy"

    print("\nLOADING TABLE CHUNKS...")

    chunks = load_json(input_path)

    if not chunks:
        raise ValueError("No table chunks found.")

    print("Total table chunks:", len(chunks))

    print("\nLOADING BGE EMBEDDING MODEL...")

    generator = EmbeddingGenerator()

    print("\nGENERATING TABLE EMBEDDINGS...")

    embeddings = generator.generate_embeddings(chunks)

    embeddings = embeddings.astype("float32")

    # Validate embedding dimensions.
    if embeddings.ndim != 2:
        raise ValueError("Embeddings must be a 2D array.")

    if embeddings.shape[0] != len(chunks):
        raise ValueError("Embedding count does not match chunk count.")

    if not np.isfinite(embeddings).all():
        raise ValueError("Embeddings contain invalid values.")

    print("\nEMBEDDING SUMMARY")
    print("=" * 50)

    print("Total vectors:", embeddings.shape[0])
    print("Vector dimension:", embeddings.shape[1])

    generator.save_embeddings(
        embeddings,
        output_path
    )

    print("\nTABLE EMBEDDINGS SAVED SUCCESSFULLY.")
    print("Output:", output_path)

    # Verify saved embeddings.
    saved_embeddings = np.load(output_path)

    print("\nSAVED FILE VERIFICATION")
    print("=" * 50)

    print("Saved shape:", saved_embeddings.shape)
    print("Data type:", saved_embeddings.dtype)


if __name__ == "__main__":
    main()
