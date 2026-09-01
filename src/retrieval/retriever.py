import numpy as np

from sentence_transformers import SentenceTransformer

from src.utils.file_utils import load_json

from src.retrieval.vector_store import VectorStore


class Retriever:

    def __init__(self):

        self.embedding_model = SentenceTransformer(
            "BAAI/bge-small-en-v1.5"
        )

        self.vector_store = VectorStore()

        self.index = self.vector_store.load_index(
            "data/processed/faiss_index.bin"
        )

        self.chunks = load_json(
            "data/processed/chunks.json"
        )


    def embed_query(
    self,
    query
    ):

        embedding = self.embedding_model.encode(
            query,
            convert_to_numpy=True
        )

        return embedding.astype(
             "float32"
        ).reshape(1, -1)


    def search(
        self,
        query,
        top_k=5
    ):

        query_embedding = self.embed_query(
            query
        )

        distances, indices = self.index.search(
            query_embedding,
            top_k
        )

        results = []

        for idx, distance in zip(
            indices[0],
            distances[0]
        ):

            chunk = self.chunks[idx]

            results.append(
            {
                "chunk_id": chunk["chunk_id"],
                "page_number": chunk["page_number"],
                "distance": float(distance),
                "text": chunk["text"]
            }
        )

        print(
            f"\nRetrieved {len(results)} chunks"
            )
        
        return results


    def display_results(
    self,
    results
    ):

        for i, result in enumerate(
            results,
            start=1
        ):

            print(
            "=" * 80
            )

            print(
            f"Rank: {i}"
            )

            print(
            f"Page: {result['page_number']}"
            )

            print(
            f"Distance: {result['distance']:.4f}"
            )

            print(
            result["text"][:400]
            )

if __name__ == "__main__":

    retriever = Retriever()
    

    query = "What was the revenue growth of the bank?"

    results = retriever.search(
        query=query,
        top_k=5
    )

    print(f"Results found: {len(results)}")
    print(results)

    retriever.display_results(
    results
    )