
from sentence_transformers import SentenceTransformer

from src.utils.file_utils import load_json
from src.retrieval.vector_store import VectorStore


class Retriever:

    def __init__(self):

        print("\nLOADING RETRIEVAL SYSTEM...")

        # Shared embedding model
        self.embedding_model = SentenceTransformer(
            "BAAI/bge-small-en-v1.5"
        )

        self.vector_store = VectorStore()

        # ------------------------------------------
        # 1. LOAD DOCUMENT INDEX
        # ------------------------------------------

        print("\nLoading document index...")

        self.document_index = self.vector_store.load_index(
            "data/processed/faiss_index.bin"
        )

        self.document_chunks = load_json(
            "data/processed/chunks.json"
        )

        # ------------------------------------------
        # 2. LOAD FINANCIAL TABLE INDEX
        # ------------------------------------------

        print("Loading financial table index...")

        self.table_index = self.vector_store.load_index(
            "data/processed/table_faiss_index.bin"
        )

        self.table_chunks = load_json(
            "data/processed/table_chunks.json"
        )

        # ------------------------------------------
        # 3. VALIDATE INDEXES
        # ------------------------------------------

        if self.document_index.ntotal != len(
            self.document_chunks
        ):
            raise ValueError(
                "Document index and chunk count mismatch."
            )

        if self.table_index.ntotal != len(
            self.table_chunks
        ):
            raise ValueError(
                "Table index and chunk count mismatch."
            )

        if self.document_index.d != self.table_index.d:
            raise ValueError(
                "Document and table index dimensions differ."
            )

        print("\nRETRIEVAL SYSTEM READY")
        print("Document vectors:", self.document_index.ntotal)
        print("Table vectors:", self.table_index.ntotal)
        print(
            "Total vectors:",
            self.document_index.ntotal + self.table_index.ntotal
        )

    # ----------------------------------------------
    # 4. EMBED USER QUERY
    # ----------------------------------------------

    def embed_query(self, query):

        embedding = self.embedding_model.encode(
            query,
            convert_to_numpy=True
        )

        return embedding.astype(
            "float32"
        ).reshape(1, -1)

    # ----------------------------------------------
    # 5. SEARCH DOCUMENT INDEX
    # ----------------------------------------------

    def search_documents(self, query_embedding, top_k):

        distances, indices = self.document_index.search(
            query_embedding,
            min(top_k, self.document_index.ntotal)
        )

        results = []

        for idx, distance in zip(
            indices[0],
            distances[0]
        ):

            if idx < 0:
                continue

            chunk = self.document_chunks[idx]

            results.append({
                "chunk_id": chunk["chunk_id"],
                "source_type": "document",
                "page_number": chunk["page_number"],
                "distance": float(distance),
                "text": chunk["text"]
            })

        return results

    # ----------------------------------------------
    # 6. SEARCH FINANCIAL TABLE INDEX
    # ----------------------------------------------

    def search_tables(self, query_embedding, top_k):

        distances, indices = self.table_index.search(
            query_embedding,
            min(top_k, self.table_index.ntotal)
        )

        results = []

        for idx, distance in zip(
            indices[0],
            distances[0]
        ):

            if idx < 0:
                continue

            chunk = self.table_chunks[idx]

            results.append({
                "chunk_id": chunk["chunk_id"],
                "source_type": "financial_table",
                "metric": chunk["metric"],
                "year": chunk["year"],
                "value": chunk["value"],
                "unit": chunk["unit"],
                "source_document": chunk["source_document"],
                "page_number": chunk["page_number"],
                "printed_pages": chunk.get("printed_pages", []),
                "distance": float(distance),
                "text": chunk["text"]
            })

        return results

    # ----------------------------------------------
    # 7. COMBINED RETRIEVAL
    # ----------------------------------------------

    def search(self, query, top_k=5):

        query_embedding = self.embed_query(query)

        document_results = self.search_documents(
            query_embedding,
            top_k
        )

        table_results = self.search_tables(
            query_embedding,
            top_k
        )

        # Merge results from both indexes.
        combined_results = (
            document_results + table_results
        )

        # Both indexes use the same embedding model
        # and L2 distance metric.
        combined_results.sort(
            key=lambda item: item["distance"]
        )

        final_results = combined_results[:top_k]

        print("\n" + "=" * 60)
        print("COMBINED RETRIEVAL SUMMARY")
        print("=" * 60)

        print("Query:", query)
        print("Document results:", len(document_results))
        print("Table results:", len(table_results))
        print("Combined results:", len(final_results))

        return final_results

    # ----------------------------------------------
    # 8. DISPLAY RESULTS
    # ----------------------------------------------

    def display_results(self, results):

        for i, result in enumerate(
            results,
            start=1
        ):

            print("\n" + "=" * 80)

            print("Rank:", i)
            print("Source type:", result["source_type"])
            print("Page:", result["page_number"])
            print(
                "Distance:",
                f"{result['distance']:.4f}"
            )

            if result["source_type"] == "financial_table":

                print("Metric:", result["metric"])
                print("Year:", result["year"])
                print("Value:", result["value"])
                print("Unit:", result["unit"])

            print("\nRetrieved text:")
            print(result["text"][:500])


# ----------------------------------------------
# MAIN EXECUTION
# ----------------------------------------------

if __name__ == "__main__":

    retriever = Retriever()

    query = (
        "What was HDFC Bank's net revenues "
        "in financial year 2025-26?"
    )

    results = retriever.search(
        query=query,
        top_k=5
    )

    retriever.display_results(results)
