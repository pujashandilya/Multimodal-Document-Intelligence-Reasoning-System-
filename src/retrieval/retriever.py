
from sentence_transformers import SentenceTransformer

from src.utils.file_utils import load_json
from src.retrieval.vector_store import VectorStore


class Retriever:

    def __init__(self):

        print("\nLOADING UNIFIED RETRIEVAL SYSTEM...")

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
        # 3. LOAD VISUAL INDEX
        # ------------------------------------------

        print("Loading visual context index...")

        self.visual_index = self.vector_store.load_index(
            "data/processed/images/visual_faiss_index.bin"
        )

        self.visual_chunks = load_json(
            "data/processed/images/visual_chunks.json"
        )

        # ------------------------------------------
        # 4. VALIDATE ALL INDEXES
        # ------------------------------------------

        index_pairs = [
            (
                "Document",
                self.document_index,
                self.document_chunks
            ),
            (
                "Financial table",
                self.table_index,
                self.table_chunks
            ),
            (
                "Visual",
                self.visual_index,
                self.visual_chunks
            )
        ]

        for name, index, chunks in index_pairs:

            if index.ntotal != len(chunks):
                raise ValueError(
                    f"{name} index and record count mismatch."
                )

        dimensions = {
            self.document_index.d,
            self.table_index.d,
            self.visual_index.d
        }

        if len(dimensions) != 1:
            raise ValueError(
                "Document, table and visual index dimensions differ."
            )

        expected_dimension = (
            self.embedding_model.get_embedding_dimension()
        )

        if self.document_index.d != expected_dimension:
            raise ValueError(
                "Index dimension does not match embedding model."
            )

        print("\nUNIFIED RETRIEVAL SYSTEM READY")

        print("Document vectors:", self.document_index.ntotal)
        print("Table vectors:", self.table_index.ntotal)
        print("Visual vectors:", self.visual_index.ntotal)

        print(
            "Total vectors:",
            sum(index.ntotal for _, index, _ in index_pairs)
        )

        print("Embedding dimension:", expected_dimension)

    # ----------------------------------------------
    # 5. EMBED USER QUERY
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
    # 6. SEARCH DOCUMENT INDEX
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
    # 7. SEARCH FINANCIAL TABLE INDEX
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
    # 8. SEARCH VISUAL INDEX
    # ----------------------------------------------

    def search_visuals(self, query_embedding, top_k):

        distances, indices = self.visual_index.search(
            query_embedding,
            min(top_k, self.visual_index.ntotal)
        )

        results = []

        for idx, distance in zip(
            indices[0],
            distances[0]
        ):

            if idx < 0:
                continue

            chunk = self.visual_chunks[idx]

            results.append({
                "chunk_id": chunk["chunk_id"],
                "visual_id": chunk["visual_id"],
                "source_type": "visual",
                "visual_type": chunk["visual_type"],
                "visual_types": chunk["visual_types"],
                "candidate_categories": chunk[
                    "candidate_categories"
                ],
                "page_number": chunk["page_number"],
                "page_numbers": chunk["page_numbers"],
                "source_document": chunk["source_document"],
                "image_path": chunk["image_path"],
                "visual_assets": chunk["visual_assets"],
                "distance": float(distance),
                "text": chunk["text"]
            })

        return results

    # ----------------------------------------------
    # 9. UNIFIED RETRIEVAL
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

        visual_results = self.search_visuals(
            query_embedding,
            top_k
        )

        # Combine all three retrieval sources.
        combined_results = (
            document_results
            + table_results
            + visual_results
        )

        # All indexes use the same embedding model
        # and L2 distance metric.
        combined_results.sort(
            key=lambda item: item["distance"]
        )

        final_results = combined_results[:top_k]

        print("\n" + "=" * 60)
        print("UNIFIED RETRIEVAL SUMMARY")
        print("=" * 60)

        print("Query:", query)
        print("Document results:", len(document_results))
        print("Table results:", len(table_results))
        print("Visual results:", len(visual_results))
        print("Final combined results:", len(final_results))

        return final_results

    # ----------------------------------------------
    # 10. DISPLAY RESULTS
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

            elif result["source_type"] == "visual":

                print("Visual ID:", result["visual_id"])
                print("Visual types:", result["visual_types"])
                print(
                    "Categories:",
                    result["candidate_categories"]
                )
                print(
                    "Preserved visual assets:",
                    len(result["visual_assets"])
                )

                print("Primary image:", result["image_path"])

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
