
from sentence_transformers import SentenceTransformer

from src.utils.file_utils import load_json
from src.retrieval.vector_store import VectorStore


class Retriever:

    def __init__(self):

        print("\nLOADING UNIFIED RETRIEVAL SYSTEM...")

        # ------------------------------------------
        # 1. LOAD SHARED EMBEDDING MODEL
        # ------------------------------------------

        self.embedding_model = SentenceTransformer(
            "BAAI/bge-small-en-v1.5"
        )

        self.vector_store = VectorStore()

        # ------------------------------------------
        # 2. LOAD DOCUMENT INDEX
        # ------------------------------------------

        print("\nLoading document index...")

        self.document_index = self.vector_store.load_index(
            "data/processed/faiss_index.bin"
        )

        self.document_chunks = load_json(
            "data/processed/chunks.json"
        )

        # ------------------------------------------
        # 3. LOAD FINANCIAL TABLE INDEX
        # ------------------------------------------

        print("Loading financial table index...")

        self.table_index = self.vector_store.load_index(
            "data/processed/table_faiss_index.bin"
        )

        self.table_chunks = load_json(
            "data/processed/table_chunks.json"
        )

        # ------------------------------------------
        # 4. LOAD ORIGINAL VISUAL INDEX
        # ------------------------------------------

        print("Loading original visual context index...")

        self.visual_index = self.vector_store.load_index(
            "data/processed/images/visual_faiss_index.bin"
        )

        self.visual_chunks = load_json(
            "data/processed/images/visual_chunks.json"
        )

        # ------------------------------------------
        # 5. LOAD VISUAL SECTION INDEX
        # ------------------------------------------

        print("Loading visual section index...")

        self.visual_section_index = self.vector_store.load_index(
            "data/processed/images/visual_section_faiss_index.bin"
        )

        self.visual_section_chunks = load_json(
            "data/processed/images/visual_sections.json"
        )

        # ------------------------------------------
        # 6. LOAD TARGETED VISUAL INDEX
        # ------------------------------------------

        print("Loading targeted visual index...")

        self.visual_targeted_index = self.vector_store.load_index(
            "data/processed/images/visual_targeted_faiss_index.bin"
        )

        self.visual_targeted_chunks = load_json(
            "data/processed/images/visual_targeted_chunks.json"
        )

        # ------------------------------------------
        # 7. VALIDATE INDEXES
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
                "Original visual",
                self.visual_index,
                self.visual_chunks
            ),
            (
                "Visual section",
                self.visual_section_index,
                self.visual_section_chunks
            ),
            (
                "Targeted visual",
                self.visual_targeted_index,
                self.visual_targeted_chunks
            )
        ]

        for name, index, chunks in index_pairs:

            if index.ntotal != len(chunks):
                raise ValueError(
                    f"{name} index and record count mismatch: "
                    f"{index.ntotal} vectors vs {len(chunks)} records."
                )

        dimensions = {
            index.d
            for _, index, _ in index_pairs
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

        # Visual indexes used by the combined visual retriever.
        self.visual_indexes = [
            (
                "original_page_index",
                self.visual_index,
                self.visual_chunks
            ),
            (
                "section_index",
                self.visual_section_index,
                self.visual_section_chunks
            ),
            (
                "targeted_index",
                self.visual_targeted_index,
                self.visual_targeted_chunks
            )
        ]

        # ------------------------------------------
        # 8. SYSTEM SUMMARY
        # ------------------------------------------

        print("\nUNIFIED RETRIEVAL SYSTEM READY")

        print("Document vectors:", self.document_index.ntotal)
        print("Table vectors:", self.table_index.ntotal)

        print(
            "Original visual vectors:",
            self.visual_index.ntotal
        )

        print(
            "Visual section vectors:",
            self.visual_section_index.ntotal
        )

        print(
            "Targeted visual vectors:",
            self.visual_targeted_index.ntotal
        )

        total_vectors = sum(
            index.ntotal
            for _, index, _ in index_pairs
        )

        print("Total vectors:", total_vectors)
        print("Embedding dimension:", expected_dimension)

    # ----------------------------------------------
    # 9. EMBED USER QUERY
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
    # 10. SEARCH DOCUMENT INDEX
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
    # 11. SEARCH FINANCIAL TABLE INDEX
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
    # 12. FORMAT VISUAL RETRIEVAL RESULT
    # ----------------------------------------------

    def format_visual_result(
        self,
        chunk,
        distance,
        index_source
    ):

        page_number = chunk.get("page_number")

        if page_number is None:
            page_numbers = chunk.get("page_numbers", [])
            if page_numbers:
                page_number = page_numbers[0]

        return {
            "chunk_id": chunk.get("chunk_id"),
            "visual_id": chunk.get(
                "visual_id",
                chunk.get("chunk_id")
            ),
            "source_type": "visual",
            "visual_type": chunk.get(
                "visual_type",
                "page_context"
            ),
            "visual_types": chunk.get(
                "visual_types",
                []
            ),
            "candidate_categories": chunk.get(
                "candidate_categories",
                []
            ),
            "page_number": page_number,
            "page_numbers": chunk.get(
                "page_numbers",
                [page_number] if page_number is not None else []
            ),
            "source_document": chunk.get(
                "source_document",
                "sample.pdf"
            ),
            "image_path": chunk.get("image_path"),
            "visual_assets": chunk.get(
                "visual_assets",
                []
            ),
            "distance": float(distance),
            "text": chunk.get(
                "text",
                chunk.get("search_text", "")
            ),
            "visual_index_source": index_source
        }

    # ----------------------------------------------
    # 13. SEARCH ALL VISUAL INDEXES
    # ----------------------------------------------

    def search_visuals(
        self,
        query_embedding,
        top_k,
        prioritize_targeted=False
    ):

        page_results = {}

        targeted_pages = []

        # ------------------------------------------
        # 13A. PRIORITIZE TARGETED VISUAL CANDIDATES
        # ------------------------------------------

        if prioritize_targeted and self.visual_targeted_index.ntotal > 0:

            distances, indices = self.visual_targeted_index.search(
                query_embedding,
                min(2, self.visual_targeted_index.ntotal)
            )

            for idx, distance in zip(
                indices[0],
                distances[0]
            ):

                if idx < 0:
                    continue

                chunk = self.visual_targeted_chunks[idx]

                result = self.format_visual_result(
                    chunk,
                    distance,
                    "targeted_index"
                )

                page_number = result["page_number"]

                if page_number is None:
                    continue

                if page_number not in targeted_pages:
                    targeted_pages.append(page_number)

                page_results[page_number] = result

        # ------------------------------------------
        # 13B. SEARCH ALL THREE VISUAL INDEXES
        # ------------------------------------------

        for index_name, index, chunks in self.visual_indexes:

            if index.ntotal == 0:
                continue

            candidate_count = min(
                max(top_k * 5, 25),
                index.ntotal
            )

            distances, indices = index.search(
                query_embedding,
                candidate_count
            )

            for idx, distance in zip(
                indices[0],
                distances[0]
            ):

                if idx < 0:
                    continue

                chunk = chunks[idx]

                result = self.format_visual_result(
                    chunk,
                    distance,
                    index_name
                )

                page_number = result["page_number"]

                if page_number is None:
                    continue

                # Keep the closest matching record per PDF page.
                if page_number not in page_results:

                    page_results[page_number] = result

                elif (
                    result["distance"]
                    < page_results[page_number]["distance"]
                ):

                    page_results[page_number] = result

        # ------------------------------------------
        # 13C. RANK VISUAL RESULTS
        # ------------------------------------------

        if prioritize_targeted:

            prioritized_results = [
                page_results[page]
                for page in targeted_pages
                if page in page_results
            ]

            remaining_results = [
                result
                for page, result in page_results.items()
                if page not in targeted_pages
            ]

            remaining_results.sort(
                key=lambda item: item["distance"]
            )

            return (
                prioritized_results + remaining_results
            )[:top_k]

        results = list(page_results.values())

        results.sort(
            key=lambda item: item["distance"]
        )

        return results[:top_k]

    # ----------------------------------------------
    # 14. UNIFIED RETRIEVAL
    # ----------------------------------------------

    def search(self, query, top_k=5):

        query_embedding = self.embed_query(query)

        query_lower = query.lower()

        # Targeted retrieval is activated only for
        # value-creation-model queries.
        prioritize_targeted = (
            "value creation model" in query_lower
        )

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
            top_k,
            prioritize_targeted=prioritize_targeted
        )

        # Explicit visual page-retrieval requests.
        visual_keywords = [
            "visual",
            "image",
            "chart",
            "graph",
            "infographic",
            "diagram",
            "figure",
            "illustration",
            "which pdf page contains",
            "which page contains"
        ]

        is_visual_query = any(
            keyword in query_lower
            for keyword in visual_keywords
        )

        # ------------------------------------------
        # 14A. COMBINE RETRIEVAL RESULTS
        # ------------------------------------------

        if is_visual_query:

            combined_results = (
                visual_results[:3]
                + document_results[:1]
                + table_results[:1]
            )

        else:

            combined_results = (
                document_results
                + table_results
                + visual_results
            )

            combined_results.sort(
                key=lambda item: item["distance"]
            )

        # ------------------------------------------
        # 14B. REMOVE DUPLICATE RECORDS
        # ------------------------------------------

        unique_results = []
        seen = set()

        for result in combined_results:

            identity = (
                result["source_type"],
                result["page_number"],
                result.get("chunk_id")
            )

            if identity not in seen:

                seen.add(identity)
                unique_results.append(result)

        final_results = unique_results[:top_k]

        # ------------------------------------------
        # 14C. DISPLAY RETRIEVAL SUMMARY
        # ------------------------------------------

        print("\n" + "=" * 60)
        print("UNIFIED RETRIEVAL SUMMARY")
        print("=" * 60)

        print("Query:", query)

        print(
            "Query type:",
            "Visual" if is_visual_query else "General"
        )

        print("Document results:", len(document_results))
        print("Table results:", len(table_results))
        print("Visual results:", len(visual_results))
        print("Final combined results:", len(final_results))

        return final_results

    # ----------------------------------------------
    # 15. DISPLAY RESULTS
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
                    "Visual index:",
                    result["visual_index_source"]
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
