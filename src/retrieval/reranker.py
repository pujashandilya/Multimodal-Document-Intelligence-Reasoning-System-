
from sentence_transformers import CrossEncoder


class Reranker:

    def __init__(self):

        print("\nLOADING CROSS-ENCODER RERANKER...")

        self.model = CrossEncoder(
            "cross-encoder/ms-marco-MiniLM-L-6-v2",
            device="cpu",
            max_length=512
        )

        print("RERANKER READY")

    def rerank(self, query, results, top_k=5):

        if not results:
            return []

        pairs = []

        for result in results:

            text = result.get("text", "")

            # Include useful structured financial metadata.
            if result.get("source_type") == "financial_table":

                metadata = (
                    f"Metric: {result.get('metric', '')}. "
                    f"Year: {result.get('year', '')}. "
                    f"Value: {result.get('value', '')}. "
                    f"Unit: {result.get('unit', '')}. "
                )

                text = metadata + text

            pairs.append((query, text[:3000]))

        scores = self.model.predict(
            pairs,
            batch_size=8,
            show_progress_bar=False
        )

        reranked_results = []

        for result, score in zip(results, scores):

            updated_result = result.copy()

            updated_result["rerank_score"] = float(score)

            reranked_results.append(updated_result)

        reranked_results.sort(
            key=lambda item: item["rerank_score"],
            reverse=True
        )

        return reranked_results[:top_k]
