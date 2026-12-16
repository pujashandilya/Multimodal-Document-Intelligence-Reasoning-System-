
import json
from pathlib import Path

import faiss
import numpy as np

from src.retrieval.retriever import Retriever


# --------------------------------------------------
# PROJECT PATHS AND CONFIGURATION
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATASET_PATH = (
    PROJECT_ROOT
    / "data"
    / "evaluation"
    / "evaluation_dataset.json"
)

OUTPUT_PATH = (
    PROJECT_ROOT
    / "data"
    / "evaluation"
    / "retrieval_evaluation_results.json"
)

IMAGE_DIR = PROJECT_ROOT / "data" / "processed" / "images"

SECTION_INDEX_PATH = (
    IMAGE_DIR / "visual_section_faiss_index.bin"
)

SECTION_CHUNKS_PATH = (
    IMAGE_DIR / "visual_sections.json"
)

TARGETED_INDEX_PATH = (
    IMAGE_DIR / "visual_targeted_faiss_index.bin"
)

TARGETED_CHUNKS_PATH = (
    IMAGE_DIR / "visual_targeted_chunks.json"
)

TOP_K = 5


# --------------------------------------------------
# SOURCE TYPE MAPPING
# --------------------------------------------------

SOURCE_METHODS = {
    "document": "document",
    "financial_table": "table",
    "visual_page_context": "visual"
}


def normalize_source_type(source_type):

    if source_type == "visual":
        return "visual_page_context"

    return source_type


# --------------------------------------------------
# LOAD DATA
# --------------------------------------------------

def load_dataset():

    with open(DATASET_PATH, "r", encoding="utf-8") as file:
        return json.load(file)


def load_json(path):

    with open(path, "r", encoding="utf-8") as file:
        return json.load(file)


def load_auxiliary_index(index_path, chunks_path):

    if not index_path.exists():
        raise FileNotFoundError(index_path)

    if not chunks_path.exists():
        raise FileNotFoundError(chunks_path)

    index = faiss.read_index(str(index_path))
    chunks = load_json(chunks_path)

    if index.ntotal != len(chunks):
        raise ValueError(
            f"Index and chunk count mismatch: {index_path}"
        )

    print(
        index_path.name,
        "| Vectors:",
        index.ntotal,
        "| Dimension:",
        index.d
    )

    return index, chunks


# --------------------------------------------------
# AUXILIARY FAISS SEARCH
# --------------------------------------------------

def search_auxiliary_index(
    index,
    chunks,
    query_embedding,
    top_k=TOP_K
):

    query_embedding = np.asarray(
        query_embedding,
        dtype=np.float32
    ).reshape(1, -1)

    if query_embedding.shape[1] != index.d:
        raise ValueError(
            "Query embedding dimension does not match FAISS index."
        )

    search_k = min(top_k, index.ntotal)

    distances, indices = index.search(
        query_embedding,
        search_k
    )

    results = []

    for distance, idx in zip(
        distances[0],
        indices[0]
    ):

        if idx < 0:
            continue

        chunk = chunks[int(idx)]

        results.append({
            "source_type": "visual",
            "page_number": chunk["page_number"],
            "chunk_id": chunk["chunk_id"],
            "distance": float(distance)
        })

    return results


# --------------------------------------------------
# EXPECTED SOURCE EVALUATION
# --------------------------------------------------

def evaluate_expected_sources(question, source_results):

    expected_sources = question["expected_sources"]
    source_evaluations = []

    for expected in expected_sources:

        source_type = expected["source_type"]
        expected_page = expected["pdf_page"]

        method = SOURCE_METHODS.get(source_type)

        if method is None:
            raise ValueError(
                f"Unsupported source type: {source_type}"
            )

        retrieved_results = source_results[method]

        matching_results = [
            result
            for result in retrieved_results
            if (
                normalize_source_type(result["source_type"])
                == source_type
                and result["page_number"] == expected_page
            )
        ]

        source_evaluations.append({
            "expected_source_type": source_type,
            "expected_page": expected_page,
            "retrieved_in_top_k": bool(matching_results),
            "matching_chunk_ids": [
                result["chunk_id"]
                for result in matching_results
            ]
        })

    return source_evaluations


# --------------------------------------------------
# UNIFIED RETRIEVAL EVALUATION
# --------------------------------------------------

def evaluate_unified_retrieval(
    expected_sources,
    unified_results
):

    matches = []

    for expected in expected_sources:

        expected_type = expected["source_type"]
        expected_page = expected["pdf_page"]

        found = any(
            normalize_source_type(result["source_type"])
            == expected_type
            and result["page_number"] == expected_page
            for result in unified_results
        )

        matches.append(found)

    return any(matches)


# --------------------------------------------------
# BASELINE RETRIEVAL
# --------------------------------------------------

def build_baseline_unified_results(
    retriever,
    query,
    query_embedding,
    top_k=TOP_K
):
    """
    Reproduce the original pre-reranking retrieval.

    Retrieves top_k candidates from each channel,
    applies the original fusion strategy, deduplicates,
    and returns the original top_k results.
    """

    query_lower = query.lower()

    prioritize_targeted = (
        "value creation model" in query_lower
    )

    document_results = retriever.search_documents(
        query_embedding,
        top_k
    )

    table_results = retriever.search_tables(
        query_embedding,
        top_k
    )

    visual_results = retriever.search_visuals(
        query_embedding,
        top_k,
        prioritize_targeted=prioritize_targeted
    )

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

    return unique_results[:top_k]


# --------------------------------------------------
# VISUAL CHANNEL EVALUATION
# --------------------------------------------------

def get_expected_visual_pages(question):

    pages = [
        source["pdf_page"]
        for source in question["expected_sources"]
        if source["source_type"] == "visual_page_context"
    ]

    return sorted(set(pages))


def evaluate_visual_channel(results, expected_pages):

    retrieved_pages = [
        result["page_number"]
        for result in results
    ]

    matching_pages = [
        page
        for page in expected_pages
        if page in retrieved_pages
    ]

    return {
        "retrieved_pages": retrieved_pages,
        "expected_pages": expected_pages,
        "matching_pages": matching_pages,
        "hit_at_5": bool(matching_pages)
    }


# --------------------------------------------------
# RUN EVALUATION
# --------------------------------------------------

def run_evaluation():

    print("\nLOADING EVALUATION DATASET")

    dataset = load_dataset()
    questions = dataset["questions"]

    print("Total evaluation questions:", len(questions))

    print("\nINITIALIZING RETRIEVAL SYSTEM")

    retriever = Retriever()

    print("\nLOADING ADDITIONAL VISUAL INDEXES")

    section_index, section_chunks = load_auxiliary_index(
        SECTION_INDEX_PATH,
        SECTION_CHUNKS_PATH
    )

    targeted_index, targeted_chunks = load_auxiliary_index(
        TARGETED_INDEX_PATH,
        TARGETED_CHUNKS_PATH
    )

    evaluation_results = []

    total_expected_sources = 0
    retrieved_expected_sources = 0

    baseline_question_hits = 0
    reranked_question_hits = 0

    category_metrics = {}

    visual_metrics = {
        "original_page_index": {"hits": 0, "total": 0},
        "section_index": {"hits": 0, "total": 0},
        "targeted_index": {"hits": 0, "total": 0},
        "combined_visual_union": {"hits": 0, "total": 0}
    }

    potential_false_positive_candidates = []

    # ----------------------------------------------
    # PROCESS EACH QUESTION
    # ----------------------------------------------

    for position, question in enumerate(
        questions,
        start=1
    ):

        question_id = question["question_id"]
        query = question["question"]
        category = question["category"]

        print("\n" + "=" * 70)
        print(f"QUESTION {position}/{len(questions)}")
        print("=" * 70)

        print("ID:", question_id)
        print("Category:", category)
        print("Query:", query)

        # Generate query embedding once.

        query_embedding = retriever.embed_query(query)

        # ------------------------------------------
        # ORIGINAL RETRIEVAL CHANNELS
        # ------------------------------------------

        document_results = retriever.search_documents(
            query_embedding,
            TOP_K
        )

        table_results = retriever.search_tables(
            query_embedding,
            TOP_K
        )

        visual_results = retriever.search_visuals(
            query_embedding,
            TOP_K
        )

        # ------------------------------------------
        # ADDITIONAL VISUAL RETRIEVAL CHANNELS
        # ------------------------------------------

        section_results = search_auxiliary_index(
            section_index,
            section_chunks,
            query_embedding
        )

        targeted_results = search_auxiliary_index(
            targeted_index,
            targeted_chunks,
            query_embedding
        )

        # ------------------------------------------
        # INDEPENDENT SOURCE EVALUATION
        # ------------------------------------------

        source_results = {
            "document": document_results,
            "table": table_results,
            "visual": visual_results
        }

        source_evaluations = evaluate_expected_sources(
            question,
            source_results
        )

        # ------------------------------------------
        # BASELINE VS RERANKED RETRIEVAL
        # ------------------------------------------

        baseline_results = build_baseline_unified_results(
            retriever,
            query,
            query_embedding,
            top_k=TOP_K
        )

        reranked_results = retriever.search(
            query,
            top_k=TOP_K
        )

        baseline_hit = evaluate_unified_retrieval(
            question["expected_sources"],
            baseline_results
        )

        reranked_hit = evaluate_unified_retrieval(
            question["expected_sources"],
            reranked_results
        )

        # ------------------------------------------
        # VISUAL CHANNEL COMPARISON
        # ------------------------------------------

        expected_visual_pages = get_expected_visual_pages(
            question
        )

        visual_comparison = {
            "original_page_index": evaluate_visual_channel(
                visual_results,
                expected_visual_pages
            ),

            "section_index": evaluate_visual_channel(
                section_results,
                expected_visual_pages
            ),

            "targeted_index": evaluate_visual_channel(
                targeted_results,
                expected_visual_pages
            )
        }

        # Combined visual union.

        combined_pages = set(
            result["page_number"]
            for results in [
                visual_results,
                section_results,
                targeted_results
            ]
            for result in results
        )

        combined_visual_hit = any(
            page in combined_pages
            for page in expected_visual_pages
        )

        visual_comparison["combined_visual_union"] = {
            "retrieved_pages": sorted(combined_pages),
            "expected_pages": expected_visual_pages,
            "hit_at_5": combined_visual_hit
        }

        # ------------------------------------------
        # UPDATE SOURCE METRICS
        # ------------------------------------------

        question_source_hits = sum(
            item["retrieved_in_top_k"]
            for item in source_evaluations
        )

        question_source_total = len(source_evaluations)

        total_expected_sources += question_source_total
        retrieved_expected_sources += question_source_hits

        # ------------------------------------------
        # UPDATE BASELINE AND RERANKED METRICS
        # ------------------------------------------

        if baseline_hit:
            baseline_question_hits += 1

        if reranked_hit:
            reranked_question_hits += 1

        if category not in category_metrics:

            category_metrics[category] = {
                "questions": 0,
                "baseline_hits": 0,
                "reranked_hits": 0
            }

        category_metrics[category]["questions"] += 1

        if baseline_hit:
            category_metrics[category]["baseline_hits"] += 1

        if reranked_hit:
            category_metrics[category]["reranked_hits"] += 1

        # ------------------------------------------
        # UPDATE VISUAL METRICS
        # ------------------------------------------

        if expected_visual_pages:

            for method in [
                "original_page_index",
                "section_index",
                "targeted_index",
                "combined_visual_union"
            ]:

                visual_metrics[method]["total"] += 1

                if visual_comparison[method]["hit_at_5"]:
                    visual_metrics[method]["hits"] += 1

        else:

            # Candidates without visual ground truth
            # are not confirmed false positives.

            potential_false_positive_candidates.append({
                "question_id": question_id,
                "question": query,
                "targeted_results": [
                    {
                        "page_number": result["page_number"],
                        "chunk_id": result["chunk_id"],
                        "distance": result["distance"]
                    }
                    for result in targeted_results
                ]
            })

        # ------------------------------------------
        # SAVE QUESTION RESULTS
        # ------------------------------------------

        question_result = {
            "question_id": question_id,
            "category": category,
            "question": query,
            "expected_answer": question["expected_answer"],

            "source_retrieval": source_evaluations,

            "source_recall_at_5": (
                question_source_hits / question_source_total
                if question_source_total
                else 0.0
            ),

            "baseline_unified_hit_at_5": baseline_hit,
            "reranked_unified_hit_at_5": reranked_hit,

            "visual_channel_comparison": visual_comparison,

            "baseline_results": [
                {
                    "rank": rank,
                    "source_type": normalize_source_type(
                        result["source_type"]
                    ),
                    "page_number": result["page_number"],
                    "chunk_id": result["chunk_id"],
                    "distance": result["distance"]
                }
                for rank, result in enumerate(
                    baseline_results,
                    start=1
                )
            ],

            "reranked_results": [
                {
                    "rank": rank,
                    "source_type": normalize_source_type(
                        result["source_type"]
                    ),
                    "page_number": result["page_number"],
                    "chunk_id": result["chunk_id"],
                    "distance": result["distance"],
                    "rerank_score": result.get("rerank_score")
                }
                for rank, result in enumerate(
                    reranked_results,
                    start=1
                )
            ]
        }

        evaluation_results.append(question_result)

        # ------------------------------------------
        # DISPLAY QUESTION SUMMARY
        # ------------------------------------------

        print("\nBaseline unified retrieval:")
        print("HIT" if baseline_hit else "MISS")

        print("\nReranked unified retrieval:")
        print("HIT" if reranked_hit else "MISS")

        if expected_visual_pages:

            print("\nVisual retrieval comparison:")

            for method, result in visual_comparison.items():

                print(
                    method,
                    "|",
                    "HIT" if result["hit_at_5"] else "MISS",
                    "| Retrieved pages:",
                    result["retrieved_pages"]
                )

        else:

            print(
                "\nNo visual ground-truth page for this question."
            )

    # --------------------------------------------------
    # CALCULATE FINAL METRICS
    # --------------------------------------------------

    source_recall = (
        retrieved_expected_sources / total_expected_sources
        if total_expected_sources
        else 0.0
    )

    baseline_recall = (
        baseline_question_hits / len(questions)
        if questions
        else 0.0
    )

    reranked_recall = (
        reranked_question_hits / len(questions)
        if questions
        else 0.0
    )

    visual_summary = {}

    for method, metrics in visual_metrics.items():

        hits = metrics["hits"]
        total = metrics["total"]

        visual_summary[method] = {
            "hits": hits,
            "total": total,
            "question_hit_rate_at_5": round(
                hits / total,
                4
            ) if total else 0.0
        }

    # --------------------------------------------------
    # SAVE RESULTS
    # --------------------------------------------------

    final_output = {
        "evaluation_name": dataset["dataset_name"],
        "top_k": TOP_K,
        "total_questions": len(questions),

        "metrics": {
            "independent_source_recall_at_5": round(
                source_recall,
                4
            ),

            "retrieved_expected_sources": retrieved_expected_sources,
            "total_expected_sources": total_expected_sources,

            "baseline_unified_hit_rate_at_5": round(
                baseline_recall,
                4
            ),

            "baseline_unified_hits": baseline_question_hits,

            "reranked_unified_hit_rate_at_5": round(
                reranked_recall,
                4
            ),

            "reranked_unified_hits": reranked_question_hits,

            "reranking_change_in_hits": (
                reranked_question_hits - baseline_question_hits
            )
        },

        "visual_channel_metrics": visual_summary,

        "potential_false_positive_candidates": (
            potential_false_positive_candidates
        ),

        "category_metrics": category_metrics,

        "question_results": evaluation_results
    }

    OUTPUT_PATH.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    with open(
        OUTPUT_PATH,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            final_output,
            file,
            indent=4,
            ensure_ascii=False
        )

    # --------------------------------------------------
    # DISPLAY FINAL SUMMARY
    # --------------------------------------------------

    print("\n" + "=" * 70)
    print("RETRIEVAL EVALUATION COMPLETED")
    print("=" * 70)

    print(
        "Independent source Recall@5:",
        f"{source_recall * 100:.2f}%"
    )

    print(
        "Expected sources retrieved:",
        f"{retrieved_expected_sources}/{total_expected_sources}"
    )

    print(
        "Baseline unified hit rate@5:",
        f"{baseline_recall * 100:.2f}%"
    )

    print(
        "Baseline question hits:",
        f"{baseline_question_hits}/{len(questions)}"
    )

    print(
        "Reranked unified hit rate@5:",
        f"{reranked_recall * 100:.2f}%"
    )

    print(
        "Reranked question hits:",
        f"{reranked_question_hits}/{len(questions)}"
    )

    print(
        "Change in question hits:",
        reranked_question_hits - baseline_question_hits
    )

    print("\nVISUAL CHANNEL COMPARISON")

    for method, metrics in visual_summary.items():

        print(
            f"{method}: "
            f"{metrics['hits']}/{metrics['total']} "
            f"({metrics['question_hit_rate_at_5'] * 100:.2f}%)"
        )

    print(
        "\nQuestions without visual ground truth:",
        len(potential_false_positive_candidates)
    )

    print("\nCATEGORY-WISE COMPARISON")

    for category, metrics in category_metrics.items():

        print(
            f"{category}: "
            f"Baseline {metrics['baseline_hits']}/"
            f"{metrics['questions']} | "
            f"Reranked {metrics['reranked_hits']}/"
            f"{metrics['questions']}"
        )

    print("\nResults saved to:")
    print(OUTPUT_PATH)


# --------------------------------------------------
# MAIN
# --------------------------------------------------

if __name__ == "__main__":

    run_evaluation()
