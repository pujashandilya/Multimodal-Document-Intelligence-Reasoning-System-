import json
import re
import time
from pathlib import Path

from src.retrieval.retriever import Retriever
from src.llm.generator import AnswerGenerator


ROOT = Path(__file__).resolve().parents[2]

DATASET_FILE = ROOT / "data/evaluation/evaluation_dataset.json"
OUTPUT_FILE = ROOT / "data/evaluation/answer_evaluation_results.json"

TOP_K = 5


def normalize(text):
    return re.sub(r"\s+", " ", text.lower()).strip()


def extract_numbers(text):
    return re.findall(r"\d[\d,]*(?:\.\d+)?", text)


def evaluate_answer(answer, item):
    expected = item["expected_answer"]
    answer_type = item["answer_type"]

    normalized_answer = normalize(answer)

    if answer_type == "exact_value":
        expected_numbers = extract_numbers(expected)
        actual_numbers = extract_numbers(answer)

        return (
            bool(expected_numbers)
            and all(number in actual_numbers for number in expected_numbers)
            and "2025-26" in normalized_answer
            and "crore" in normalized_answer
        )

    if answer_type == "comparison":
        expected_numbers = extract_numbers(expected)
        actual_numbers = extract_numbers(answer)

        return (
            len(expected_numbers) >= 2
            and all(number in actual_numbers for number in expected_numbers)
            and "2024-25" in normalized_answer
            and "2025-26" in normalized_answer
            and "increase" in normalized_answer
        )

    if answer_type == "source_page":
        expected_page = str(
            item["expected_sources"][0]["pdf_page"]
        )
        actual_pages = extract_numbers(answer)

        return expected_page in actual_pages

    if item["question_id"] == "EVAL005":
        required = [
            "customer focus",
            "operational excellence",
            "product leadership",
            "people",
            "sustainability"
        ]
        return all(term in normalized_answer for term in required)

    if item["question_id"] == "EVAL007":
        required = [
            "electric vehicle",
            "garbage collection",
            "auto",
            "truck"
        ]
        return all(term in normalized_answer for term in required)

    return False


def evaluate_citations(contexts, expected_sources):
    retrieved_pages = {
        str(context.get("page_number"))
        for context in contexts
        if context.get("page_number") is not None
    }

    expected_pages = {
        str(source["pdf_page"])
        for source in expected_sources
    }

    return {
        "correct": bool(expected_pages & retrieved_pages),
        "expected_pages": sorted(expected_pages),
        "retrieved_pages": sorted(retrieved_pages)
    }


def evaluate_evidence(contexts, expected_evidence):
    context_text = " ".join(
        str(context.get("text", ""))
        for context in contexts
    ).lower()

    # Lexical evidence coverage, not semantic entailment.
    words = set(re.findall(r"\b[a-z0-9]+\b", expected_evidence.lower()))
    meaningful_words = {
        word for word in words
        if len(word) > 3
    }

    if not meaningful_words:
        return 0.0

    matched = sum(
        1 for word in meaningful_words
        if word in context_text
    )

    return round(matched / len(meaningful_words), 4)


def main():
    with open(DATASET_FILE, "r", encoding="utf-8") as file:
        dataset = json.load(file)

    questions = dataset["questions"]

    print("INITIALIZING RETRIEVAL SYSTEM")
    retriever = Retriever()

    print("\nINITIALIZING ANSWER GENERATOR")
    generator = AnswerGenerator()

    results = []

    for index, item in enumerate(questions, start=1):
        question = item["question"]

        print("\n" + "=" * 65)
        print(f"QUESTION {index}/{len(questions)}: {item['question_id']}")
        print(question)

        retrieval_start = time.perf_counter()

        contexts = retriever.search(
            query=question,
            top_k=TOP_K
        )

        retrieval_time = time.perf_counter() - retrieval_start

        if not contexts:
            print("No contexts retrieved.")
            results.append({
                "question_id": item["question_id"],
                "answer": "",
                "answer_correct": False,
                "citation_correct": False,
                "evidence_coverage": 0.0,
                "retrieval_time_seconds": round(retrieval_time, 4),
                "generation_time_seconds": None
            })
            continue

        generation_start = time.perf_counter()

        answer = generator.generate_answer(
            query=question,
            contexts=contexts
        )

        generation_time = time.perf_counter() - generation_start

        answer_correct = evaluate_answer(answer, item)

        citation_result = evaluate_citations(
            contexts,
            item["expected_sources"]
        )

        evidence_coverage = evaluate_evidence(
            contexts,
            item["evidence"]
        )

        result = {
            "question_id": item["question_id"],
            "category": item["category"],
            "question": question,
            "expected_answer": item["expected_answer"],
            "generated_answer": answer,
            "answer_correct": answer_correct,
            "citation_correct": citation_result["correct"],
            "citation_details": citation_result,
            "evidence_coverage": evidence_coverage,
            "retrieved_pages": citation_result["retrieved_pages"],
            "retrieval_time_seconds": round(retrieval_time, 4),
            "generation_time_seconds": round(generation_time, 4)
        }

        results.append(result)

        print("\nEXPECTED:", item["expected_answer"])
        print("GENERATED:", answer)
        print("ANSWER CORRECT:", answer_correct)
        print("CITATION CORRECT:", citation_result["correct"])
        print("EVIDENCE COVERAGE:", evidence_coverage)

    total = len(results)

    answer_hits = sum(r["answer_correct"] for r in results)
    citation_hits = sum(r["citation_correct"] for r in results)

    average_evidence = (
        sum(r["evidence_coverage"] for r in results) / total
        if total else 0
    )

    average_retrieval = (
        sum(r["retrieval_time_seconds"] for r in results) / total
        if total else 0
    )

    generated_times = [
        r["generation_time_seconds"]
        for r in results
        if r["generation_time_seconds"] is not None
    ]

    average_generation = (
        sum(generated_times) / len(generated_times)
        if generated_times else 0
    )

    report = {
        "evaluation_name": "Phase 13 RAG Answer Evaluation",
        "total_questions": total,
        "answer_correct": answer_hits,
        "answer_accuracy": round(answer_hits / total, 4) if total else 0,
        "citation_correct": citation_hits,
        "citation_accuracy": round(citation_hits / total, 4) if total else 0,
        "average_lexical_evidence_coverage": round(average_evidence, 4),
        "average_retrieval_time_seconds": round(average_retrieval, 4),
        "average_generation_time_seconds": round(average_generation, 4),
        "results": results
    }

    OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)

    with open(OUTPUT_FILE, "w", encoding="utf-8") as file:
        json.dump(report, file, indent=4, ensure_ascii=False)

    print("\n" + "=" * 65)
    print("PHASE 13 ANSWER EVALUATION SUMMARY")
    print("=" * 65)
    print(f"Answer accuracy: {answer_hits}/{total}")
    print(f"Citation accuracy: {citation_hits}/{total}")
    print(f"Average lexical evidence coverage: {average_evidence:.2%}")
    print(f"Average retrieval time: {average_retrieval:.2f}s")
    print(f"Average generation time: {average_generation:.2f}s")
    print("\nResults saved to:", OUTPUT_FILE)


if __name__ == "__main__":
    main()