import json
from pathlib import Path
from collections import Counter

ROOT = Path(__file__).resolve().parents[2]

FILES = {
    "train": ROOT / "data/training/train.jsonl",
    "validation": ROOT / "data/training/validation.jsonl",
}


def load_data(path):
    with open(path, "r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def audit(name, examples):
    print(f"\n--- {name.upper()} DATASET ---")

    answer_lengths = []
    missing_page = 0
    missing_context = 0
    suspicious_answers = []

    for i, example in enumerate(examples, start=1):
        messages = example["messages"]

        user = messages[1]["content"]
        answer = messages[2]["content"]

        answer_lengths.append(len(answer))

        if "Source: PDF page" not in answer:
            missing_page += 1

        if "Financial record:" not in user:
            missing_context += 1

        if not answer.strip():
            suspicious_answers.append(i)

    print("Examples:", len(examples))
    print("Average answer length:", round(sum(answer_lengths) / len(answer_lengths), 2))
    print("Minimum answer length:", min(answer_lengths))
    print("Maximum answer length:", max(answer_lengths))
    print("Answers without page reference:", missing_page)
    print("Questions without context:", missing_context)
    print("Empty answers:", len(suspicious_answers))


def main():
    for name, path in FILES.items():
        examples = load_data(path)
        audit(name, examples)

    print("\n--- SAMPLE TRAINING EXAMPLES ---")
    examples = load_data(FILES["train"])

    for example in examples[:3]:
        print(json.dumps(example, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()