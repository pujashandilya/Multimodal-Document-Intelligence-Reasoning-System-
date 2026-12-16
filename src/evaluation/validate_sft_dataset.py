
import json
from pathlib import Path
from collections import Counter


ROOT = Path(__file__).resolve().parents[2]

TRAIN_FILE = ROOT / "data/training/train.jsonl"
VALIDATION_FILE = ROOT / "data/training/validation.jsonl"


def load_jsonl(path):

    examples = []

    with open(path, "r", encoding="utf-8") as file:

        for line_number, line in enumerate(file, start=1):

            if not line.strip():
                continue

            try:
                examples.append(json.loads(line))
            except json.JSONDecodeError as error:
                raise ValueError(
                    f"Invalid JSON in {path}, line {line_number}: {error}"
                )

    return examples


def validate_examples(examples, name):

    errors = []
    signatures = []

    for i, example in enumerate(examples, start=1):

        messages = example.get("messages")

        if not isinstance(messages, list) or len(messages) != 3:
            errors.append(f"{name} example {i}: invalid messages structure")
            continue

        roles = [message.get("role") for message in messages]

        if roles != ["system", "user", "assistant"]:
            errors.append(f"{name} example {i}: invalid message roles")
            continue

        if not all(
            isinstance(message.get("content"), str)
            and message["content"].strip()
            for message in messages
        ):
            errors.append(f"{name} example {i}: empty or invalid content")
            continue

        signatures.append(
            (
                messages[1]["content"],
                messages[2]["content"]
            )
        )

    duplicates = len(signatures) - len(set(signatures))

    print(f"\n{name}")
    print("Examples:", len(examples))
    print("Duplicate examples:", duplicates)

    return errors, signatures


def main():

    print("VALIDATING SFT DATASETS")

    train = load_jsonl(TRAIN_FILE)
    validation = load_jsonl(VALIDATION_FILE)

    train_errors, train_signatures = validate_examples(
        train, "TRAINING DATASET"
    )

    validation_errors, validation_signatures = validate_examples(
        validation, "VALIDATION DATASET"
    )

    overlap = (
        set(train_signatures)
        & set(validation_signatures)
    )

    errors = train_errors + validation_errors

    print("\nDATASET SUMMARY")
    print("Training examples:", len(train))
    print("Validation examples:", len(validation))
    print("Train-validation overlap:", len(overlap))

    if errors:
        print("\nVALIDATION FAILED")

        for error in errors:
            print(error)

        raise SystemExit(1)

    if overlap:
        print("\nVALIDATION FAILED: duplicate examples across splits")
        raise SystemExit(1)

    if not train or not validation:
        raise SystemExit("A dataset split is empty.")

    print("\nSTRUCTURAL VALIDATION PASSED")


if __name__ == "__main__":
    main()
