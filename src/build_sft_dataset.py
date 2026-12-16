
import json
from pathlib import Path


# ------------------------------------------
# PROJECT PATHS
# ------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[1]

SOURCE_FILE = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "table_chunks.json"
)

TRAIN_FILE = (
    PROJECT_ROOT
    / "data"
    / "training"
    / "train.jsonl"
)

VALIDATION_FILE = (
    PROJECT_ROOT
    / "data"
    / "training"
    / "validation.jsonl"
)


# ------------------------------------------
# DATASET CONFIGURATION
# ------------------------------------------

VALIDATION_YEARS = {
    "2023-24"
}

# Exclude the exact evaluation facts to avoid
# training on the answers used in evaluation.
EXCLUDED_EVALUATION_FACTS = {
    ("Net revenues", "2025-26"),
    ("Net interest income", "2025-26"),
    ("Net revenues", "2024-25")
}


SYSTEM_PROMPT = (
    "You are a financial document question-answering assistant. "
    "Answer using only the supplied financial record. "
    "Do not invent values or units. "
    "Preserve the financial year and units accurately. "
    "If the required information is missing, say that it "
    "is not available in the supplied record."
)


# ------------------------------------------
# LOAD SOURCE DATA
# ------------------------------------------

def load_source_data():

    if not SOURCE_FILE.exists():
        raise FileNotFoundError(
            f"Source file not found: {SOURCE_FILE}"
        )

    with open(
        SOURCE_FILE,
        "r",
        encoding="utf-8"
    ) as file:

        data = json.load(file)

    if not isinstance(data, list):
        raise ValueError(
            "Expected table_chunks.json to contain a JSON list."
        )

    print("Loaded table records:", len(data))

    return data


# ------------------------------------------
# CREATE ONE TRAINING EXAMPLE
# ------------------------------------------

def create_example(record):

    metric = str(record["metric"]).strip()
    year = str(record["year"]).strip()
    value = str(record["value"]).strip()
    unit = str(record["unit"]).strip()

    page_number = record.get("page_number")

    question = (
        f"What was HDFC Bank's {metric.lower()} "
        f"in FY {year}?"
    )

    context = str(record["text"]).strip()

    user_message = (
        f"Financial record:\n"
        f"{context}\n\n"
        f"Question: {question}\n\n"
        f"Answer using only this record."
    )

    answer = (
        f"HDFC Bank's {metric.lower()} "
        f"in FY {year} was {value} {unit}."
    )

    if page_number is not None:
        answer += (
            f" Source: PDF page {page_number}."
        )

    return {
        "messages": [
            {
                "role": "system",
                "content": SYSTEM_PROMPT
            },
            {
                "role": "user",
                "content": user_message
            },
            {
                "role": "assistant",
                "content": answer
            }
        ]
    }


# ------------------------------------------
# BUILD TRAINING AND VALIDATION DATASETS
# ------------------------------------------

def build_datasets(records):

    training_examples = []
    validation_examples = []

    skipped_evaluation = 0
    skipped_invalid = 0

    for record in records:

        required_fields = [
            "metric",
            "year",
            "value",
            "unit",
            "text"
        ]

        if not all(
            field in record
            and record[field] is not None
            and str(record[field]).strip()
            for field in required_fields
        ):

            skipped_invalid += 1
            continue

        metric = str(record["metric"]).strip()
        year = str(record["year"]).strip()

        # Exclude exact evaluation facts.
        if (metric, year) in EXCLUDED_EVALUATION_FACTS:

            skipped_evaluation += 1
            continue

        example = create_example(record)

        if year in VALIDATION_YEARS:

            validation_examples.append(example)

        else:

            training_examples.append(example)

    return (
        training_examples,
        validation_examples,
        skipped_evaluation,
        skipped_invalid
    )


# ------------------------------------------
# SAVE JSONL FILES
# ------------------------------------------

def save_jsonl(examples, output_file):

    output_file.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    with open(
        output_file,
        "w",
        encoding="utf-8"
    ) as file:

        for example in examples:

            file.write(
                json.dumps(
                    example,
                    ensure_ascii=False
                ) + "\n"
            )


# ------------------------------------------
# MAIN
# ------------------------------------------

def main():

    print("\nBUILDING SUPERVISED FINE-TUNING DATASET")

    records = load_source_data()

    (
        training_examples,
        validation_examples,
        skipped_evaluation,
        skipped_invalid
    ) = build_datasets(records)

    if not training_examples:
        raise ValueError(
            "Training dataset is empty."
        )

    if not validation_examples:
        raise ValueError(
            "Validation dataset is empty. "
            "Check VALIDATION_YEARS."
        )

    save_jsonl(
        training_examples,
        TRAIN_FILE
    )

    save_jsonl(
        validation_examples,
        VALIDATION_FILE
    )

    print("\nDATASET GENERATION COMPLETED")

    print(
        "Training examples:",
        len(training_examples)
    )

    print(
        "Validation examples:",
        len(validation_examples)
    )

    print(
        "Excluded evaluation examples:",
        skipped_evaluation
    )

    print(
        "Skipped invalid records:",
        skipped_invalid
    )

    print("\nSaved files:")

    print(TRAIN_FILE)
    print(VALIDATION_FILE)


if __name__ == "__main__":
    main()
