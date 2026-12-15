
import json
from pathlib import Path

import pdfplumber


PDF_PATH = "data/raw/sample.pdf"
PDF_PAGE = 234

OUTPUT_DIR = Path("data/processed")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Approximate horizontal centers of the 10 financial-year columns.
VALUE_COLUMN_CENTERS = [
    281, 364, 446, 530,
    695, 780, 868, 950, 1035, 1119
]

FINANCIAL_YEARS = [
    "2016-17",
    "2017-18",
    "2018-19",
    "2019-20",
    "2020-21",
    "2021-22",
    "2022-23",
    "2023-24",
    "2024-25",
    "2025-26"
]

ROW_TOLERANCE = 2.5
MAX_COLUMN_DISTANCE = 35


def group_words_into_rows(words):

    rows = []

    for word in sorted(
        words,
        key=lambda w: (w["top"], w["x0"])
    ):

        matched_row = None

        for row in rows:

            if abs(row["top"] - word["top"]) <= ROW_TOLERANCE:
                matched_row = row
                break

        if matched_row is None:

            matched_row = {
                "top": word["top"],
                "words": []
            }

            rows.append(matched_row)

        matched_row["words"].append(word)

    return sorted(rows, key=lambda row: row["top"])


def assign_value_column(word):

    center_x = (
        word["x0"] + word["x1"]
    ) / 2

    distances = [
        abs(center_x - center)
        for center in VALUE_COLUMN_CENTERS
    ]

    nearest = min(
        range(len(distances)),
        key=lambda i: distances[i]
    )

    if distances[nearest] > MAX_COLUMN_DISTANCE:
        return None

    return nearest


def reconstruct_table(words):

    grouped_rows = group_words_into_rows(words)

    extracted_rows = []

    for row in grouped_rows:

        cells = [
            [] for _ in range(11)
        ]

        for word in sorted(
            row["words"],
            key=lambda w: w["x0"]
        ):

            # First column contains metric names.
            if word["x0"] < 200:

                cells[0].append(
                    word["text"]
                )

            else:

                column = assign_value_column(word)

                if column is not None:

                    cells[column + 1].append(
                        word["text"]
                    )

        metric = " ".join(cells[0]).strip()

        values = [
            " ".join(cell).strip()
            for cell in cells[1:]
        ]

        # Ignore page decorations and unrelated text.
        if not metric:
            continue

        if not any(values):
            continue

        # Remove footnotes and explanatory text.
        if metric[0].isdigit():
            continue

        if "per share information" in metric.lower():
            continue


        extracted_rows.append({
            "metric": metric,
            "values": {
                year: values[index]
                for index, year in enumerate(
                    FINANCIAL_YEARS
                )
            },
            "source_y": round(row["top"], 2)
        })

    return extracted_rows


def main():

    with pdfplumber.open(PDF_PATH) as pdf:

        page = pdf.pages[PDF_PAGE - 1]

        words = page.extract_words(
            x_tolerance=2,
            y_tolerance=3
        )

        # Financial table region.
        table_words = [
            word
            for word in words
            if 165 <= word["top"] <= 620
            and word["x0"] < 1160
        ]

        records = reconstruct_table(
            table_words
        )

        output = {
            "table_title": "10 Year Financial Highlights",
            "source_document": Path(PDF_PATH).name,
            "pdf_page": PDF_PAGE,
            "printed_pages": [238, 239],
            "financial_years": FINANCIAL_YEARS,
            "row_count": len(records),
            "rows": records
        }

        output_path = (
            OUTPUT_DIR /
            "financial_highlights_page234.json"
        )

        with output_path.open(
            "w",
            encoding="utf-8"
        ) as file:

            json.dump(
                output,
                file,
                ensure_ascii=False,
                indent=2
            )

        image_path = (
            OUTPUT_DIR /
            "financial_highlights_page234.png"
        )

        page.to_image(
            resolution=150
        ).save(str(image_path))

        print("=" * 70)
        print("FINANCIAL TABLE EXTRACTION")
        print("=" * 70)

        print("PDF Page:", PDF_PAGE)
        print("Extracted rows:", len(records))

        for record in records:

            print("\nMetric:", record["metric"])

            print(
                list(record["values"].values())
            )

        print("\nSaved JSON:", output_path)
        print("Saved image:", image_path)


if __name__ == "__main__":
    main()
