import json
from pathlib import Path

import pdfplumber


class PDFTableExtractor:
    """
    Extract conventional PDF tables and reconstruct configured
    financial tables using PDF word coordinates.
    """

    # ==================================================
    # 1. FINANCIAL TABLE CONFIGURATIONS
    # ==================================================

    TABLE_LAYOUTS = {
        "financial_highlights_2025_26": {
            "page_number": 234,
            "table_title": "10 Year Financial Highlights",
            "printed_pages": [238, 239],
            "unit": "₹ crore unless otherwise specified",

            "financial_years": [
                "2016-17", "2017-18", "2018-19",
                "2019-20", "2020-21", "2021-22",
                "2022-23", "2023-24", "2024-25",
                "2025-26"
            ],

            "value_column_centers": [
                281, 364, 446, 530,
                695, 780, 868, 950, 1035, 1119
            ],

            "top_boundary": 165,
            "bottom_boundary": 620,
            "max_x": 1160,
            "metric_x_max": 200,

            "row_tolerance": 2.5,
            "column_tolerance": 35
        }
    }

    # ==================================================
    # 2. INITIALIZATION
    # ==================================================

    def __init__(self, pdf_path):

        self.pdf_path = Path(pdf_path)

        if not self.pdf_path.is_file():
            raise FileNotFoundError(
                f"PDF file not found: {self.pdf_path}"
            )

        if self.pdf_path.suffix.lower() != ".pdf":
            raise ValueError(
                "Input file must be a PDF."
            )

    # ==================================================
    # 3. CONVENTIONAL PDF TABLE EXTRACTION
    # ==================================================

    def extract_tables(self):

        extracted_tables = []

        with pdfplumber.open(self.pdf_path) as pdf:

            for page_number, page in enumerate(
                pdf.pages,
                start=1
            ):

                try:
                    tables = page.extract_tables()

                except Exception as exc:
                    print(
                        f"Warning: Page {page_number}: {exc}"
                    )
                    continue

                for table_number, table in enumerate(
                    tables or [],
                    start=1
                ):

                    if not table:
                        continue

                    rows = []

                    for row in table:

                        if not row:
                            continue

                        cleaned_row = [
                            cell.strip()
                            if isinstance(cell, str)
                            else cell
                            for cell in row
                        ]

                        if any(
                            cell is not None
                            and str(cell).strip()
                            for cell in cleaned_row
                        ):
                            rows.append(cleaned_row)

                    if not rows:
                        continue

                    extracted_tables.append({

                        "table_id": (
                            f"page_{page_number}_table_"
                            f"{table_number}"
                        ),

                        "source_document": self.pdf_path.name,

                        "page_number": page_number,

                        "table_number_on_page": table_number,

                        "row_count": len(rows),

                        "column_count": max(
                            len(row) for row in rows
                        ),

                        "rows": rows
                    })

        return extracted_tables

    # ==================================================
    # 4. GROUP WORDS INTO ROWS
    # ==================================================

    @staticmethod
    def group_words_into_rows(
        words,
        tolerance=2.5
    ):

        rows = []

        for word in sorted(
            words,
            key=lambda item: (
                item["top"],
                item["x0"]
            )
        ):

            matched_row = None

            for row in rows:

                if abs(
                    row["top"] - word["top"]
                ) <= tolerance:

                    matched_row = row
                    break

            if matched_row is None:

                matched_row = {
                    "top": word["top"],
                    "words": []
                }

                rows.append(matched_row)

            matched_row["words"].append(word)

        return sorted(
            rows,
            key=lambda row: row["top"]
        )

    # ==================================================
    # 5. VALIDATE TABLE LAYOUT
    # ==================================================

    @staticmethod
    def validate_layout(layout):

        required_fields = [
            "page_number",
            "financial_years",
            "value_column_centers",
            "top_boundary",
            "bottom_boundary",
            "max_x",
            "metric_x_max"
        ]

        missing_fields = [
            field for field in required_fields
            if field not in layout
        ]

        if missing_fields:
            raise ValueError(
                f"Missing layout fields: {missing_fields}"
            )

        years = layout["financial_years"]
        centers = layout["value_column_centers"]

        if not isinstance(years, list) or not years:
            raise ValueError(
                "Financial years must be a non-empty list."
            )

        if len(years) != len(set(years)):
            raise ValueError(
                "Duplicate financial years detected."
            )

        if not isinstance(centers, list) or not centers:
            raise ValueError(
                "Column centers must be a non-empty list."
            )

        if len(years) != len(centers):
            raise ValueError(
                "Number of years must match number of columns."
            )

        if not isinstance(layout["page_number"], int):
            raise ValueError(
                "Page number must be an integer."
            )

        if layout["page_number"] < 1:
            raise ValueError(
                "PDF page numbers start from 1."
            )

        if (
            layout["top_boundary"]
            >= layout["bottom_boundary"]
        ):
            raise ValueError(
                "Invalid table boundaries."
            )

    # ==================================================
    # 6. ASSIGN WORD TO FINANCIAL YEAR COLUMN
    # ==================================================

    @staticmethod
    def assign_value_column(
        word,
        column_centers,
        max_distance=35
    ):

        center_x = (
            word["x0"] + word["x1"]
        ) / 2

        distances = [
            abs(center_x - center)
            for center in column_centers
        ]

        nearest = min(
            range(len(distances)),
            key=lambda index: distances[index]
        )

        if distances[nearest] > max_distance:
            return None

        return nearest

    # ==================================================
    # 7. FINANCIAL TABLE RECONSTRUCTION
    # ==================================================

    def extract_financial_highlights(
        self,
        page_number=None,
        layout_name="financial_highlights_2025_26",
        layout=None
    ):
        """
        Extract a financial table using a configured layout.

        Use layout_name for a predefined layout.

        Use layout for a custom layout dictionary.

        page_number is retained for backward compatibility.
        """

        # Select layout.
        if layout is None:

            if layout_name not in self.TABLE_LAYOUTS:
                raise ValueError(
                    f"Unknown layout: {layout_name}. "
                    f"Available layouts: "
                    f"{list(self.TABLE_LAYOUTS.keys())}"
                )

            selected_layout = dict(
                self.TABLE_LAYOUTS[layout_name]
            )

        else:
            selected_layout = dict(layout)

        # Optional page override.
        if page_number is not None:
            selected_layout["page_number"] = page_number

        self.validate_layout(selected_layout)

        page_number = selected_layout["page_number"]

        years = selected_layout["financial_years"]

        column_centers = selected_layout[
            "value_column_centers"
        ]

        with pdfplumber.open(self.pdf_path) as pdf:

            if page_number > len(pdf.pages):
                raise ValueError(
                    f"Invalid PDF page: {page_number}. "
                    f"Document has {len(pdf.pages)} pages."
                )

            page = pdf.pages[page_number - 1]

            words = page.extract_words(
                x_tolerance=2,
                y_tolerance=3
            )

            table_words = [
                word
                for word in words
                if (
                    selected_layout["top_boundary"]
                    <= word["top"]
                    <= selected_layout["bottom_boundary"]
                )
                and word["x0"] < selected_layout["max_x"]
            ]

            grouped_rows = self.group_words_into_rows(
                table_words,
                tolerance=selected_layout.get(
                    "row_tolerance", 2.5
                )
            )

            records = []

            for row in grouped_rows:

                cells = [
                    [] for _ in range(len(years) + 1)
                ]

                for word in sorted(
                    row["words"],
                    key=lambda item: item["x0"]
                ):

                    # Metric name column.
                    if word["x0"] < selected_layout[
                        "metric_x_max"
                    ]:

                        cells[0].append(word["text"])

                    else:

                        column = self.assign_value_column(
                            word,
                            column_centers,
                            selected_layout.get(
                                "column_tolerance", 35
                            )
                        )

                        if column is not None:
                            cells[column + 1].append(
                                word["text"]
                            )

                metric = " ".join(
                    cells[0]
                ).strip()

                values = [
                    " ".join(cell).strip()
                    for cell in cells[1:]
                ]

                if not metric or not any(values):
                    continue

                # Remove explanatory footnotes.
                if metric[0].isdigit():
                    continue

                if "per share information" in metric.lower():
                    continue

                records.append({

                    "metric": metric,

                    "values": {
                        year: values[index]
                        for index, year in enumerate(years)
                    },

                    "source_y": round(
                        row["top"], 2
                    )
                })

            return {

                "table_id": (
                    f"financial_highlights_page_{page_number}"
                ),

                "table_title": selected_layout.get(
                    "table_title",
                    "Financial Highlights"
                ),

                "source_document": self.pdf_path.name,

                "pdf_page": page_number,

                "printed_pages": selected_layout.get(
                    "printed_pages", []
                ),

                "unit": selected_layout.get(
                    "unit",
                    "Not specified"
                ),

                "financial_years": years,

                "row_count": len(records),

                "rows": records
            }

    # ==================================================
    # 8. VALIDATE CONVENTIONAL TABLES
    # ==================================================

    @staticmethod
    def validate_conventional_tables(tables):

        errors = []
        warnings = []

        if not isinstance(tables, list):
            return {
                "valid": False,
                "errors": [
                    "Conventional tables must be a list."
                ],
                "warnings": []
            }

        if not tables:
            warnings.append(
                "No conventional tables were extracted."
            )

        for index, table in enumerate(
            tables,
            start=1
        ):

            if not isinstance(table, dict):
                errors.append(
                    f"Table {index}: Invalid table structure."
                )
                continue

            required_fields = [
                "table_id",
                "source_document",
                "page_number",
                "row_count",
                "column_count",
                "rows"
            ]

            for field in required_fields:

                if field not in table:
                    errors.append(
                        f"Table {index}: Missing field {field}."
                    )

            rows = table.get("rows", [])

            if not isinstance(rows, list) or not rows:
                errors.append(
                    f"Table {index}: No rows found."
                )
                continue

            if table.get("row_count") != len(rows):
                errors.append(
                    f"Table {index}: Row count mismatch."
                )

            if not all(
                isinstance(row, list)
                for row in rows
            ):
                errors.append(
                    f"Table {index}: Invalid row format."
                )
                continue

            actual_columns = max(
                (len(row) for row in rows),
                default=0
            )

            if table.get("column_count") != actual_columns:
                warnings.append(
                    f"Table {index}: Column count metadata "
                    "does not match extracted rows."
                )

        return {
            "valid": len(errors) == 0,
            "errors": errors,
            "warnings": warnings
        }

    # ==================================================
    # 9. VALIDATE FINANCIAL TABLE
    # ==================================================

    @staticmethod
    def validate_financial_highlights(data):

        errors = []
        warnings = []

        if not isinstance(data, dict):
            return {
                "valid": False,
                "errors": [
                    "Financial data must be a dictionary."
                ],
                "warnings": []
            }

        required_fields = [
            "table_id",
            "table_title",
            "source_document",
            "pdf_page",
            "financial_years",
            "row_count",
            "rows"
        ]

        for field in required_fields:

            if field not in data:
                errors.append(
                    f"Missing required field: {field}"
                )

        if errors:
            return {
                "valid": False,
                "errors": errors,
                "warnings": warnings
            }

        years = data["financial_years"]
        rows = data["rows"]

        if not isinstance(years, list) or not years:

            errors.append(
                "Financial years must be a non-empty list."
            )
            years = []

        elif len(years) != len(set(years)):

            errors.append(
                "Duplicate financial years detected."
            )

        if not isinstance(rows, list) or not rows:

            errors.append(
                "No financial metric rows were extracted."
            )
            rows = []

        for row_number, row in enumerate(
            rows,
            start=1
        ):

            if not isinstance(row, dict):

                errors.append(
                    f"Row {row_number}: Invalid row structure."
                )
                continue

            metric = row.get("metric")

            if not isinstance(metric, str) or not metric.strip():

                errors.append(
                    f"Row {row_number}: Invalid metric name."
                )

            values = row.get("values")

            if not isinstance(values, dict):

                errors.append(
                    f"Row {row_number}: Values must be a dictionary."
                )
                continue

            missing_years = [
                year for year in years
                if year not in values
            ]

            extra_years = [
                year for year in values
                if year not in years
            ]

            if missing_years:

                errors.append(
                    f"Row {row_number} ({metric}): "
                    f"Missing years: {missing_years}"
                )

            if extra_years:

                errors.append(
                    f"Row {row_number} ({metric}): "
                    f"Unexpected years: {extra_years}"
                )

            if len(values) != len(years):

                errors.append(
                    f"Row {row_number} ({metric}): "
                    f"Expected {len(years)} values, "
                    f"found {len(values)}."
                )

            for year in years:

                value = values.get(year)

                if value is None or (
                    isinstance(value, str)
                    and not value.strip()
                ):

                    errors.append(
                        f"Row {row_number} ({metric}): "
                        f"Empty value for {year}."
                    )

                elif not isinstance(value, str):

                    errors.append(
                        f"Row {row_number} ({metric}): "
                        f"Invalid value type for {year}."
                    )

        if data["row_count"] != len(rows):

            errors.append(
                "row_count does not match actual row count."
            )

        if len(years) != 10:

            warnings.append(
                f"Expected 10 years, found {len(years)}."
            )

        return {
            "valid": len(errors) == 0,
            "errors": errors,
            "warnings": warnings
        }

    # ==================================================
    # 10. CONVENTIONAL TABLE TO TEXT
    # ==================================================

    @staticmethod
    def conventional_tables_to_text(tables):

        output = []

        for table in tables:

            output.append(
                f"TABLE ID: {table['table_id']}"
            )

            output.append(
                f"DOCUMENT: {table['source_document']}"
            )

            output.append(
                f"PDF PAGE: {table['page_number']}"
            )

            output.append("TABLE CONTENT:")

            for row in table["rows"]:

                output.append(
                    " | ".join(
                        str(cell) if cell is not None else ""
                        for cell in row
                    )
                )

            output.append(
                "\n" + "=" * 70 + "\n"
            )

        return "\n".join(output)

    # ==================================================
    # 11. FINANCIAL TABLE TO TEXT
    # ==================================================

    @staticmethod
    def financial_table_to_text(data):

        output = []

        output.append(
            f"TABLE: {data['table_title']}"
        )

        output.append(
            f"DOCUMENT: {data['source_document']}"
        )

        output.append(
            f"PDF PAGE: {data['pdf_page']}"
        )

        output.append(
            f"UNIT: {data['unit']}"
        )

        output.append(
            "FINANCIAL YEARS: "
            + ", ".join(data["financial_years"])
        )

        output.append("")

        for row in data["rows"]:

            output.append(
                f"METRIC: {row['metric']}"
            )

            for year, value in row["values"].items():

                output.append(
                    f"{year}: {value}"
                )

            output.append("")

        return "\n".join(output)

    # ==================================================
    # 12. SAVE JSON
    # ==================================================

    @staticmethod
    def save_to_json(data, output_path):

        output_path = Path(output_path)

        output_path.parent.mkdir(
            parents=True,
            exist_ok=True
        )

        with output_path.open(
            "w",
            encoding="utf-8"
        ) as file:

            json.dump(
                data,
                file,
                ensure_ascii=False,
                indent=2
            )

    # ==================================================
    # 13. SAVE TEXT
    # ==================================================

    @staticmethod
    def save_to_text(text, output_path):

        output_path = Path(output_path)

        output_path.parent.mkdir(
            parents=True,
            exist_ok=True
        )

        with output_path.open(
            "w",
            encoding="utf-8"
        ) as file:

            file.write(text)

    # ==================================================
    # 14. DISPLAY EXTRACTION SUMMARY
    # ==================================================

    @staticmethod
    def print_summary(tables):

        print(
            "\nCONVENTIONAL TABLE EXTRACTION SUMMARY"
        )

        print("=" * 60)

        print(
            "Total conventional tables extracted:",
            len(tables)
        )

        for table in tables[:5]:

            print("\nTable ID:", table["table_id"])

            print("Page:", table["page_number"])

            print(
                "Rows:",
                table["row_count"],
                "| Columns:",
                table["column_count"]
            )

            for row in table["rows"][:3]:
                print(row)

    # ==================================================
    # 15. DISPLAY VALIDATION REPORT
    # ==================================================

    @staticmethod
    def print_validation_report(
        report,
        title="DATA-QUALITY REPORT"
    ):

        print("\n" + "=" * 60)

        print(title)

        print("=" * 60)

        print(
            "Status:",
            "PASSED" if report["valid"] else "FAILED"
        )

        print("Errors:", len(report["errors"]))

        print("Warnings:", len(report["warnings"]))

        for error in report["errors"]:
            print("[ERROR]", error)

        for warning in report["warnings"]:
            print("[WARNING]", warning)


# ==================================================
# 16. MAIN EXECUTION
# ==================================================

if __name__ == "__main__":

    pdf_path = "data/raw/sample.pdf"

    output_dir = Path("data/processed")

    output_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    extractor = PDFTableExtractor(pdf_path)

    # ----------------------------------------------
    # A. CONVENTIONAL TABLE EXTRACTION
    # ----------------------------------------------

    print("\nEXTRACTING CONVENTIONAL TABLES...")

    tables = extractor.extract_tables()

    conventional_report = (
        extractor.validate_conventional_tables(tables)
    )

    extractor.save_to_json(
        tables,
        output_dir / "tables.json"
    )

    conventional_text = (
        extractor.conventional_tables_to_text(tables)
    )

    extractor.save_to_text(
        conventional_text,
        output_dir / "tables_text.txt"
    )

    extractor.print_summary(tables)

    extractor.print_validation_report(
        conventional_report,
        "CONVENTIONAL TABLE VALIDATION"
    )

    if not conventional_report["valid"]:

        raise ValueError(
            "Conventional table validation failed."
        )

    # ----------------------------------------------
    # B. FINANCIAL HIGHLIGHTS EXTRACTION
    # ----------------------------------------------

    print("\nEXTRACTING FINANCIAL HIGHLIGHTS...")

    financial_data = (
        extractor.extract_financial_highlights(
            layout_name="financial_highlights_2025_26"
        )
    )

    print(
        "Financial metrics extracted:",
        financial_data["row_count"]
    )

    extractor.save_to_json(
        financial_data,
        output_dir / "financial_highlights_page234.json"
    )

    financial_text = (
        extractor.financial_table_to_text(
            financial_data
        )
    )

    extractor.save_to_text(
        financial_text,
        output_dir / "financial_highlights_page234.txt"
    )

    # ----------------------------------------------
    # C. FINANCIAL DATA VALIDATION
    # ----------------------------------------------

    financial_report = (
        extractor.validate_financial_highlights(
            financial_data
        )
    )

    extractor.print_validation_report(
        financial_report,
        "FINANCIAL TABLE DATA-QUALITY REPORT"
    )

    if not financial_report["valid"]:

        raise ValueError(
            "Financial table validation failed."
        )

    # ----------------------------------------------
    # D. FINAL SUMMARY
    # ----------------------------------------------

    print("\n" + "=" * 60)

    print("PHASE 9 EXTRACTION SUMMARY")

    print("=" * 60)

    print(
        "Conventional tables:",
        len(tables)
    )

    print(
        "Financial metrics:",
        financial_data["row_count"]
    )

    print(
        "Financial years:",
        len(financial_data["financial_years"])
    )

    print("\nOUTPUT FILES:")

    print(output_dir / "tables.json")

    print(output_dir / "tables_text.txt")

    print(output_dir / "financial_highlights_page234.json")

    print(output_dir / "financial_highlights_page234.txt")

    print(
        "\nPHASE 9 EXTRACTION COMPLETED SUCCESSFULLY."
    )
