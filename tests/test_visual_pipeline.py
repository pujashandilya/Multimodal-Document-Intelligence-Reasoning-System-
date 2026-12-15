
import json
from pathlib import Path

import pymupdf


PDF_PATH = Path("data/raw/sample.pdf")
IMAGE_DIR = Path("data/processed/images")
METADATA_PATH = IMAGE_DIR / "visual_metadata.json"
CONTEXT_PATH = IMAGE_DIR / "visual_context.json"


def load_json(path):

    with open(path, "r", encoding="utf-8") as file:
        return json.load(file)


def test_visual_pipeline():

    print("\n========== PHASE 10 VALIDATION ==========")

    # 1. Validate input PDF

    assert PDF_PATH.is_file(), "Source PDF is missing."

    with pymupdf.open(PDF_PATH) as doc:
        total_pdf_pages = len(doc)

    print("Source PDF pages:", total_pdf_pages)

    # 2. Validate metadata

    assert METADATA_PATH.is_file(), "Visual metadata missing."

    metadata = load_json(METADATA_PATH)

    visuals = metadata["visuals"]

    assert len(visuals) == 580, (
        f"Expected 580 visual records, found {len(visuals)}"
    )

    print("Visual metadata records:", len(visuals))

    # 3. Validate embedded images

    embedded = [
        item for item in visuals
        if item["visual_type"] == "embedded_image"
    ]

    assert len(embedded) == 577

    missing_embedded = [
        item["image_path"]
        for item in embedded
        if not Path(item["image_path"]).is_file()
    ]

    assert not missing_embedded, (
        f"Missing embedded images: {len(missing_embedded)}"
    )

    print("Embedded images:", len(embedded))
    print("Missing embedded files:", len(missing_embedded))

    # 4. Validate rendered pages

    rendered = [
        item for item in visuals
        if item["visual_type"] == "rendered_page"
    ]

    expected_pages = {58, 234, 300}

    actual_pages = {
        item["page_numbers"][0]
        for item in rendered
    }

    assert actual_pages == expected_pages

    missing_rendered = [
        item["image_path"]
        for item in rendered
        if not Path(item["image_path"]).is_file()
    ]

    assert not missing_rendered

    print("Rendered pages:", len(rendered))
    print("Rendered page numbers:", sorted(actual_pages))

    # 5. Validate page references

    for visual in visuals:

        assert visual["visual_id"]
        assert visual["extraction_method"]
        assert visual["page_numbers"]

        for page_number in visual["page_numbers"]:

            assert 1 <= page_number <= total_pdf_pages, (
                f"Invalid page reference: {page_number}"
            )

        assert Path(visual["image_path"]).is_file()

        assert visual["width"] > 0
        assert visual["height"] > 0

    print("Visual metadata integrity: PASSED")

    # 6. Validate visual context

    assert CONTEXT_PATH.is_file(), "Visual context missing."

    context = load_json(CONTEXT_PATH)

    assert context["total_visuals"] == len(visuals)

    assert len(context["visuals"]) == len(visuals)

    empty_text_count = 0

    for visual in context["visuals"]:

        assert visual["visual_id"]
        assert visual["associated_pages"]

        for page in visual["associated_pages"]:

            assert 1 <= page["page_number"] <= total_pdf_pages

            if not page["page_text"].strip():
                empty_text_count += 1

            assert page["candidate_category"]

    assert empty_text_count == 0

    print("Visual context records:", len(context["visuals"]))
    print("Empty page texts:", empty_text_count)

    # 7. Validate known candidate classifications

    expected_classifications = {
        58: "infographic_candidate",
        234: "table_candidate",
        300: "table_candidate"
    }

    for visual in context["visuals"]:

        if visual["visual_type"] != "rendered_page":
            continue

        page = visual["associated_pages"][0]

        page_number = page["page_number"]

        if page_number in expected_classifications:

            expected = expected_classifications[page_number]

            actual = page["candidate_category"]

            assert actual == expected, (
                f"Page {page_number}: expected {expected}, "
                f"found {actual}"
            )

            print(
                f"Page {page_number} classification: "
                f"{actual} - PASSED"
            )

    print("\n========== VALIDATION SUCCESSFUL ==========")


if __name__ == "__main__":

    test_visual_pipeline()
