
import json
from pathlib import Path

import pymupdf


class PDFVisualExtractor:
    """
    Extract embedded images and render selected visual pages
    from a PDF document.
    """

    # ==================================================
    # 1. INITIALIZATION
    # ==================================================

    def __init__(
        self,
        pdf_path,
        output_dir="data/processed/images"
    ):

        self.pdf_path = Path(pdf_path)
        self.output_dir = Path(output_dir)

        if not self.pdf_path.is_file():
            raise FileNotFoundError(
                f"PDF file not found: {self.pdf_path}"
            )

        if self.pdf_path.suffix.lower() != ".pdf":
            raise ValueError(
                "Input file must be a PDF."
            )

        self.embedded_dir = self.output_dir / "embedded"
        self.rendered_dir = self.output_dir / "rendered_pages"

    # ==================================================
    # 2. EXTRACT EMBEDDED IMAGES
    # ==================================================

    def extract_embedded_images(self):

        self.embedded_dir.mkdir(
            parents=True,
            exist_ok=True
        )

        extracted_images = {}

        with pymupdf.open(self.pdf_path) as doc:

            for page_number, page in enumerate(doc, start=1):

                image_list = page.get_images(full=True)

                for image_info in image_list:

                    xref = image_info[0]

                    if xref == 0:
                        continue

                    if xref in extracted_images:

                        if page_number not in extracted_images[xref]["page_numbers"]:
                            extracted_images[xref]["page_numbers"].append(
                                page_number
                            )

                        continue

                    try:

                        image_data = doc.extract_image(xref)

                        image_bytes = image_data["image"]
                        image_extension = image_data["ext"]

                        filename = (
                            f"image_xref_{xref}.{image_extension}"
                        )

                        image_path = self.embedded_dir / filename

                        with open(image_path, "wb") as file:
                            file.write(image_bytes)

                        extracted_images[xref] = {
                            "visual_id": f"image_xref_{xref}",
                            "xref": xref,
                            "filename": filename,
                            "image_path": str(image_path),
                            "extension": image_extension,
                            "width": image_data["width"],
                            "height": image_data["height"],
                            "page_numbers": [page_number],
                            "visual_type": "embedded_image",
                            "extraction_method": "pymupdf_extract_image"
                        }

                    except Exception as exc:

                        print(
                            f"Warning: Could not extract "
                            f"image xref {xref} on page "
                            f"{page_number}: {exc}"
                        )

        results = list(extracted_images.values())

        print("\nEmbedded image extraction completed.")
        print("Unique images extracted:", len(results))

        return results

    # ==================================================
    # 3. RENDER SELECTED PDF PAGES
    # ==================================================

    def render_pages(self, page_numbers, dpi=150):

        if not isinstance(dpi, int) or dpi <= 0:
            raise ValueError(
                "DPI must be a positive integer."
            )

        if not page_numbers:
            raise ValueError(
                "Provide at least one PDF page number."
            )

        self.rendered_dir.mkdir(
            parents=True,
            exist_ok=True
        )

        rendered_pages = []

        with pymupdf.open(self.pdf_path) as doc:

            for page_number in page_numbers:

                if (
                    not isinstance(page_number, int)
                    or isinstance(page_number, bool)
                    or page_number < 1
                    or page_number > len(doc)
                ):

                    print(
                        f"Warning: Invalid PDF page number: "
                        f"{page_number}"
                    )

                    continue

                page = doc[page_number - 1]

                scale = dpi / 72

                pixmap = page.get_pixmap(
                    matrix=pymupdf.Matrix(scale, scale),
                    alpha=False
                )

                filename = f"page_{page_number:04d}.png"

                image_path = self.rendered_dir / filename

                pixmap.save(image_path)

                rendered_pages.append({
                    "visual_id": f"rendered_page_{page_number:04d}",
                    "page_number": page_number,
                    "filename": filename,
                    "image_path": str(image_path),
                    "extension": "png",
                    "width": pixmap.width,
                    "height": pixmap.height,
                    "dpi": dpi,
                    "visual_type": "rendered_page",
                    "extraction_method": "pymupdf_page_render"
                })

                print(
                    f"Rendered PDF page {page_number}: "
                    f"{image_path}"
                )

        print("\nPage rendering completed.")
        print("Pages rendered:", len(rendered_pages))

        return rendered_pages

    # ==================================================
    # 4. SAVE VISUAL METADATA
    # ==================================================

    def save_visual_metadata(
        self,
        embedded_images,
        rendered_pages
    ):

        self.output_dir.mkdir(
            parents=True,
            exist_ok=True
        )

        metadata = {
            "source_pdf": self.pdf_path.name,
            "total_embedded_images": len(embedded_images),
            "total_rendered_pages": len(rendered_pages),
            "visuals": []
        }

        for image in embedded_images:

            metadata["visuals"].append({
                "visual_id": image["visual_id"],
                "visual_type": image["visual_type"],
                "extraction_method": image["extraction_method"],
                "page_numbers": image["page_numbers"],
                "image_path": image["image_path"],
                "filename": image["filename"],
                "extension": image["extension"],
                "width": image["width"],
                "height": image["height"],
                "xref": image["xref"]
            })

        for page in rendered_pages:

            metadata["visuals"].append({
                "visual_id": page["visual_id"],
                "visual_type": page["visual_type"],
                "extraction_method": page["extraction_method"],
                "page_numbers": [page["page_number"]],
                "image_path": page["image_path"],
                "filename": page["filename"],
                "extension": page["extension"],
                "width": page["width"],
                "height": page["height"],
                "dpi": page["dpi"]
            })

        metadata_path = (
            self.output_dir / "visual_metadata.json"
        )

        with open(
            metadata_path,
            "w",
            encoding="utf-8"
        ) as file:

            json.dump(
                metadata,
                file,
                indent=4,
                ensure_ascii=False
            )

        print("\nVisual metadata saved successfully.")
        print("Metadata file:", metadata_path)
        print("Total visual records:", len(metadata["visuals"]))

        return metadata_path


# ==================================================
# 5. STANDALONE EXECUTION
# ==================================================

if __name__ == "__main__":

    PDF_PATH = "data/raw/sample.pdf"

    extractor = PDFVisualExtractor(
        pdf_path=PDF_PATH
    )

    images = extractor.extract_embedded_images()

    rendered_pages = extractor.render_pages(
        page_numbers=[58, 234, 300],
        dpi=150
    )

    metadata_path = extractor.save_visual_metadata(
        embedded_images=images,
        rendered_pages=rendered_pages
    )

    print("\n========== EXTRACTION SUMMARY ==========")
    print("Embedded images:", len(images))
    print("Rendered pages:", len(rendered_pages))
    print("Metadata file:", metadata_path)
