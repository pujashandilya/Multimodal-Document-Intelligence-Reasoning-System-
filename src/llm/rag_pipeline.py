
from src.retrieval.retriever import Retriever
from src.llm.generator import AnswerGenerator

from src.retrieval.citation import (
    CitationFormatter,
    EvidenceFormatter
)


def display_separator():
    print("\n" + "=" * 80)


def display_sources(contexts, sources):

    print("\nSOURCE REFERENCES")
    print("-" * 80)

    # Display source information from retrieved contexts.
    seen = set()

    for context in contexts:

        source_type = context.get(
            "source_type",
            "document"
        )

        page_number = context.get(
            "page_number",
            "Unknown"
        )

        chunk_id = context.get(
            "chunk_id",
            "Unknown"
        )

        source_document = context.get(
            "source_document",
            "sample.pdf"
        )

        printed_pages = context.get(
            "printed_pages",
            "Not available"
        )

        source_key = (
            source_type,
            page_number,
            chunk_id
        )

        if source_key in seen:
            continue

        seen.add(source_key)

        print(f"\nSource Type: {source_type}")
        print(f"Document: {source_document}")
        print(f"PDF Page: {page_number}")
        print(f"Printed Pages: {printed_pages}")
        print(f"Chunk ID: {chunk_id}")

        if source_type == "financial_table":

            print(
                f"Metric: {context.get('metric', 'Unknown')}"
            )

            print(
                f"Financial Year: {context.get('year', 'Unknown')}"
            )

            print(
                f"Reported Value: {context.get('value', 'Unknown')}"
            )

            print(
                f"Unit Note: {context.get('unit', 'Not specified')}"
            )

    # Keep the citation formatter output available for inspection.
    print("\nFormatted citation records:")

    for source in sources:

        print(source)


def display_evidence(evidence):

    print("\nSUPPORTING EVIDENCE")
    print("-" * 80)

    for item in evidence:

        print(
            f"\nPDF Page: {item.get('page_number', 'Unknown')}"
        )

        print(
            item.get('evidence', '')
        )

        print("-" * 60)


def display_retrieval_statistics(contexts):

    print("\nRETRIEVAL STATISTICS")
    print("-" * 80)

    unique_pages = sorted(
        {
            str(context.get("page_number", "Unknown"))
            for context in contexts
        }
    )

    distances = [
        context["distance"]
        for context in contexts
        if context.get("distance") is not None
    ]

    average_distance = (
        sum(distances) / len(distances)
        if distances
        else None
    )

    document_count = sum(
        1
        for context in contexts
        if context.get("source_type") == "document"
    )

    table_count = sum(
        1
        for context in contexts
        if context.get("source_type") == "financial_table"
    )

    print(f"Total Retrieved Chunks: {len(contexts)}")
    print(f"Document Chunks: {document_count}")
    print(f"Financial Table Chunks: {table_count}")
    print(f"Referenced PDF Pages: {unique_pages}")

    if average_distance is not None:

        print(
            f"Average L2 Distance: {average_distance:.4f}"
        )

    else:

        print("Average L2 Distance: Not available")


def main():

    display_separator()

    print("MULTIMODAL DOCUMENT INTELLIGENCE SYSTEM")

    display_separator()

    # --------------------------------------------------
    # INITIALIZE RETRIEVER
    # --------------------------------------------------

    print("\n[1/2] Initializing Retriever...")

    retriever = Retriever()

    print("Retriever initialized successfully.")

    # --------------------------------------------------
    # INITIALIZE LANGUAGE MODEL
    # --------------------------------------------------

    print("\n[2/2] Initializing Language Model...")

    generator = AnswerGenerator()

    print("Language model initialized successfully.")

    display_separator()

    print("SYSTEM READY")
    print("Type 'exit' to stop the application.")

    display_separator()

    # --------------------------------------------------
    # QUESTION-ANSWERING LOOP
    # --------------------------------------------------

    while True:

        query = input(
            "\nAsk a question: "
        ).strip()

        if query.lower() in ["exit", "quit"]:

            print("\nClosing application...")
            break

        if not query:

            print("Please enter a valid question.")
            continue

        try:

            # STEP 1: RETRIEVAL

            print(
                "\n[1] Retrieving document and table evidence..."
            )

            contexts = retriever.search(
                query=query,
                top_k=5
            )

            if not contexts:

                print(
                    "\nNo relevant information found "
                    "in the document."
                )

                continue

            print(
                f"Retrieved {len(contexts)} relevant chunks."
            )

            # STEP 2: CITATION FORMATTING

            sources = CitationFormatter.format_sources(
                contexts
            )

            evidence = EvidenceFormatter.extract_evidence(
                contexts
            )

            # STEP 3: LLM GENERATION

            print(
                "\n[2] Generating answer using Qwen..."
            )

            answer = generator.generate_answer(
                query=query,
                contexts=contexts
            )

            # STEP 4: DISPLAY ANSWER

            display_separator()

            print("GENERATED ANSWER")

            display_separator()

            print(answer)

            # STEP 5: DISPLAY SOURCE REFERENCES

            display_sources(
                contexts,
                sources
            )

            # STEP 6: DISPLAY SUPPORTING EVIDENCE

            display_evidence(evidence)

            # STEP 7: RETRIEVAL STATISTICS

            display_retrieval_statistics(
                contexts
            )

            display_separator()

        except Exception as error:

            print(
                "\nAn error occurred while processing the query."
            )

            print(f"Error: {error}")

            print(
                "\nPlease check the error before continuing."
            )

    print(
        "\nApplication terminated successfully."
    )


if __name__ == "__main__":

    main()
