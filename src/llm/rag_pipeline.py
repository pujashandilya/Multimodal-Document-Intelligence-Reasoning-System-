from src.retrieval.retriever import Retriever
from src.llm.generator import AnswerGenerator
from src.retrieval.citation import (
    CitationFormatter,
    EvidenceFormatter
)




def main():

    print("=" * 80)
    print("Multimodal Document Intelligence System")
    print("=" * 80)

    print("Creating Retriever...")
    retriever = Retriever()
    print("Retriever Ready")

    print("Creating Generator...")
    generator = AnswerGenerator()
    print("Generator Ready")

    while True:

        query = input(
            "\nAsk a question (type 'exit' to quit): "
        )

        if query.lower() == "exit":
            break

        print("\nRetrieving context...")

        contexts = retriever.search(
            query=query,
            top_k=5
        )

        sources = CitationFormatter.format_sources(
            contexts
        )

        evidence = EvidenceFormatter.extract_evidence(
            contexts
        )

        average_distance = sum(
            [
                result["distance"]
                for result in contexts
            ]
        ) / len(contexts)

        print("Generating answer...\n")

        answer = generator.generate_answer(
            query=query,
            contexts=contexts
        )

        print("=" * 80)
        print("ANSWER")
        print("=" * 80)

        print(answer)

        print("\nSOURCES")

        for source in sources:

            print(
                f"Page {source['page_number']} "
                f"(Chunk {source['chunk_id']})"
            )


        print("\nEVIDENCE")

        for item in evidence:

            print(
                f"\nPage {item['page_number']}"
            )

            print(
                item["evidence"]
            )

            print("-" * 60)


        unique_pages = sorted(
    list(
        set(
            [
                source["page_number"]
                for source in sources
            ]
        )
    )
)

        print(
    f"\nReferenced Pages: {unique_pages}"
)

        

        print(
            f"\nAverage Retrieval Distance: "
            f"{average_distance:.4f}"
        )


        print("=" * 80)


if __name__ == "__main__":
    main()