class CitationFormatter:

    @staticmethod
    def format_sources(results):

        sources = []

        for result in results:

            sources.append(
                {
                    "page_number": result["page_number"],
                    "chunk_id": result["chunk_id"]
                }
            )

        return sources



class EvidenceFormatter:

    @staticmethod
    def extract_evidence(
        results,
        max_chars=250
    ):

        evidence = []

        for result in results:

            evidence.append(
                {
                    "page_number": result["page_number"],
                    "evidence": result["text"][:max_chars]
                }
            )

        return evidence