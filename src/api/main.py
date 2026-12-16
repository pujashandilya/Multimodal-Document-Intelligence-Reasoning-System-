
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from src.retrieval.retriever import Retriever
from src.llm.generator import AnswerGenerator
from src.retrieval.citation import CitationFormatter, EvidenceFormatter


# --------------------------------------------------
# GLOBAL COMPONENTS
# --------------------------------------------------

retriever = None
generator = None


# --------------------------------------------------
# APPLICATION LIFECYCLE
# --------------------------------------------------

@asynccontextmanager
async def lifespan(app: FastAPI):

    global retriever, generator

    print("\nINITIALIZING MULTIMODAL DOCUMENT RAG API")

    try:
        retriever = Retriever()
        generator = AnswerGenerator()

        print("\nRAG API INITIALIZED SUCCESSFULLY")

        yield

    finally:
        retriever = None
        generator = None

        print("\nRAG API SHUTDOWN COMPLETE")


# --------------------------------------------------
# FASTAPI APPLICATION
# --------------------------------------------------

app = FastAPI(
    title="Multimodal Document Intelligence API",
    description=(
        "Question answering over financial documents "
        "using multimodal retrieval, FAISS, Cross-Encoder "
        "reranking and Qwen LLM."
    ),
    version="1.0.0",
    lifespan=lifespan
)


# --------------------------------------------------
# REQUEST SCHEMA
# --------------------------------------------------

class QuestionRequest(BaseModel):

    question: str = Field(
        ...,
        min_length=3,
        max_length=1000,
        description="Question about the uploaded document."
    )

    top_k: int = Field(
        default=5,
        ge=1,
        le=10,
        description="Number of evidence records to retrieve."
    )


# --------------------------------------------------
# ROOT ENDPOINT
# --------------------------------------------------

@app.get("/")
def home():

    return {
        "message": "Multimodal Document Intelligence API",
        "status": "running",
        "docs": "/docs"
    }


# --------------------------------------------------
# HEALTH CHECK
# --------------------------------------------------

@app.get("/health")
def health_check():

    return {
        "status": "healthy",
        "retriever_loaded": retriever is not None,
        "generator_loaded": generator is not None
    }


# --------------------------------------------------
# QUESTION ANSWERING ENDPOINT
# --------------------------------------------------

@app.post("/ask")
def ask_question(request: QuestionRequest):

    if retriever is None or generator is None:

        raise HTTPException(
            status_code=503,
            detail="RAG system is not initialized."
        )

    question = request.question.strip()

    if not question:

        raise HTTPException(
            status_code=400,
            detail="Question cannot be empty."
        )

    try:

        # STEP 1: RETRIEVE RELEVANT EVIDENCE

        contexts = retriever.search(
            query=question,
            top_k=request.top_k
        )

        if not contexts:

            return {
                "question": question,
                "answer": (
                    "I could not find relevant evidence "
                    "in the document."
                ),
                "sources": [],
                "evidence": [],
                "retrieved_contexts": []
            }

        # STEP 2: GENERATE ANSWER

        answer = generator.generate_answer(
            query=question,
            contexts=contexts
        )

        # STEP 3: FORMAT CITATIONS

        sources = CitationFormatter.format_sources(
            contexts
        )

        # STEP 4: EXTRACT SUPPORTING EVIDENCE

        evidence = EvidenceFormatter.extract_evidence(
            contexts
        )

        # STEP 5: RETURN API RESPONSE

        return {
            "question": question,
            "answer": answer,
            "sources": sources,
            "evidence": evidence,
            "retrieved_contexts": contexts
        }

    except Exception as error:

        print("\nAPI QUESTION ANSWERING ERROR:", str(error))

        raise HTTPException(
            status_code=500,
            detail="An error occurred while processing the question."
        )
