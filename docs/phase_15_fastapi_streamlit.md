# Phase 15: FastAPI and Streamlit Integration

## 1. Objective

The objective of Phase 15 was to convert the existing Multimodal Document Intelligence and Reasoning System into an interactive application using FastAPI and Streamlit.

The existing RAG pipeline was integrated without rebuilding its retrieval or generation components.

## 2. Application Architecture

The application consists of two main components:

### Backend — FastAPI

FastAPI provides the API layer and connects the existing RAG pipeline.

Responsibilities:
- Initialize the document retriever.
- Initialize the Qwen language model.
- Accept user questions.
- Retrieve relevant document evidence.
- Generate answers using the language model.
- Return answers, citations and supporting evidence.

### Frontend — Streamlit

Streamlit provides the user-facing interface.

Responsibilities:
- Display the application dashboard.
- Accept user questions.
- Connect to the FastAPI backend.
- Display generated answers.
- Display source citations and supporting evidence.
- Maintain conversation history.
- Allow users to clear the conversation.

## 3. Backend Implementation

File created:

`src/api/main.py`

### API Endpoints

| Method | Endpoint | Purpose |
|---|---|---|
| GET | `/` | API home |
| GET | `/health` | Check application health |
| POST | `/ask` | Process document questions |

### Question Request

The `/ask` endpoint accepts:

```json
{
  "question": "What was HDFC Bank's net revenue in FY 2025-26?",
  "top_k": 5
}
```

### Processing Pipeline

1. Receive the user's question.
2. Retrieve relevant contexts using the existing Retriever.
3. Generate an answer using AnswerGenerator.
4. Format source citations.
5. Extract supporting evidence.
6. Return the response as JSON.

## 4. Frontend Implementation

File created:

`app.py`

The Streamlit interface includes:

- Professional dashboard with a white and navy-blue theme.
- API connection status.
- Project description and technology stack.
- Retrieval settings.
- Suggested questions.
- Interactive chat interface.
- Answer display.
- Expandable source citations.
- Expandable supporting evidence.
- Conversation history.
- Clear conversation functionality.
- API error handling and loading indicators.

## 5. Technology Stack

| Component | Technology |
|---|---|
| Backend | FastAPI |
| API Server | Uvicorn |
| Frontend | Streamlit |
| HTTP Communication | Requests |
| Embeddings | BGE-small-en-v1.5 |
| Vector Database | FAISS |
| Reranking | Cross-Encoder |
| Language Model | Qwen2.5-0.5B-Instruct |
| Programming Language | Python |

## 6. Testing and Validation

### API Testing

The following tests were completed:

- FastAPI server startup.
- Health endpoint verification.
- Retriever initialization.
- Generator initialization.
- Question-answering endpoint.
- JSON response validation.

Health check returned:

```json
{
  "status": "healthy",
  "retriever_loaded": true,
  "generator_loaded": true
}
```

### Functional Question-Answering Tests

Three questions were tested through the Streamlit interface.

| Question | Expected result | Status |
|---|---|---|
| HDFC Bank net revenue for FY 2025-26 | ₹1,91,218.60 crore | Passed |
| HDFC Bank's five core values | Five values correctly identified | Passed |
| Location of 10 Year Financial Highlights table | PDF page 234 | Passed |

### Frontend Testing

The following functionality was verified:

- FastAPI and Streamlit integration.
- API connection status.
- Answer generation.
- Source citation display.
- Supporting evidence display.
- Multiple-question conversation.
- Conversation clearing.

## 7. Application Execution

### Start the FastAPI backend

```powershell
uvicorn src.api.main:app --reload
```

API documentation:

`http://127.0.0.1:8000/docs`

### Start the Streamlit frontend

Open a second terminal:

```powershell
streamlit run app.py
```

Application URL:

`http://localhost:8501`

Both services must remain running while using the application.

## 8. Project Files

Created:
- `src/api/main.py`
- `app.py`
- `docs/phase_15_fastapi_streamlit.md`

Updated:
- `requirements.txt`

Dependencies added:
- fastapi
- uvicorn[standard]
- streamlit
- requests

## 9. Phase 15 Conclusion

Phase 15 successfully converted the existing multimodal RAG pipeline into an interactive document question-answering application.

The FastAPI backend handles retrieval, answer generation and evidence formatting, while the Streamlit frontend provides an interface for interacting with the system.

The application successfully demonstrated financial information retrieval, document factual question answering, source citations and supporting evidence.

The implementation is ready for the next phase: containerization, deployment and project documentation.