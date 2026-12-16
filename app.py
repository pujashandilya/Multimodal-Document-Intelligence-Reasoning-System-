
import streamlit as st
import requests


# ==================================================
# PAGE CONFIGURATION
# ==================================================

st.set_page_config(
    page_title="Multimodal Document Intelligence",
    page_icon="📚",
    layout="wide",
    initial_sidebar_state="expanded"
)

API_URL = "http://127.0.0.1:8000"


# ==================================================
# SESSION STATE
# ==================================================

if "chat_history" not in st.session_state:
    st.session_state.chat_history = []


# ==================================================
# CUSTOM CSS
# ==================================================

st.markdown(
    """
    <style>

    .stApp {
        background-color: #F8FAFC;
    }

    .main-title {
        font-size: 32px;
        font-weight: 750;
        color: #142B4A;
        margin-bottom: 4px;
    }

    .subtitle {
        font-size: 15px;
        color: #64748B;
        margin-bottom: 20px;
    }

    .section-heading {
        font-size: 19px;
        font-weight: 650;
        color: #142B4A;
    }

    [data-testid="stSidebar"] {
        background-color: #F0F4F9;
    }

    [data-testid="stSidebar"] h1,
    [data-testid="stSidebar"] h2,
    [data-testid="stSidebar"] h3 {
        color: #142B4A;
    }

    div[data-testid="stChatMessage"] {
        border: 1px solid #E2E8F0;
        border-radius: 12px;
        padding: 14px;
        background-color: white;
    }

    div[data-testid="stExpander"] {
        border: 1px solid #DCE4EF;
        border-radius: 10px;
        background-color: white;
    }

    .status-text {
        color: #166534;
        font-weight: 600;
    }

    </style>
    """,
    unsafe_allow_html=True
)


# ==================================================
# SIDEBAR
# ==================================================

with st.sidebar:

    st.markdown("## 📚 Document Intelligence")

    st.caption("Multimodal RAG Application")

    st.divider()

    st.markdown("### About the Project")

    st.write(
        """
        An intelligent document question-answering
        system designed to retrieve and understand
        information from complex financial documents.
        """
    )

    st.markdown("### Technology Stack")

    technologies = [
        "Python",
        "FAISS Vector Database",
        "BGE Sentence Transformers",
        "Cross-Encoder Reranking",
        "Qwen2.5-0.5B-Instruct",
        "FastAPI",
        "Streamlit"
    ]

    for technology in technologies:
        st.markdown(f"- {technology}")

    st.divider()

    st.markdown("### Retrieval Settings")

    top_k = st.slider(
        "Retrieved contexts",
        min_value=1,
        max_value=10,
        value=5
    )

    st.caption(
        "Controls the number of evidence records "
        "returned by the retrieval pipeline."
    )

    st.divider()

    if st.button(
        "🗑️ Clear Conversation",
        use_container_width=True
    ):

        st.session_state.chat_history = []
        st.rerun()

    st.divider()

    st.caption("Phase 15 | Application Interface")


# ==================================================
# HEADER
# ==================================================

st.markdown(
    """
    <div class="main-title">
        Multimodal Document Intelligence
    </div>

    <div class="subtitle">
        Intelligent question answering over the
        HDFC Bank Annual Report 2025-26.
    </div>
    """,
    unsafe_allow_html=True
)

st.divider()


# ==================================================
# API HEALTH STATUS
# ==================================================

api_connected = False

try:

    health_response = requests.get(
        f"{API_URL}/health",
        timeout=5
    )

    health_response.raise_for_status()

    health_data = health_response.json()

    api_connected = (
        health_data.get("retriever_loaded", False)
        and health_data.get("generator_loaded", False)
    )

except requests.RequestException:

    api_connected = False


col1, col2 = st.columns([3, 1])

with col1:

    if api_connected:

        st.success("System Online | RAG API Connected")

    else:

        st.error(
            "System Offline | Please start the FastAPI backend."
        )

with col2:

    st.metric(
        "Questions Asked",
        len(st.session_state.chat_history)
    )


st.divider()


# ==================================================
# WELCOME SECTION
# ==================================================

if not st.session_state.chat_history:

    st.markdown("### Welcome!")

    st.write(
        """
        Ask questions about the annual report.
        The system retrieves relevant document evidence
        and generates answers with supporting citations.
        """
    )

    st.markdown("#### Try asking")

    suggestions = [
        "What was HDFC Bank's net revenue in FY 2025-26?",
        "What are HDFC Bank's five core values?",
        "Where is the 10 Year Financial Highlights table located?"
    ]

    for suggestion in suggestions:

        if st.button(
            suggestion,
            use_container_width=True
        ):

            st.session_state.pending_question = suggestion
            st.rerun()


# ==================================================
# DISPLAY CHAT HISTORY
# ==================================================

for chat in st.session_state.chat_history:

    with st.chat_message("user"):

        st.write(chat["question"])

    with st.chat_message("assistant"):

        st.markdown("### Answer")

        st.markdown(chat["answer"])

        with st.expander("📄 View Sources"):

            if chat["sources"]:

                for index, source in enumerate(
                    chat["sources"], start=1
                ):

                    st.markdown(
                        f"**Source {index}**"
                    )

                    st.write(
                        f"PDF Page: {source['page_number']}"
                    )

                    st.write(
                        f"Chunk ID: {source['chunk_id']}"
                    )

                    st.divider()

            else:

                st.info("No sources available.")

        with st.expander("🔍 View Supporting Evidence"):

            if chat["evidence"]:

                for item in chat["evidence"]:

                    st.markdown(
                        f"**PDF Page {item['page_number']}**"
                    )

                    st.write(item["evidence"])

                    st.divider()

            else:

                st.info("No supporting evidence available.")


# ==================================================
# QUESTION INPUT
# ==================================================

pending_question = st.session_state.pop(
    "pending_question",
    None
)

question = st.chat_input(
    "Ask a question about the annual report..."
)

if pending_question:
    question = pending_question


# ==================================================
# PROCESS QUESTION
# ==================================================

if question:

    with st.chat_message("user"):

        st.write(question)

    with st.chat_message("assistant"):

        if not api_connected:

            st.error(
                "FastAPI is not connected. "
                "Please start the backend and refresh the page."
            )

        else:

            with st.spinner(
                "Searching documents and generating answer..."
            ):

                try:

                    response = requests.post(
                        f"{API_URL}/ask",
                        json={
                            "question": question,
                            "top_k": top_k
                        },
                        timeout=300
                    )

                    response.raise_for_status()

                    result = response.json()

                    answer = result.get(
                        "answer",
                        "No answer was generated."
                    )

                    sources = result.get("sources", [])

                    evidence = result.get("evidence", [])

                    st.markdown("### Answer")

                    st.markdown(answer)

                    with st.expander("📄 View Sources"):

                        if sources:

                            for index, source in enumerate(
                                sources, start=1
                            ):

                                st.markdown(
                                    f"**Source {index}**"
                                )

                                st.write(
                                    f"PDF Page: {source['page_number']}"
                                )

                                st.write(
                                    f"Chunk ID: {source['chunk_id']}"
                                )

                                st.divider()

                        else:

                            st.info("No sources available.")

                    with st.expander(
                        "🔍 View Supporting Evidence"
                    ):

                        if evidence:

                            for item in evidence:

                                st.markdown(
                                    f"**PDF Page {item['page_number']}**"
                                )

                                st.write(item["evidence"])

                                st.divider()

                        else:

                            st.info(
                                "No supporting evidence available."
                            )

                    st.session_state.chat_history.append(
                        {
                            "question": question,
                            "answer": answer,
                            "sources": sources,
                            "evidence": evidence
                        }
                    )

                except requests.exceptions.Timeout:

                    st.error(
                        "The request timed out. Please try again."
                    )

                except requests.exceptions.ConnectionError:

                    st.error(
                        "Could not connect to the FastAPI backend."
                    )

                except requests.exceptions.HTTPError as error:

                    st.error(
                        f"API returned an HTTP error: {error}"
                    )

                except requests.exceptions.RequestException as error:

                    st.error(
                        f"Request failed: {error}"
                    )
