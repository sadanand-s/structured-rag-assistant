"""Structured RAG Assistant - Minimal Streamlit UI.

Upload a CSV, Excel (.xlsx), or JSON file and ask questions in plain English.
"""

from __future__ import annotations

from typing import Any

import pandas as pd
import streamlit as st

from data_processor import process_dataset
from database import SQLiteDatabase
from gemini_client import GeminiAPIError, GeminiClient
from rag_pipeline import RAGResult, StructuredRAGPipeline
from vector_store import VectorStore


st.set_page_config(
    page_title="Structured RAG Assistant",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    .block-container {
        padding-top: 2rem;
        padding-bottom: 2rem;
        max-width: 980px;
    }
    [data-testid="stSidebar"] {
        border-right: 1px solid #30363D;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


def init_services() -> tuple[SQLiteDatabase, VectorStore, GeminiClient]:
    if "db" not in st.session_state:
        st.session_state.db = SQLiteDatabase()
    if "vector_store" not in st.session_state:
        st.session_state.vector_store = VectorStore()
    if "gemini_client" not in st.session_state:
        st.session_state.gemini_client = GeminiClient()
    if "messages" not in st.session_state:
        st.session_state.messages = []
    if "active_table" not in st.session_state:
        tables = st.session_state.db.list_tables()
        st.session_state.active_table = tables[0] if tables else None
    if "last_uploaded_signature" not in st.session_state:
        st.session_state.last_uploaded_signature = None

    return (
        st.session_state.db,
        st.session_state.vector_store,
        st.session_state.gemini_client,
    )


def render_answer(msg: dict[str, Any]) -> None:
    st.markdown(msg.get("answer", ""))

    reasoning = msg.get("reasoning_explanation", "")
    if reasoning:
        st.caption(f"Explanation: {reasoning}")

    for warn in msg.get("warnings", []):
        st.warning(warn)

    sql_query = msg.get("sql_query", "")
    if sql_query:
        with st.expander("SQL Query", expanded=False):
            st.code(sql_query, language="sql")

    source_rows = msg.get("source_rows")
    if isinstance(source_rows, pd.DataFrame) and not source_rows.empty:
        with st.expander(f"Source Rows ({len(source_rows)})", expanded=False):
            st.dataframe(source_rows, width="stretch", hide_index=True)


def main() -> None:
    db, vector_store, gemini = init_services()

    with st.sidebar:
        st.title("Structured RAG")
        st.divider()

        uploaded_file = st.file_uploader(
            "Upload CSV, XLSX, or JSON",
            type=["csv", "xlsx", "json"],
        )

        if uploaded_file is not None:
            file_bytes = uploaded_file.getvalue()
            signature = (uploaded_file.name, len(file_bytes))
            if signature != st.session_state.last_uploaded_signature:
                try:
                    processed = process_dataset(
                        file_bytes=file_bytes,
                        filename=uploaded_file.name,
                        numeric_missing_strategy="keep_null",
                    )
                    table_name = db.save_dataframe(processed.dataframe, processed.table_name)

                    if gemini.is_configured():
                        with st.spinner("Indexing file..."):
                            vector_store.index_dataset(
                                table_name=table_name,
                                df=processed.dataframe,
                                row_descriptions=processed.row_descriptions,
                                gemini_client=gemini,
                            )

                    st.session_state.active_table = table_name
                    st.session_state.last_uploaded_signature = signature
                    st.session_state.messages = []
                    st.success(f"Loaded {uploaded_file.name}")
                except (ValueError, GeminiAPIError) as exc:
                    st.error(str(exc))

        active_table = st.session_state.active_table
        if active_table and active_table in db.list_tables():
            schema = db.get_table_schema(active_table)
            st.caption(f"File: {active_table} ({schema['row_count']} rows, {len(schema['columns'])} cols)")

        if st.session_state.messages:
            if st.button("Clear Chat", width="stretch"):
                st.session_state.messages = []
                st.rerun()

    st.header("Structured RAG Assistant")

    if not gemini.is_configured():
        st.warning("GEMINI_API_KEY is not set in .env.")

    active_table = st.session_state.active_table
    if not active_table or active_table not in db.list_tables():
        st.caption("Upload a CSV, Excel (.xlsx), or JSON file in the sidebar to ask questions.")
        return

    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            if msg["role"] == "user":
                st.markdown(msg["content"])
            else:
                render_answer(msg)

    question = st.chat_input("Ask a question about your uploaded file...")
    if question:
        st.session_state.messages.append({"role": "user", "content": question})
        with st.chat_message("user"):
            st.markdown(question)

        pipeline = StructuredRAGPipeline(db=db, vector_store=vector_store, gemini_client=gemini)
        with st.chat_message("assistant"):
            with st.spinner("Thinking..."):
                try:
                    result: RAGResult = pipeline.run(question, active_table=active_table)
                    payload = {
                        "role": "assistant",
                        "answer": result.answer,
                        "reasoning_explanation": result.reasoning_explanation,
                        "sql_query": result.sql_query,
                        "source_rows": result.source_rows,
                        "warnings": result.warnings,
                    }
                except (ValueError, GeminiAPIError) as exc:
                    payload = {
                        "role": "assistant",
                        "answer": f"Error: {exc}",
                        "reasoning_explanation": "",
                        "sql_query": "",
                        "source_rows": pd.DataFrame(),
                        "warnings": [],
                    }
            render_answer(payload)
            st.session_state.messages.append(payload)


if __name__ == "__main__":
    main()
