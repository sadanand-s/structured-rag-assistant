"""Structured RAG Assistant - Streamlit App.

Simple web UI for uploading CSV, Excel (.xlsx), or JSON files, saving them
in SQLite and ChromaDB, and asking questions using Google Gemini.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd
import streamlit as st

from data_processor import ProcessedDataset, process_dataset
from database import SQLiteDatabase
from gemini_client import GeminiAPIError, GeminiClient
from rag_pipeline import RAGResult, StructuredRAGPipeline
from vector_store import VectorStore


SAMPLE_DIR = Path(__file__).parent / "sample_data"

EXAMPLE_QUESTIONS = [
    "How many records are in the dataset?",
    "What is the total sales amount?",
    "Which product has the highest revenue?",
    "Show the top 5 customers.",
    "Find records related to customer complaints.",
    "Summarize the important insights from this dataset.",
]


st.set_page_config(
    page_title="Structured RAG Assistant",
    layout="wide",
    initial_sidebar_state="expanded",
)


def apply_minimal_style() -> None:
    """Keep custom CSS minimal so the app looks clean and straightforward."""
    st.markdown(
        """
        <style>
        .block-container {
            padding-top: 2rem;
            padding-bottom: 2rem;
            max-width: 1100px;
        }
        [data-testid="stSidebar"] {
            border-right: 1px solid #30363D;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def init_services() -> tuple[SQLiteDatabase, VectorStore, GeminiClient]:
    """Initialize backend helpers once per Streamlit session."""
    if "db" not in st.session_state:
        st.session_state.db = SQLiteDatabase()
    if "vector_store" not in st.session_state:
        st.session_state.vector_store = VectorStore()
    if "gemini_client" not in st.session_state:
        st.session_state.gemini_client = GeminiClient()
    if "messages" not in st.session_state:
        st.session_state.messages = []
    if "processed_datasets" not in st.session_state:
        st.session_state.processed_datasets = {}
    if "active_table" not in st.session_state:
        tables = st.session_state.db.list_tables()
        st.session_state.active_table = tables[0] if tables else None
    if "last_uploaded_signature" not in st.session_state:
        st.session_state.last_uploaded_signature = None
    if "pending_question" not in st.session_state:
        st.session_state.pending_question = None

    return (
        st.session_state.db,
        st.session_state.vector_store,
        st.session_state.gemini_client,
    )


def ingest_dataset(
    file_bytes: bytes,
    filename: str,
    numeric_strategy: str,
    db: SQLiteDatabase,
    vector_store: VectorStore,
    gemini: GeminiClient,
) -> ProcessedDataset:
    """Clean uploaded data, store it in SQLite, and index embeddings in ChromaDB."""
    processed = process_dataset(
        file_bytes=file_bytes,
        filename=filename,
        numeric_missing_strategy=numeric_strategy,
    )

    table_name = db.save_dataframe(processed.dataframe, processed.table_name)
    processed.table_name = table_name

    st.session_state.processed_datasets[table_name] = processed
    st.session_state.active_table = table_name

    if gemini.is_configured():
        with st.spinner("Creating Gemini embeddings and storing them in ChromaDB..."):
            vector_count = vector_store.index_dataset(
                table_name=table_name,
                df=processed.dataframe,
                row_descriptions=processed.row_descriptions,
                gemini_client=gemini,
            )
        st.success(
            f"Loaded {filename} into SQLite ({table_name}) and saved {vector_count} embeddings in ChromaDB."
        )
    else:
        st.warning(
            f"Loaded {filename} into SQLite ({table_name}). "
            "Add GEMINI_API_KEY in .env to enable ChromaDB embeddings and Q&A."
        )

    return processed


def render_assistant_message(msg: dict[str, Any]) -> None:
    """Display an assistant reply with method label, reasoning, SQL, and source rows."""
    mode = str(msg.get("retrieval_mode", "sql")).lower()
    if mode == "vector":
        mode_label = "Retrieval method: ChromaDB semantic search"
    elif mode == "hybrid":
        mode_label = "Retrieval method: Hybrid (SQLite + ChromaDB)"
    else:
        mode_label = "Retrieval method: SQLite query"

    st.caption(mode_label)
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

    sql_rows = msg.get("sql_rows")
    vector_rows = msg.get("vector_rows")
    source_rows = msg.get("source_rows")

    if isinstance(sql_rows, pd.DataFrame) and not sql_rows.empty:
        with st.expander(f"SQLite Rows ({len(sql_rows)})", expanded=False):
            st.dataframe(sql_rows, width="stretch", hide_index=True)

    if isinstance(vector_rows, pd.DataFrame) and not vector_rows.empty:
        with st.expander(f"ChromaDB Matches ({len(vector_rows)})", expanded=False):
            st.dataframe(vector_rows, width="stretch", hide_index=True)

    if (
        (sql_rows is None or sql_rows.empty)
        and (vector_rows is None or vector_rows.empty)
        and isinstance(source_rows, pd.DataFrame)
        and not source_rows.empty
    ):
        with st.expander(f"Source Rows ({len(source_rows)})", expanded=False):
            st.dataframe(source_rows, width="stretch", hide_index=True)


def render_sidebar(
    db: SQLiteDatabase,
    vector_store: VectorStore,
    gemini: GeminiClient,
) -> None:
    """Sidebar with upload controls, dataset summary, database status, and clear button."""
    with st.sidebar:
        st.title("Structured RAG Assistant")
        st.caption("CSV, Excel, and JSON question answering")
        st.divider()

        st.subheader("Upload Dataset")
        numeric_strategy = st.selectbox(
            "Missing numeric values",
            options=["keep_null", "median", "zero"],
            format_func=lambda v: {
                "keep_null": "Keep as NULL",
                "median": "Fill with median",
                "zero": "Fill with 0",
            }[v],
            help="Text blanks are replaced with 'Not Provided'. Keeping numeric NULLs avoids changing AVG/SUM.",
        )

        uploaded_file = st.file_uploader(
            "Choose a CSV, XLSX, or JSON file",
            type=["csv", "xlsx", "json"],
        )

        if uploaded_file is not None:
            file_bytes = uploaded_file.getvalue()
            signature = (uploaded_file.name, len(file_bytes), numeric_strategy)
            if signature != st.session_state.last_uploaded_signature:
                try:
                    ingest_dataset(
                        file_bytes=file_bytes,
                        filename=uploaded_file.name,
                        numeric_strategy=numeric_strategy,
                        db=db,
                        vector_store=vector_store,
                        gemini=gemini,
                    )
                    st.session_state.last_uploaded_signature = signature
                except (ValueError, GeminiAPIError) as exc:
                    st.error(str(exc))

        sales_sample = SAMPLE_DIR / "sales_orders.csv"
        emp_sample = SAMPLE_DIR / "employees.json"
        if sales_sample.exists() or emp_sample.exists():
            st.caption("Load sample data:")
            c1, c2 = st.columns(2)
            if sales_sample.exists() and c1.button("Sales CSV", width="stretch"):
                try:
                    ingest_dataset(
                        file_bytes=sales_sample.read_bytes(),
                        filename="sales_orders.csv",
                        numeric_strategy=numeric_strategy,
                        db=db,
                        vector_store=vector_store,
                        gemini=gemini,
                    )
                    st.rerun()
                except (ValueError, GeminiAPIError) as exc:
                    st.error(str(exc))
            if emp_sample.exists() and c2.button("Employees JSON", width="stretch"):
                try:
                    ingest_dataset(
                        file_bytes=emp_sample.read_bytes(),
                        filename="employees.json",
                        numeric_strategy=numeric_strategy,
                        db=db,
                        vector_store=vector_store,
                        gemini=gemini,
                    )
                    st.rerun()
                except (ValueError, GeminiAPIError) as exc:
                    st.error(str(exc))

        st.divider()

        tables = db.list_tables()
        st.subheader("Dataset Info")
        if tables:
            if st.session_state.active_table not in tables:
                st.session_state.active_table = tables[0]
            selected = st.selectbox(
                "Active table",
                options=tables,
                index=tables.index(st.session_state.active_table),
            )
            st.session_state.active_table = selected

            schema = db.get_table_schema(selected)
            col_a, col_b = st.columns(2)
            col_a.metric("Rows", schema["row_count"])
            col_b.metric("Columns", len(schema["columns"]))
        else:
            st.caption("No dataset loaded yet.")

        st.divider()

        st.subheader("Database Status")
        db_status = db.get_status()
        vec_status = vector_store.get_status()

        st.text(f"SQLite:   {db_status['table_count']} table(s)")
        st.text(f"ChromaDB: {vec_status['total_vectors']} vector(s)")
        if gemini.is_configured():
            st.text(f"Gemini:   Ready ({gemini.model_name})")
        else:
            st.text("Gemini:   Missing GEMINI_API_KEY")

        st.divider()

        if st.button("Clear Chat", width="stretch"):
            st.session_state.messages = []
            st.rerun()


def render_dataset_preview(db: SQLiteDatabase, active_table: str) -> None:
    """Show the first 10 rows, detected column types, and missing-value notes."""
    processed: ProcessedDataset | None = st.session_state.processed_datasets.get(active_table)

    tab_preview, tab_schema, tab_cleaning = st.tabs(
        ["First 10 Rows", "Columns and Types", "Missing Values"]
    )

    with tab_preview:
        try:
            preview_df, _ = db.execute_safe_query(
                f'SELECT * FROM "{active_table}" LIMIT 10;',
                allowed_tables=[active_table],
            )
            st.dataframe(preview_df, width="stretch", hide_index=True)
        except ValueError as exc:
            st.error(str(exc))

    with tab_schema:
        if processed is not None:
            st.dataframe(
                pd.DataFrame(processed.schema_summary),
                width="stretch",
                hide_index=True,
            )
        else:
            info = db.get_table_schema(active_table)
            st.dataframe(pd.DataFrame(info["columns"]), width="stretch", hide_index=True)

    with tab_cleaning:
        if processed is not None:
            for note in processed.cleaning_notes:
                st.write(f"- {note}")
            missing_rows = [
                {
                    "column": col,
                    "missing_before": processed.missing_before.get(col, 0),
                    "missing_after": processed.missing_after.get(col, 0),
                }
                for col in processed.missing_before
            ]
            st.dataframe(pd.DataFrame(missing_rows), width="stretch", hide_index=True)
        else:
            st.caption("Upload a file in this session to view the missing-value report.")


def process_question(
    question: str,
    active_table: str,
    db: SQLiteDatabase,
    vector_store: VectorStore,
    gemini: GeminiClient,
) -> None:
    """Run the Structured RAG pipeline and append the result to chat history."""
    st.session_state.messages.append({"role": "user", "content": question})

    pipeline = StructuredRAGPipeline(
        db=db, vector_store=vector_store, gemini_client=gemini
    )

    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        with st.spinner("Running query and generating answer..."):
            try:
                result: RAGResult = pipeline.run(question, active_table=active_table)
                msg_payload = {
                    "role": "assistant",
                    "answer": result.answer,
                    "reasoning_explanation": result.reasoning_explanation,
                    "retrieval_mode": result.retrieval_mode,
                    "sql_query": result.sql_query,
                    "sql_rows": result.sql_rows,
                    "vector_rows": result.vector_rows,
                    "source_rows": result.source_rows,
                    "warnings": result.warnings,
                }
            except (ValueError, GeminiAPIError) as exc:
                msg_payload = {
                    "role": "assistant",
                    "answer": f"Error: {exc}",
                    "reasoning_explanation": "The request stopped before generating an answer.",
                    "retrieval_mode": "sql",
                    "sql_query": "",
                    "warnings": [],
                }

        render_assistant_message(msg_payload)
        st.session_state.messages.append(msg_payload)


def main() -> None:
    apply_minimal_style()
    db, vector_store, gemini = init_services()
    render_sidebar(db, vector_store, gemini)

    st.header("Structured RAG Assistant")
    st.write(
        "Upload a CSV, Excel, or JSON dataset and ask questions in plain English. "
        "The app uses SQLite for exact queries, ChromaDB for semantic search, and Gemini to explain the results."
    )
    st.divider()

    if not gemini.is_configured():
        st.warning(
            "GEMINI_API_KEY is not set. Copy .env.example to .env, add your key, and restart the app."
        )

    active_table = st.session_state.active_table
    if not active_table:
        st.subheader("Getting Started")
        st.markdown(
            "1. Upload a CSV, XLSX, or JSON file from the sidebar (or load a sample dataset).\n"
            "2. Check the first 10 rows, column data types, and missing-value notes.\n"
            "3. Ask a question in the chat box below."
        )
        return

    st.subheader(f"Dataset Preview: {active_table}")
    render_dataset_preview(db, active_table)

    st.divider()
    st.subheader("Ask a Question")

    cols = st.columns(3)
    for idx, sample_q in enumerate(EXAMPLE_QUESTIONS):
        if cols[idx % 3].button(sample_q, key=f"sample_q_{idx}", width="stretch"):
            st.session_state.pending_question = sample_q

    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            if msg["role"] == "user":
                st.markdown(msg["content"])
            else:
                render_assistant_message(msg)

    typed_question = st.chat_input("Type your question here...")
    active_question = typed_question or st.session_state.pending_question
    st.session_state.pending_question = None

    if active_question:
        process_question(active_question, active_table, db, vector_store, gemini)


if __name__ == "__main__":
    main()
