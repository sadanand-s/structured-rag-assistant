"""Structured RAG Assistant — Streamlit Web Application.

Allows users to upload CSV, Excel (.xlsx), or JSON datasets, indexes them in
SQLite (structured queries) and ChromaDB (Gemini semantic embeddings), and
answers natural-language questions using Google Gemini.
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
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)


def apply_custom_css() -> None:
    """Apply a clean, modern blue-and-white visual theme."""
    st.markdown(
        """
        <style>
        .stApp {
            background-color: #F4F7FB;
        }
        [data-testid="stSidebar"] {
            background-color: #FFFFFF;
            border-right: 1px solid #E2E8F0;
        }
        .hero-card {
            background: linear-gradient(135deg, #1E3A8A 0%, #2563EB 100%);
            color: #FFFFFF;
            padding: 1.5rem 1.8rem;
            border-radius: 14px;
            margin-bottom: 1.2rem;
            box-shadow: 0 6px 18px rgba(37, 99, 235, 0.16);
        }
        .hero-card h1 {
            color: #FFFFFF !important;
            margin: 0 0 0.35rem 0;
            font-size: 1.85rem;
            font-weight: 700;
        }
        .hero-card p {
            color: #DBEAFE !important;
            margin: 0;
            font-size: 0.98rem;
        }
        .info-card {
            background-color: #FFFFFF;
            border: 1px solid #E2E8F0;
            border-radius: 12px;
            padding: 1rem 1.2rem;
            margin-bottom: 0.8rem;
            box-shadow: 0 2px 8px rgba(15, 23, 42, 0.04);
        }
        .status-pill {
            display: inline-block;
            padding: 0.18rem 0.65rem;
            border-radius: 999px;
            font-size: 0.78rem;
            font-weight: 600;
            margin-bottom: 0.35rem;
        }
        .pill-sql {
            background-color: #DBEAFE;
            color: #1E40AF;
        }
        .pill-vector {
            background-color: #E0F2FE;
            color: #075985;
        }
        .pill-hybrid {
            background-color: #EEF2FF;
            color: #3730A3;
        }
        .stButton > button {
            border-radius: 8px;
            font-weight: 500;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def init_services() -> tuple[SQLiteDatabase, VectorStore, GeminiClient]:
    """Initialize backend services once per Streamlit session."""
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
    """Process, store in SQLite, and index embeddings in ChromaDB."""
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
        with st.spinner("Generating Gemini embeddings and saving to ChromaDB..."):
            vector_count = vector_store.index_dataset(
                table_name=table_name,
                df=processed.dataframe,
                row_descriptions=processed.row_descriptions,
                gemini_client=gemini,
            )
        st.success(
            f"Loaded **{filename}** into SQLite (`{table_name}`) "
            f"and indexed **{vector_count}** row embeddings in ChromaDB."
        )
    else:
        st.warning(
            f"Loaded **{filename}** into SQLite (`{table_name}`). "
            "Add `GEMINI_API_KEY` to `.env` and re-upload to enable ChromaDB Gemini embeddings and Q&A."
        )

    return processed


def render_mode_badge(mode: str) -> None:
    """Show a colored badge indicating SQL, Vector, or Hybrid retrieval."""
    mode_clean = mode.lower()
    if mode_clean == "vector":
        cls, label = "pill-vector", "ChromaDB Semantic Search"
    elif mode_clean == "hybrid":
        cls, label = "pill-hybrid", "Hybrid Retrieval (SQL + ChromaDB)"
    else:
        cls, label = "pill-sql", "SQLite Structured Query"
    st.markdown(f'<span class="status-pill {cls}">{label}</span>', unsafe_allow_html=True)


def render_assistant_message(msg: dict[str, Any]) -> None:
    """Render a stored assistant response with answer, reasoning, SQL, and source rows."""
    render_mode_badge(msg.get("retrieval_mode", "sql"))
    st.markdown(msg.get("answer", ""))

    reasoning = msg.get("reasoning_explanation", "")
    if reasoning:
        st.info(f"**Reasoning:** {reasoning}")

    for warn in msg.get("warnings", []):
        st.warning(warn)

    sql_query = msg.get("sql_query", "")
    if sql_query:
        with st.expander("View Generated SQL Query", expanded=False):
            st.code(sql_query, language="sql")

    sql_rows = msg.get("sql_rows")
    vector_rows = msg.get("vector_rows")
    source_rows = msg.get("source_rows")

    if isinstance(sql_rows, pd.DataFrame) and not sql_rows.empty:
        with st.expander(f"SQLite Retrieved Records ({len(sql_rows)} rows)", expanded=False):
            st.dataframe(sql_rows, use_container_width=True, hide_index=True)

    if isinstance(vector_rows, pd.DataFrame) and not vector_rows.empty:
        with st.expander(f"ChromaDB Similar Records ({len(vector_rows)} rows)", expanded=False):
            st.dataframe(vector_rows, use_container_width=True, hide_index=True)

    if (
        (sql_rows is None or sql_rows.empty)
        and (vector_rows is None or vector_rows.empty)
        and isinstance(source_rows, pd.DataFrame)
        and not source_rows.empty
    ):
        with st.expander(f"Retrieved Source Records ({len(source_rows)} rows)", expanded=False):
            st.dataframe(source_rows, use_container_width=True, hide_index=True)


def render_sidebar(
    db: SQLiteDatabase,
    vector_store: VectorStore,
    gemini: GeminiClient,
) -> None:
    """Build the Streamlit sidebar with upload, dataset info, status, and controls."""
    with st.sidebar:
        st.markdown("## 📊 Structured RAG Assistant")
        st.caption("Ask questions over CSV, Excel & JSON datasets")
        st.divider()

        st.markdown("### 1. Upload Dataset")
        numeric_strategy = st.selectbox(
            "Missing numeric values",
            options=["keep_null", "median", "zero"],
            format_func=lambda v: {
                "keep_null": "Keep as NULL (exact SUM/AVG)",
                "median": "Fill with column median",
                "zero": "Fill with 0",
            }[v],
            help="Text blanks are filled with 'Not Provided'. Keeping numeric NULLs avoids skewing averages.",
        )

        uploaded_file = st.file_uploader(
            "Choose CSV, XLSX, or JSON",
            type=["csv", "xlsx", "json"],
            help="Upload a structured file to preview, clean, store in SQLite, and embed in ChromaDB.",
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

        # Quick one-click loaders for bundled sample datasets.
        sales_sample = SAMPLE_DIR / "sales_orders.csv"
        emp_sample = SAMPLE_DIR / "employees.json"
        if sales_sample.exists() or emp_sample.exists():
            st.caption("Or test quickly with a sample dataset:")
            c1, c2 = st.columns(2)
            if sales_sample.exists() and c1.button("Sales CSV", use_container_width=True):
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
            if emp_sample.exists() and c2.button("Employees JSON", use_container_width=True):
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

        # Dataset switcher & quick metadata.
        tables = db.list_tables()
        st.markdown("### 2. Dataset Information")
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
            st.caption("No dataset uploaded yet.")

        st.divider()

        # Database and API health status (never shows API key contents).
        st.markdown("### 3. System Status")
        db_status = db.get_status()
        vec_status = vector_store.get_status()

        st.write(f"**SQLite:** Connected ({db_status['table_count']} table(s))")
        st.write(f"**ChromaDB:** Ready ({vec_status['total_vectors']} vectors)")
        if gemini.is_configured():
            st.write(f"**Gemini API:** Configured (`{gemini.model_name}`)")
        else:
            st.write("**Gemini API:** Missing `GEMINI_API_KEY`")

        st.divider()

        if st.button("🗑️ Clear Chat", use_container_width=True):
            st.session_state.messages = []
            st.rerun()


def render_dataset_preview(db: SQLiteDatabase, active_table: str) -> None:
    """Show first 10 rows, schema/data types, and missing-value cleaning notes."""
    processed: ProcessedDataset | None = st.session_state.processed_datasets.get(active_table)

    tab_preview, tab_schema, tab_cleaning = st.tabs(
        ["First 10 Rows", "Columns & Data Types", "Missing Values & Cleaning"]
    )

    with tab_preview:
        try:
            preview_df, _ = db.execute_safe_query(
                f'SELECT * FROM "{active_table}" LIMIT 10;',
                allowed_tables=[active_table],
            )
            st.dataframe(preview_df, use_container_width=True, hide_index=True)
        except ValueError as exc:
            st.error(str(exc))

    with tab_schema:
        if processed is not None:
            st.dataframe(
                pd.DataFrame(processed.schema_summary),
                use_container_width=True,
                hide_index=True,
            )
        else:
            info = db.get_table_schema(active_table)
            st.dataframe(pd.DataFrame(info["columns"]), use_container_width=True, hide_index=True)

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
            st.dataframe(pd.DataFrame(missing_rows), use_container_width=True, hide_index=True)
        else:
            st.caption("Upload a dataset in this session to inspect its cleaning report.")


def process_question(
    question: str,
    active_table: str,
    db: SQLiteDatabase,
    vector_store: VectorStore,
    gemini: GeminiClient,
) -> None:
    """Run the 4-step Structured RAG pipeline and append results to chat history."""
    st.session_state.messages.append({"role": "user", "content": question})

    pipeline = StructuredRAGPipeline(
        db=db, vector_store=vector_store, gemini_client=gemini
    )

    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        with st.spinner("Understanding question, retrieving data, and reasoning with Gemini..."):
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
                    "answer": f"⚠️ {exc}",
                    "reasoning_explanation": "No answer was generated because the request could not complete safely.",
                    "retrieval_mode": "sql",
                    "sql_query": "",
                    "warnings": [],
                }

        render_assistant_message(msg_payload)
        st.session_state.messages.append(msg_payload)


def main() -> None:
    apply_custom_css()
    db, vector_store, gemini = init_services()
    render_sidebar(db, vector_store, gemini)

    st.markdown(
        """
        <div class="hero-card">
            <h1>Structured RAG Assistant</h1>
            <p>Upload CSV, Excel, or JSON datasets and ask questions in plain English.
            Powered by <b>SQLite</b> (exact calculations), <b>ChromaDB</b> (semantic search),
            and <b>Google Gemini</b> (reasoning).</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if not gemini.is_configured():
        st.warning(
            "**Setup needed:** Copy `.env.example` to `.env`, add your `GEMINI_API_KEY`, "
            "and restart Streamlit to enable embeddings and natural-language answers."
        )

    active_table = st.session_state.active_table
    if not active_table:
        st.markdown(
            """
            <div class="info-card">
                <h3>Welcome! How to get started:</h3>
                <ol>
                    <li>Upload a <b>CSV</b>, <b>Excel (.xlsx)</b>, or <b>JSON</b> file from the sidebar — or click <b>Sales CSV</b> / <b>Employees JSON</b> to try sample data instantly.</li>
                    <li>Inspect the first 10 rows, detected column types, and missing-value summary.</li>
                    <li>Ask any question below — the app automatically chooses SQLite, ChromaDB semantic search, or both.</li>
                </ol>
            </div>
            """,
            unsafe_allow_html=True,
        )
        return

    st.markdown(f"### Dataset Preview: `{active_table}`")
    render_dataset_preview(db, active_table)

    st.divider()
    st.markdown("### Ask Questions About Your Data")

    # Clickable example question buttons.
    cols = st.columns(3)
    for idx, sample_q in enumerate(EXAMPLE_QUESTIONS):
        if cols[idx % 3].button(sample_q, key=f"sample_q_{idx}", use_container_width=True):
            st.session_state.pending_question = sample_q

    # Render previous chat messages.
    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            if msg["role"] == "user":
                st.markdown(msg["content"])
            else:
                render_assistant_message(msg)

    # Accept input from either the chat box or an example button click.
    typed_question = st.chat_input("Ask a question about your uploaded dataset...")
    active_question = typed_question or st.session_state.pending_question
    st.session_state.pending_question = None

    if active_question:
        process_question(active_question, active_table, db, vector_store, gemini)


if __name__ == "__main__":
    main()
