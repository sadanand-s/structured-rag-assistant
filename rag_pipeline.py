"""Four-step Structured RAG pipeline: Understand -> Retrieve -> Reason -> Answer."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import pandas as pd

from database import SQLiteDatabase
from gemini_client import GeminiAPIError, GeminiClient
from vector_store import VectorStore


QUERY_UNDERSTANDING_SYSTEM = """You are a senior data engineer helping analyze structured SQLite datasets.
Given a user's question and the available SQLite schema, output ONLY a valid JSON object describing how to retrieve the exact data needed.

Rules:
1. Choose retrieval_mode carefully:
   - "sql": For exact counts, sums, averages, min/max, rankings, grouping, filtering, sorting, top-N, or dataset-wide summaries.
   - "vector": For fuzzy/semantic lookups on text descriptions (e.g., "complaints", "unhappy customers", "delivery issues", "mentions of durability").
   - "hybrid": When BOTH exact structured context AND semantic text matches are helpful (e.g., "summarize insights", "show complaints and their total revenue").
2. When writing sql_query:
   - Write ONLY a single SQLite-compatible SELECT statement.
   - Never use INSERT, UPDATE, DELETE, DROP, ALTER, CREATE, or PRAGMA.
   - Use ONLY exact table names and column names from the provided schema.
   - Prefer clean column aliases for aggregations (e.g., total_sales, avg_salary, record_count).
   - For general "summarize insights" questions, write an informative SQL aggregation (counts, sums/averages on numeric columns, top categories) with LIMIT.
3. If the user asks for something that does not exist in the schema (e.g., asking for salary when there is no salary column), set sql_query to "" and note it clearly in reasoning_plan.

Return this JSON shape:
{
  "intent": "Short label of what the user wants",
  "retrieval_mode": "sql" | "vector" | "hybrid",
  "target_tables": ["table_name"],
  "relevant_columns": ["col1", "col2"],
  "filters": ["any filter conditions detected"],
  "sql_query": "SELECT ...",
  "semantic_query": "Focused phrase for vector search or empty string",
  "reasoning_plan": "1-2 simple sentences explaining why this retrieval method was chosen"
}"""


ANSWER_SYSTEM = """You are Structured RAG Assistant, a helpful and strictly factual data analyst.
Answer the user's question using ONLY the retrieved SQLite results and/or semantic search records provided.

Strict reliability rules:
- NEVER invent, guess, or fabricate numbers, rows, customers, or facts.
- If the retrieved data does not contain enough information to answer (or a requested column does not exist), clearly state that the information is unavailable in the uploaded dataset.
- Quote exact numbers accurately from the retrieved data.
- Keep explanations clear, beginner-friendly, and structured.

Return ONLY a valid JSON object with this exact shape:
{
  "answer": "Clear natural-language answer grounded strictly in retrieved data.",
  "simple_reasoning": "A brief, beginner-friendly explanation of how the answer was derived from the data."
}"""


@dataclass
class RAGResult:
    """Complete output returned to the Streamlit UI for each user question."""

    question: str
    answer: str
    reasoning_explanation: str
    retrieval_mode: str
    sql_query: str = ""
    sql_rows: pd.DataFrame = field(default_factory=pd.DataFrame)
    vector_rows: pd.DataFrame = field(default_factory=pd.DataFrame)
    source_rows: pd.DataFrame = field(default_factory=pd.DataFrame)
    query_plan: dict[str, Any] = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)


class StructuredRAGPipeline:
    """Coordinates Query Understanding, SQLite/ChromaDB Retrieval, and Gemini Reasoning."""

    def __init__(
        self,
        db: SQLiteDatabase,
        vector_store: VectorStore,
        gemini_client: GeminiClient,
    ) -> None:
        self.db = db
        self.vector_store = vector_store
        self.gemini = gemini_client

    def _understand_query(
        self, question: str, active_table: str, schema_context: str
    ) -> dict[str, Any]:
        """Step 1: Ask Gemini to interpret intent, tables, columns, and retrieval mode."""
        prompt = (
            f"Active table name: {active_table}\n\n"
            f"Available SQLite Schema:\n{schema_context}\n\n"
            f"User Question: {question}"
        )
        plan = self.gemini.generate_json(
            prompt=prompt,
            system_instruction=QUERY_UNDERSTANDING_SYSTEM,
            max_output_tokens=700,
        )

        mode = str(plan.get("retrieval_mode", "sql")).lower().strip()
        if mode not in {"sql", "vector", "hybrid"}:
            mode = "sql"
        plan["retrieval_mode"] = mode

        if not plan.get("target_tables"):
            plan["target_tables"] = [active_table]

        return plan

    def _repair_sql(
        self, question: str, bad_sql: str, error_message: str, schema_context: str
    ) -> str:
        """Ask Gemini once to fix an invalid SQLite SELECT query."""
        prompt = (
            f"The following SQLite SELECT query failed.\n"
            f"User Question: {question}\n"
            f"Schema:\n{schema_context}\n\n"
            f"Failed SQL:\n{bad_sql}\n"
            f"Error: {error_message}\n\n"
            "Return ONLY a JSON object: {\"sql_query\": \"SELECT ...\"}"
        )
        repaired = self.gemini.generate_json(
            prompt=prompt,
            system_instruction="Fix the query into a single valid read-only SQLite SELECT statement using only the given schema.",
            max_output_tokens=400,
        )
        return str(repaired.get("sql_query", "")).strip()

    def _dataframe_to_prompt_text(self, df: pd.DataFrame, max_rows: int = 25) -> str:
        if df.empty:
            return "No rows returned."
        preview = df.head(max_rows)
        suffix = (
            f"\n... (showing first {max_rows} of {len(df)} retrieved rows)"
            if len(df) > max_rows
            else ""
        )
        return preview.to_json(orient="records", indent=2, force_ascii=False) + suffix

    def run(self, question: str, active_table: str, top_k: int = 5) -> RAGResult:
        """Execute the full Structured RAG workflow for a natural-language question."""
        cleaned_question = question.strip()
        if not cleaned_question:
            raise ValueError("Please enter a question.")

        if not self.gemini.is_configured():
            raise GeminiAPIError(
                "GEMINI_API_KEY is not set. Add your key to .env and restart the app "
                "to enable Gemini reasoning and embeddings."
            )

        schema_context = self.db.get_schema_prompt_context([active_table])
        warnings: list[str] = []

        # --- Step 1: Query Understanding ---
        plan = self._understand_query(cleaned_question, active_table, schema_context)
        retrieval_mode = plan["retrieval_mode"]
        raw_sql = str(plan.get("sql_query") or "").strip()
        semantic_query = str(plan.get("semantic_query") or cleaned_question).strip()

        # --- Step 2: Data Retrieval (SQLite, ChromaDB, or both) ---
        sql_df = pd.DataFrame()
        executed_sql = ""
        vector_df = pd.DataFrame()

        if retrieval_mode in {"sql", "hybrid"} and raw_sql:
            try:
                sql_df, executed_sql = self.db.execute_safe_query(
                    raw_sql, allowed_tables=[active_table]
                )
            except ValueError as first_err:
                # One lightweight repair attempt for syntax/column mistakes.
                try:
                    fixed_sql = self._repair_sql(
                        cleaned_question, raw_sql, str(first_err), schema_context
                    )
                    if fixed_sql:
                        sql_df, executed_sql = self.db.execute_safe_query(
                            fixed_sql, allowed_tables=[active_table]
                        )
                    else:
                        warnings.append(f"SQL retrieval skipped: {first_err}")
                except Exception as second_err:
                    warnings.append(
                        f"SQL retrieval could not run ({second_err}). Falling back to semantic search."
                    )
                    if retrieval_mode == "sql":
                        retrieval_mode = "vector"

        if retrieval_mode in {"vector", "hybrid"}:
            try:
                vector_df = self.vector_store.semantic_search(
                    table_name=active_table,
                    query=semantic_query or cleaned_question,
                    gemini_client=self.gemini,
                    top_k=top_k,
                )
                if vector_df.empty:
                    warnings.append(
                        "No vector records were found in ChromaDB for this dataset."
                    )
            except GeminiAPIError as emb_err:
                warnings.append(f"Semantic search unavailable: {emb_err}")

        # Choose the clearest source table to display alongside the answer.
        if not sql_df.empty:
            source_rows = sql_df
        elif not vector_df.empty:
            source_rows = vector_df
        else:
            source_rows = pd.DataFrame()

        # --- Step 3: Gemini Reasoning ---
        reasoning_prompt = (
            f"User Question:\n{cleaned_question}\n\n"
            f"Dataset Schema:\n{schema_context}\n\n"
            f"Query Understanding Plan:\n"
            f"- Intent: {plan.get('intent', '')}\n"
            f"- Retrieval Mode Used: {retrieval_mode}\n"
            f"- Reasoning Plan: {plan.get('reasoning_plan', '')}\n\n"
            f"Executed SQL Query:\n{executed_sql or 'None'}\n\n"
            f"SQLite Retrieved Results:\n{self._dataframe_to_prompt_text(sql_df)}\n\n"
            f"ChromaDB Semantic Search Results:\n{self._dataframe_to_prompt_text(vector_df)}\n\n"
            f"Retrieval Warnings: {warnings or 'None'}\n\n"
            "Generate the final grounded answer and simple reasoning explanation."
        )

        # --- Step 4: Answer Generation ---
        final_payload = self.gemini.generate_json(
            prompt=reasoning_prompt,
            system_instruction=ANSWER_SYSTEM,
            max_output_tokens=1200,
        )

        answer = str(
            final_payload.get("answer")
            or "I could not find enough information in the uploaded dataset to answer that."
        ).strip()
        simple_reasoning = str(
            final_payload.get("simple_reasoning")
            or plan.get("reasoning_plan")
            or "Retrieved matching rows from the uploaded dataset and summarized the results."
        ).strip()

        return RAGResult(
            question=cleaned_question,
            answer=answer,
            reasoning_explanation=simple_reasoning,
            retrieval_mode=retrieval_mode,
            sql_query=executed_sql,
            sql_rows=sql_df,
            vector_rows=vector_df,
            source_rows=source_rows,
            query_plan=plan,
            warnings=warnings,
        )
