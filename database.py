"""Safe SQLite storage, schema inspection, and read-only SELECT execution."""

from __future__ import annotations

import os
import re
import sqlite3
from pathlib import Path
from typing import Any

import pandas as pd

from data_processor import sanitize_identifier


DEFAULT_DB_PATH = Path("data") / "structured_rag.db"
MAX_RESULT_ROWS = 200

# Keywords that must never appear in user-triggered analytical SQL queries.
FORBIDDEN_SQL_KEYWORDS = re.compile(
    r"\b("
    r"INSERT|UPDATE|DELETE|DROP|ALTER|CREATE|REPLACE|TRUNCATE|"
    r"ATTACH|DETACH|PRAGMA|VACUUM|REINDEX|ANALYZE|GRANT|REVOKE|"
    r"BEGIN|COMMIT|ROLLBACK|SAVEPOINT|RELEASE|EXEC|EXECUTE"
    r")\b",
    re.IGNORECASE,
)

# SQLite internal metadata tables must stay hidden from generated queries.
FORBIDDEN_SYSTEM_TABLES = re.compile(
    r"\b(sqlite_master|sqlite_schema|sqlite_temp_master|sqlite_temp_schema|sqlite_sequence)\b",
    re.IGNORECASE,
)


def _strip_sql_comments_and_strings(sql: str) -> str:
    """Remove string literals and comments before checking SQL keywords."""
    # Remove single-quoted and double-quoted strings (handling escaped quotes).
    cleaned = re.sub(r"'(?:''|[^'])*'", "''", sql)
    # Remove block comments /* ... */ and line comments -- ...
    cleaned = re.sub(r"/\*.*?\*/", " ", cleaned, flags=re.DOTALL)
    cleaned = re.sub(r"--[^\n]*", " ", cleaned)
    return cleaned.strip()


def validate_select_sql(sql: str, allowed_tables: list[str]) -> str:
    """Validate that a SQL query is a single safe read-only SELECT statement.

    Raises:
        ValueError: If the query violates safety rules or touches disallowed tables.
    """
    if not sql or not sql.strip():
        raise ValueError("Generated SQL query is empty.")

    stripped = sql.strip()
    # Allow a single optional trailing semicolon.
    if stripped.endswith(";"):
        stripped = stripped[:-1].strip()

    sanitized_for_check = _strip_sql_comments_and_strings(stripped)

    if ";" in sanitized_for_check:
        raise ValueError("Only a single SELECT statement is allowed.")

    if not re.match(r"^(SELECT|WITH)\b", sanitized_for_check, flags=re.IGNORECASE):
        raise ValueError("Only read-only SELECT (or WITH ... SELECT) statements are allowed.")

    forbidden_match = FORBIDDEN_SQL_KEYWORDS.search(sanitized_for_check)
    if forbidden_match:
        raise ValueError(
            f"Blocked disallowed SQL keyword: '{forbidden_match.group(0).upper()}'."
        )

    if FORBIDDEN_SYSTEM_TABLES.search(sanitized_for_check):
        raise ValueError("Access to SQLite internal system tables is not allowed.")

    # Confirm FROM / JOIN references only point to allowed uploaded tables (or CTE aliases).
    cte_names = {
        match.group(1).lower()
        for match in re.finditer(
            r"(?:\bWITH\b|,)\s*([a-zA-Z_][a-zA-Z0-9_]*)\s+AS\s*\(",
            sanitized_for_check,
            flags=re.IGNORECASE,
        )
    }
    allowed_lower = {t.lower() for t in allowed_tables} | cte_names

    referenced_tables = re.findall(
        r"\b(?:FROM|JOIN)\s+([`\"']?[a-zA-Z_][a-zA-Z0-9_]*[`\"']?)",
        sanitized_for_check,
        flags=re.IGNORECASE,
    )
    for raw_ref in referenced_tables:
        table_ref = raw_ref.strip("`\"'").lower()
        if table_ref not in allowed_lower:
            raise ValueError(
                f"Query references table '{table_ref}', which is not in the uploaded datasets "
                f"({', '.join(allowed_tables)})."
            )

    return stripped


class SQLiteDatabase:
    """Manages SQLite storage for uploaded datasets with strict read-only querying."""

    def __init__(self, db_path: str | Path = DEFAULT_DB_PATH) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        # Ensure the database file exists so read-only URI mode always succeeds.
        if not self.db_path.exists():
            with sqlite3.connect(self.db_path):
                pass

    def _connect_write(self) -> sqlite3.Connection:
        return sqlite3.connect(self.db_path)

    def _connect_read_only(self, allowed_tables: list[str] | None = None) -> sqlite3.Connection:
        """Open SQLite in engine-enforced read-only mode with an optional authorizer."""
        # SQLite URI paths need forward slashes on Windows.
        posix_path = self.db_path.resolve().as_posix()
        conn = sqlite3.connect(f"file:{posix_path}?mode=ro", uri=True)

        if allowed_tables is not None:
            allowed_lower = {t.lower() for t in allowed_tables}

            def authorizer(action: int, arg1: Any, arg2: Any, db_name: Any, trigger: Any) -> int:
                if action == sqlite3.SQLITE_SELECT:
                    return sqlite3.SQLITE_OK
                if action == sqlite3.SQLITE_FUNCTION:
                    return sqlite3.SQLITE_OK
                if action == sqlite3.SQLITE_RECURSIVE:
                    return sqlite3.SQLITE_OK
                if action == sqlite3.SQLITE_READ:
                    if arg1 is None or str(arg1).lower() in allowed_lower:
                        return sqlite3.SQLITE_OK
                    return sqlite3.SQLITE_DENY
                return sqlite3.SQLITE_DENY

            conn.set_authorizer(authorizer)

        return conn

    def save_dataframe(self, df: pd.DataFrame, table_name: str) -> str:
        """Store a cleaned Pandas DataFrame in SQLite, replacing an existing table of the same name."""
        safe_table = sanitize_identifier(table_name, fallback="uploaded_data")
        with self._connect_write() as conn:
            df.to_sql(safe_table, conn, if_exists="replace", index=False)
        return safe_table

    def list_tables(self) -> list[str]:
        """Return all user-uploaded table names currently stored in SQLite."""
        with self._connect_read_only() as conn:
            cursor = conn.execute(
                "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%' ORDER BY name;"
            )
            return [row[0] for row in cursor.fetchall()]

    def get_table_schema(self, table_name: str) -> dict[str, Any]:
        """Return column types, row count, and sample rows for a single uploaded table."""
        safe_table = sanitize_identifier(table_name)
        tables = self.list_tables()
        if safe_table not in tables:
            raise ValueError(f"Table '{safe_table}' does not exist.")

        with self._connect_read_only() as conn:
            cols_info = conn.execute(f'PRAGMA table_info("{safe_table}");').fetchall()
            row_count = conn.execute(f'SELECT COUNT(*) FROM "{safe_table}";').fetchone()[0]
            sample_df = pd.read_sql_query(f'SELECT * FROM "{safe_table}" LIMIT 5;', conn)

        columns = [
            {"name": row[1], "type": row[2] or "TEXT"}
            for row in cols_info
        ]
        return {
            "table_name": safe_table,
            "row_count": int(row_count),
            "columns": columns,
            "sample_rows": sample_df.to_dict(orient="records"),
        }

    def get_schema_prompt_context(self, table_names: list[str] | None = None) -> str:
        """Format schema details as clear text for Gemini query understanding."""
        tables = table_names or self.list_tables()
        if not tables:
            return "No tables are currently loaded in SQLite."

        sections: list[str] = []
        for tbl in tables:
            info = self.get_table_schema(tbl)
            col_lines = [f"  - {c['name']} ({c['type']})" for c in info["columns"]]
            sample_preview = info["sample_rows"][:3]
            sections.append(
                f"Table: {info['table_name']} (Rows: {info['row_count']})\n"
                f"Columns:\n" + "\n".join(col_lines) + "\n"
                f"Sample rows: {sample_preview}"
            )
        return "\n\n".join(sections)

    def execute_safe_query(
        self,
        sql: str,
        allowed_tables: list[str] | None = None,
        max_rows: int = MAX_RESULT_ROWS,
    ) -> tuple[pd.DataFrame, str]:
        """Validate and execute a read-only SELECT query against uploaded tables only."""
        available = allowed_tables if allowed_tables is not None else self.list_tables()
        if not available:
            raise ValueError("No datasets are loaded in SQLite yet.")

        validated_sql = validate_select_sql(sql, available)

        conn = self._connect_read_only(allowed_tables=available)
        try:
            cursor = conn.execute(validated_sql)
            columns = [desc[0] for desc in (cursor.description or [])]
            rows = cursor.fetchmany(max_rows)
            df = pd.DataFrame(rows, columns=columns)
        except sqlite3.Error as exc:
            raise ValueError(f"SQL execution failed: {exc}") from exc
        finally:
            conn.close()

        return df, validated_sql

    def delete_table(self, table_name: str) -> None:
        """Drop an uploaded table from SQLite."""
        safe_table = sanitize_identifier(table_name)
        with self._connect_write() as conn:
            conn.execute(f'DROP TABLE IF EXISTS "{safe_table}";')

    def get_status(self) -> dict[str, Any]:
        """Return lightweight status metadata for the Streamlit sidebar."""
        tables = self.list_tables()
        size_kb = os.path.getsize(self.db_path) / 1024 if self.db_path.exists() else 0.0
        return {
            "connected": self.db_path.exists(),
            "path": str(self.db_path),
            "size_kb": round(size_kb, 1),
            "tables": tables,
            "table_count": len(tables),
        }
