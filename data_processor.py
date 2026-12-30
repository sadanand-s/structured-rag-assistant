"""Dataset loading, cleaning, type detection, and row-text formatting utilities."""

from __future__ import annotations

import io
import json
import re
from dataclasses import dataclass
from typing import Any

import pandas as pd


SUPPORTED_EXTENSIONS = ("csv", "xlsx", "json")


@dataclass
class ProcessedDataset:
    """Container holding a cleaned dataset and metadata about how it was prepared."""

    dataset_name: str
    table_name: str
    dataframe: pd.DataFrame
    raw_preview: pd.DataFrame
    column_mapping: dict[str, str]
    schema_summary: list[dict[str, Any]]
    missing_before: dict[str, int]
    missing_after: dict[str, int]
    cleaning_notes: list[str]
    row_descriptions: list[str]


def sanitize_identifier(name: str, fallback: str = "dataset") -> str:
    """Convert any filename or column header into a safe SQLite identifier."""
    cleaned = str(name).strip().lower()
    # Replace anything that isn't a letter, digit, or underscore with underscores.
    cleaned = re.sub(r"[^a-z0-9_]+", "_", cleaned)
    cleaned = re.sub(r"_+", "_", cleaned).strip("_")
    if not cleaned:
        cleaned = fallback
    if cleaned[0].isdigit():
        cleaned = f"col_{cleaned}"
    # Avoid reserved SQLite keywords as column/table names.
    reserved = {
        "select", "from", "where", "group", "order", "table", "index",
        "insert", "update", "delete", "drop", "create", "alter", "values",
        "join", "union", "limit", "offset", "having", "as", "by", "on",
    }
    if cleaned in reserved:
        cleaned = f"{cleaned}_field"
    return cleaned


def make_unique_columns(columns: list[str]) -> tuple[list[str], dict[str, str]]:
    """Sanitize column names and ensure there are no duplicate SQLite column names."""
    seen: dict[str, int] = {}
    safe_columns: list[str] = []
    mapping: dict[str, str] = {}

    for original in columns:
        base = sanitize_identifier(original, fallback="column")
        count = seen.get(base, 0)
        seen[base] = count + 1
        safe = base if count == 0 else f"{base}_{count + 1}"
        safe_columns.append(safe)
        mapping[safe] = str(original)

    return safe_columns, mapping


def read_uploaded_file(file_bytes: bytes, filename: str) -> pd.DataFrame:
    """Read CSV, Excel (.xlsx), or JSON bytes into a Pandas DataFrame."""
    if not file_bytes:
        raise ValueError("The uploaded file is empty.")

    ext = filename.rsplit(".", 1)[-1].lower() if "." in filename else ""
    if ext not in SUPPORTED_EXTENSIONS:
        raise ValueError(
            f"Unsupported file type '.{ext}'. Please upload a CSV, XLSX, or JSON file."
        )

    buffer = io.BytesIO(file_bytes)

    try:
        if ext == "csv":
            try:
                df = pd.read_csv(buffer)
            except UnicodeDecodeError:
                buffer.seek(0)
                df = pd.read_csv(buffer, encoding="latin-1")
        elif ext == "xlsx":
            df = pd.read_excel(buffer, engine="openpyxl")
        else:
            raw_json = json.loads(file_bytes.decode("utf-8"))
            if isinstance(raw_json, list):
                df = pd.json_normalize(raw_json)
            elif isinstance(raw_json, dict):
                # Support common wrapper objects like {"records": [...]} or {"data": [...]}.
                list_values = [v for v in raw_json.values() if isinstance(v, list)]
                if len(list_values) == 1 and all(isinstance(x, dict) for x in list_values[0]):
                    df = pd.json_normalize(list_values[0])
                else:
                    df = pd.json_normalize([raw_json])
            else:
                raise ValueError("JSON file must contain an object or an array of objects.")
    except ValueError:
        raise
    except Exception as exc:
        raise ValueError(f"Could not parse '{filename}': {exc}") from exc

    if df.empty or len(df.columns) == 0:
        raise ValueError("The dataset contains no rows or columns.")

    # Flatten nested lists/dicts inside cells so SQLite can store them cleanly.
    for col in df.columns:
        df[col] = df[col].apply(
            lambda value: json.dumps(value, ensure_ascii=False)
            if isinstance(value, (dict, list))
            else value
        )

    return df


def infer_sql_type(series: pd.Series) -> str:
    """Map a Pandas Series dtype to a friendly SQLite column type label."""
    if pd.api.types.is_bool_dtype(series):
        return "INTEGER"
    if pd.api.types.is_integer_dtype(series):
        return "INTEGER"
    if pd.api.types.is_float_dtype(series):
        return "REAL"
    if pd.api.types.is_datetime64_any_dtype(series):
        return "TEXT"
    return "TEXT"


def build_row_description(row: pd.Series, row_index: int) -> str:
    """Create a readable natural-language summary of a single row for vector embeddings."""
    parts = [f"Record {row_index + 1}:"]
    for col, val in row.items():
        if pd.isna(val):
            continue
        text = str(val).strip()
        if not text:
            continue
        label = col.replace("_", " ").title()
        parts.append(f"{label}: {text}")
    return " | ".join(parts)


def process_dataset(
    file_bytes: bytes,
    filename: str,
    numeric_missing_strategy: str = "keep_null",
    text_missing_fill: str = "Not Provided",
) -> ProcessedDataset:
    """Load, validate, clean, inspect, and prepare an uploaded dataset for RAG indexing.

    Args:
        file_bytes: Raw bytes from the uploaded file.
        filename: Original filename used to infer format and table name.
        numeric_missing_strategy: One of 'keep_null' (best for accurate AVG/SUM),
            'median', or 'zero'.
        text_missing_fill: Replacement label for missing text/categorical cells.
    """
    raw_df = read_uploaded_file(file_bytes, filename)
    raw_preview = raw_df.head(10).copy()

    # Drop completely empty rows and columns.
    df = raw_df.dropna(how="all").dropna(axis=1, how="all").copy()
    if df.empty:
        raise ValueError("All rows or columns in the uploaded file are empty.")

    safe_cols, col_mapping = make_unique_columns([str(c) for c in df.columns])
    df.columns = safe_cols

    missing_before = {col: int(df[col].isna().sum()) for col in df.columns}
    cleaning_notes: list[str] = []

    dropped_rows = len(raw_df) - len(df)
    if dropped_rows > 0:
        cleaning_notes.append(f"Removed {dropped_rows} completely empty row(s).")

    # Normalize whitespace in object/string columns and convert blank strings to NaN.
    for col in df.columns:
        if df[col].dtype == "object" or pd.api.types.is_string_dtype(df[col]):
            df[col] = df[col].apply(
                lambda v: v.strip() if isinstance(v, str) else v
            )
            df[col] = df[col].replace("", pd.NA)

    # Try parsing date-like string columns into ISO YYYY-MM-DD strings when most values match.
    for col in df.columns:
        if df[col].dtype == "object" or pd.api.types.is_string_dtype(df[col]):
            col_lower = col.lower()
            if any(hint in col_lower for hint in ("date", "time", "created", "updated")):
                non_null = df[col].dropna()
                if len(non_null) > 0:
                    parsed = pd.to_datetime(non_null, errors="coerce", format="mixed")
                    if parsed.notna().mean() >= 0.8:
                        full_parsed = pd.to_datetime(df[col], errors="coerce", format="mixed")
                        df[col] = full_parsed.dt.strftime("%Y-%m-%d")
                        cleaning_notes.append(f"Standardized date column '{col}' to YYYY-MM-DD.")

    # Handle missing values based on column data type.
    for col in df.columns:
        na_count = int(df[col].isna().sum())
        if na_count == 0:
            continue

        if pd.api.types.is_numeric_dtype(df[col]):
            if numeric_missing_strategy == "median":
                median_val = df[col].median()
                if pd.notna(median_val):
                    df[col] = df[col].fillna(median_val)
                    cleaning_notes.append(
                        f"Filled {na_count} missing value(s) in '{col}' with median ({median_val:.2f})."
                    )
            elif numeric_missing_strategy == "zero":
                df[col] = df[col].fillna(0)
                cleaning_notes.append(
                    f"Filled {na_count} missing value(s) in '{col}' with 0."
                )
            else:
                cleaning_notes.append(
                    f"Kept {na_count} missing numeric value(s) in '{col}' as NULL "
                    "so SQL SUM/AVG calculations remain accurate."
                )
        else:
            df[col] = df[col].fillna(text_missing_fill)
            cleaning_notes.append(
                f"Filled {na_count} missing text value(s) in '{col}' with '{text_missing_fill}'."
            )

    if not cleaning_notes:
        cleaning_notes.append("No missing values detected; dataset is already clean.")

    missing_after = {col: int(df[col].isna().sum()) for col in df.columns}

    # Build a clean schema overview for both the UI and Gemini prompts.
    schema_summary: list[dict[str, Any]] = []
    for col in df.columns:
        sample_vals = df[col].dropna().astype(str).unique()[:3].tolist()
        schema_summary.append(
            {
                "column": col,
                "original_name": col_mapping[col],
                "pandas_dtype": str(df[col].dtype),
                "sqlite_type": infer_sql_type(df[col]),
                "non_null_count": int(df[col].notna().sum()),
                "missing_count": int(df[col].isna().sum()),
                "unique_count": int(df[col].nunique(dropna=True)),
                "sample_values": ", ".join(sample_vals),
            }
        )

    base_name = filename.rsplit(".", 1)[0] if "." in filename else filename
    table_name = sanitize_identifier(base_name, fallback="uploaded_data")

    row_descriptions = [
        build_row_description(row, idx) for idx, (_, row) in enumerate(df.iterrows())
    ]

    return ProcessedDataset(
        dataset_name=filename,
        table_name=table_name,
        dataframe=df.reset_index(drop=True),
        raw_preview=raw_preview,
        column_mapping=col_mapping,
        schema_summary=schema_summary,
        missing_before=missing_before,
        missing_after=missing_after,
        cleaning_notes=cleaning_notes,
        row_descriptions=row_descriptions,
    )
