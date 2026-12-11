import csv
import json
import re
from pathlib import Path
from typing import Dict, List, Tuple
import pandas as pd

from app.models.schemas import DocumentChunk


# Excel on Windows commonly exports CSV as cp1252; latin-1 accepts any byte sequence.
_TEXT_ENCODINGS = ("utf-8-sig", "cp1252", "latin-1")


def _read_text(file_path: Path) -> str:
    data = file_path.read_bytes()
    for encoding in _TEXT_ENCODINGS:
        try:
            return data.decode(encoding)
        except UnicodeDecodeError:
            continue
    raise ValueError("Could not decode the file. Please save it as UTF-8.")


def _read_csv(file_path: Path) -> pd.DataFrame:
    import io

    text = _read_text(file_path)
    if not text.strip():
        raise ValueError("Uploaded dataset is empty.")
    try:
        # sep=None sniffs the delimiter (comma, semicolon, tab, pipe).
        return pd.read_csv(io.StringIO(text), dtype=str, keep_default_na=True, sep=None, engine="python")
    except pd.errors.EmptyDataError:
        raise ValueError("Uploaded dataset is empty.")
    except (pd.errors.ParserError, csv.Error):
        try:
            return pd.read_csv(io.StringIO(text), dtype=str, keep_default_na=True)
        except (pd.errors.ParserError, pd.errors.EmptyDataError) as e:
            raise ValueError(f"Could not parse the CSV file: {e}")


def _read_raw_dataframe(file_path: Path) -> pd.DataFrame:
    """Reads a CSV or JSON dataset into a raw pandas DataFrame."""
    suffix = file_path.suffix.lower()
    if suffix == ".csv":
        df = _read_csv(file_path)
        df.columns = [str(c).strip() for c in df.columns]
        return df

    if suffix == ".json":
        try:
            # Keep numbers as written in the file ("649", "24.99"), the same way CSV values
            # are read as text, instead of turning 649 into the float 649.0.
            raw = json.loads(_read_text(file_path), parse_float=str, parse_int=str)
        except json.JSONDecodeError as e:
            raise ValueError(f"Invalid JSON file: {e.msg} (line {e.lineno}, column {e.colno}).")

        if isinstance(raw, list):
            if not raw:
                raise ValueError("Uploaded dataset is empty.")
            if not all(isinstance(item, dict) for item in raw):
                raise ValueError("Unsupported JSON dataset structure. Expected a list of objects, e.g. [{\"question\": ..., \"answer\": ...}].")
            df = pd.DataFrame(raw)
            df.columns = [str(c) for c in df.columns]
            return df
        if isinstance(raw, dict):
            # Common JSON wrapper keys: {"records": [...]}, {"data": [...]}, {"faqs": [...]}
            for key in ("records", "data", "items", "faqs", "rows", "documents"):
                if key in raw and isinstance(raw[key], list):
                    return pd.DataFrame(raw[key])
            # Single record or column-oriented dict
            if all(isinstance(v, list) for v in raw.values()):
                return pd.DataFrame(raw)
            return pd.DataFrame([raw])

        raise ValueError("Unsupported JSON dataset structure. Expected a list of objects or a dictionary of records.")

    raise ValueError(f"Unsupported dataset format '{suffix}'. Only .csv and .json are supported.")


def load_dataset_dataframe(file_path: Path, max_rows: int = 5000) -> Tuple[pd.DataFrame, Dict[str, int]]:
    """
    Loads a CSV or JSON dataset using Pandas and cleans missing or duplicate records.

    Returns:
        (cleaned_dataframe, cleaning_stats)
    """
    if not file_path.exists():
        raise FileNotFoundError(f"Dataset file not found at path: {file_path}")

    df = _read_raw_dataframe(file_path)
    df.columns = [str(c).strip() for c in df.columns]
    raw_rows = int(len(df))
    if raw_rows == 0:
        raise ValueError("Uploaded dataset is empty.")

    if raw_rows > max_rows:
        raise ValueError(
            f"Dataset contains {raw_rows} rows, which exceeds the {max_rows}-row limit."
        )

    # Normalize string whitespace and convert empty strings to NA
    for col in df.columns:
        df[col] = df[col].apply(
            lambda v: pd.NA if pd.isna(v) or str(v).strip() == "" or str(v).strip().lower() == "nan" else str(v).strip()
        )

    # Drop completely empty rows
    before_missing = len(df)
    df = df.dropna(how="all")

    # If standard Q&A columns exist, require both question and answer to be non-missing
    lower_cols = {c.lower(): c for c in df.columns}
    if "question" in lower_cols and "answer" in lower_cols:
        df = df.dropna(subset=[lower_cols["question"], lower_cols["answer"]])
    else:
        # Otherwise require at least half of columns (minimum 1) to be non-missing
        min_non_null = max(1, len(df.columns) // 2)
        df = df.dropna(thresh=min_non_null)

    dropped_missing = int(before_missing - len(df))

    # Drop duplicate records (check content columns when an ID column exists)
    before_dupes = len(df)
    df = df.drop_duplicates()
    content_cols = [c for c in df.columns if c.lower() not in {"id", "row_id", "index"}]
    if content_cols:
        # Near-duplicates too: rows that differ only in case, spacing or
        # punctuation ("Is parking free?" vs "is parking  free") count as one.
        def _norm(value) -> str:
            text = "" if pd.isna(value) else str(value).lower()
            return re.sub(r"\s+", " ", re.sub(r"[^\w\s]", " ", text)).strip()

        dedupe_key = df[content_cols].apply(lambda row: "|".join(_norm(v) for v in row), axis=1)
        df = df[~dedupe_key.duplicated()]
    dropped_duplicates = int(before_dupes - len(df))

    df = df.fillna("").reset_index(drop=True)
    if len(df) == 0:
        raise ValueError("Dataset has no valid rows remaining after cleaning missing/duplicate records.")

    stats = {
        "raw_rows": raw_rows,
        "dropped_missing": dropped_missing,
        "dropped_duplicates": dropped_duplicates,
        "clean_rows": int(len(df)),
        "columns": int(len(df.columns)),
    }
    return df, stats


def _format_row_text(row: pd.Series, columns: List[str]) -> Tuple[str, str]:
    """
    Converts a single dataset row into a clean searchable text chunk and section heading.
    """
    lower_map = {c.lower(): c for c in columns}
    category = ""
    for cat_key in ("category", "topic", "department", "genre", "type", "subject"):
        if cat_key in lower_map and str(row[lower_map[cat_key]]).strip():
            category = str(row[lower_map[cat_key]]).strip()
            break

    lines: List[str] = []
    if category:
        lines.append(f"[{category.upper()}]")

    for col in columns:
        val = str(row[col]).strip()
        if not val:
            continue
        pretty_col = col.replace("_", " ").strip().title()
        lines.append(f"{pretty_col}: {val}")

    text = "\n".join(lines).strip()
    heading = category or "Dataset Record"
    return text, heading


def parse_dataset(
    document_id: str,
    file_path: Path,
    display_name: str = None,
    max_rows: int = 5000,
) -> Tuple[List[DocumentChunk], Dict[str, int], pd.DataFrame]:
    """
    Reads, cleans, and converts each useful CSV/JSON row into a DocumentChunk
    while preserving original row metadata in `row_data`.
    """
    df, stats = load_dataset_dataframe(file_path, max_rows=max_rows)
    doc_name = display_name or file_path.name
    columns = list(df.columns)
    chunks: List[DocumentChunk] = []

    for idx, row in df.iterrows():
        text, heading = _format_row_text(row, columns)
        if not text:
            continue

        row_dict = {str(col): str(row[col]) for col in columns}
        row_num = idx + 1
        chunks.append(
            DocumentChunk(
                chunk_id=f"{document_id}_row{row_num}",
                document_id=document_id,
                document_name=doc_name,
                page_number=row_num,  # 1-indexed row number for consistent citation references
                text=text,
                section_heading=heading,
                char_count=len(text),
                row_data=row_dict,
            )
        )

    return chunks, stats, df
