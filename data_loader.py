"""CSV loading and validation helpers for the AI Data Analyst Agent."""
from __future__ import annotations

from pathlib import Path
from typing import Any
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent
DEFAULT_DATASET = BASE_DIR / "sales_data.csv"

DATE_HINTS = ("date", "time", "timestamp")


def load_csv(source: Any) -> pd.DataFrame:
    """Load a CSV path or Streamlit UploadedFile without mutating source data."""
    try:
        df = pd.read_csv(source)
    except UnicodeDecodeError:
        if hasattr(source, "seek"):
            source.seek(0)
        df = pd.read_csv(source, encoding="latin-1")
    except Exception as exc:
        raise ValueError(f"Could not read this CSV file: {exc}") from exc

    if df.empty:
        raise ValueError("The CSV file contains no data rows.")
    if len(df.columns) == 0:
        raise ValueError("The CSV file does not contain any columns.")

    # Convert likely date columns to datetime for analysis; original values are
    # retained as parsed values in the in-memory copy, not written back to disk.
    for col in df.columns:
        if any(hint in str(col).lower() for hint in DATE_HINTS):
            parsed = pd.to_datetime(df[col], errors="coerce")
            if parsed.notna().any():
                df[col] = parsed

    return df


def load_default_dataset() -> pd.DataFrame:
    """Load the bundled practice dataset."""
    if not DEFAULT_DATASET.exists():
        raise FileNotFoundError(
            "sales_data.csv was not found. Place it in the project root folder."
        )
    return load_csv(DEFAULT_DATASET)


def dataset_snapshot(df: pd.DataFrame) -> dict[str, Any]:
    """Return a compact dataset profile suitable for the agent prompt."""
    return {
        "rows": int(df.shape[0]),
        "columns": int(df.shape[1]),
        "column_names": [str(c) for c in df.columns],
        "dtypes": {str(k): str(v) for k, v in df.dtypes.items()},
        "missing_values": {str(k): int(v) for k, v in df.isna().sum().items()},
        "duplicate_rows": int(df.duplicated().sum()),
        "sample": df.head(3).replace({pd.NA: None}).to_dict(orient="records"),
    }
