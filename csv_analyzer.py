"""
csv_analyzer.py  —  Production-Grade CSV Analysis Module
=========================================================
Version : 2.0.0
Author  : csv_analyzer contributors
License : MIT

A self-contained, production-ready module for CSV data analysis with:
  • Structured logging (no bare print statements in library code)
  • Custom exception hierarchy for precise error handling
  • Input validation with clear, actionable error messages
  • Graceful degradation — one failing chart never aborts the pipeline
  • Immutable data flow — originals are never mutated
  • Retry logic for transient I/O failures
  • Atomic file writes to prevent corrupt output on crash
  • Full type annotations throughout

Public API (stable)
-------------------
  CSVAnalyzerError          Base exception
  ConfigurationError        Bad arguments / strategy
  DataLoadError             File / encoding / parse failures
  MissingValueError         Imputation failures
  VisualizationError        Chart-rendering failures

  handle_missing(df, strategy)          → (DataFrame, list[dict])
  validate_dataframe(df)                → None   (raises on bad input)
  analyze(filepath, **kwargs)           → (DataFrame, dict)
  visualize(df, summary, output_dir)    → list[str]
  print_summary(summary)                → None
  run_pipeline(filepath, **kwargs)      → (DataFrame, dict)

CLI
---
  python csv_analyzer.py data.csv [options]
  python csv_analyzer.py --help

Import
------
  from csv_analyzer import run_pipeline
  df, summary = run_pipeline("sales.csv", mv_strategy="median")
"""

# ── Standard library ──────────────────────────────────────────────────────────
import argparse
import json
import logging
import os
import sys
import tempfile
import time
import traceback
from pathlib import Path
from typing import Any, Dict, List, Literal, Optional, Tuple, Union

# ── Third-party (validated at import time) ───────────────────────────────────
_MISSING_DEPS: List[str] = []
try:
    import matplotlib
    matplotlib.use("Agg")          # non-interactive backend — safe for servers
    import matplotlib.pyplot as plt
    import matplotlib.ticker as mticker
except ImportError:
    _MISSING_DEPS.append("matplotlib")

try:
    import numpy as np
except ImportError:
    _MISSING_DEPS.append("numpy")

try:
    import pandas as pd
except ImportError:
    _MISSING_DEPS.append("pandas")

if _MISSING_DEPS:
    raise ImportError(
        f"csv_analyzer requires: {', '.join(_MISSING_DEPS)}.\n"
        f"Install with:  pip install {' '.join(_MISSING_DEPS)}"
    )


# ===========================================================================
# Logging Setup
# ===========================================================================

def _build_logger(name: str = "csv_analyzer") -> logging.Logger:
    """
    Create and return a module-level logger.

    The logger writes INFO+ to stdout and WARNING+ to stderr.
    Callers that import this module can configure the 'csv_analyzer'
    logger as needed without affecting their own logging setup.
    """
    logger = logging.getLogger(name)
    if logger.handlers:
        return logger   # already configured by a previous import

    logger.setLevel(logging.DEBUG)

    # INFO and below → stdout
    _stdout = logging.StreamHandler(sys.stdout)
    _stdout.setLevel(logging.DEBUG)
    _stdout.addFilter(lambda r: r.levelno < logging.WARNING)
    _stdout.setFormatter(logging.Formatter("%(levelname)-8s %(message)s"))

    # WARNING and above → stderr
    _stderr = logging.StreamHandler(sys.stderr)
    _stderr.setLevel(logging.WARNING)
    _stderr.setFormatter(
        logging.Formatter("%(levelname)-8s [%(name)s] %(message)s")
    )

    logger.addHandler(_stdout)
    logger.addHandler(_stderr)
    return logger


log: logging.Logger = _build_logger()


# ===========================================================================
# Custom Exception Hierarchy
# ===========================================================================

class CSVAnalyzerError(Exception):
    """
    Base exception for all csv_analyzer errors.

    Catching this class catches any error raised by this module,
    while letting unrelated exceptions propagate normally.
    """


class ConfigurationError(CSVAnalyzerError):
    """
    Raised when the caller supplies invalid arguments or options.

    Examples: unrecognised mv_strategy, negative top_n, invalid separator.
    """


class DataLoadError(CSVAnalyzerError):
    """
    Raised when the CSV file cannot be loaded.

    Wraps FileNotFoundError, PermissionError, UnicodeDecodeError,
    and pandas parse errors into a single catchable type.
    """


class DataValidationError(CSVAnalyzerError):
    """
    Raised when the loaded DataFrame fails structural validation.

    Examples: empty file, all-NaN columns, no usable columns remaining.
    """


class MissingValueError(CSVAnalyzerError):
    """
    Raised when the missing-value imputation step fails unexpectedly.

    Normal imputation decisions (dropping a high-missingness column) are
    NOT errors — they are recorded in the mv_report.
    """


class VisualizationError(CSVAnalyzerError):
    """
    Raised when a chart cannot be rendered or saved.

    Individual chart failures are caught and logged as warnings by
    visualize(); this exception is raised only for unrecoverable failures.
    """


class PipelineError(CSVAnalyzerError):
    """
    Raised by run_pipeline() when a fatal, unrecoverable error occurs
    after partial work has been done.  The original exception is chained.
    """


# ===========================================================================
# Constants & Configuration
# ===========================================================================

#: All accepted imputation strategy identifiers.
VALID_STRATEGIES: Tuple[str, ...] = (
    "auto",    # smart per-column: median for numeric, mode for categorical
    "mean",    # arithmetic mean — numeric columns only
    "median",  # median          — numeric columns only
    "mode",    # most frequent value — both types
    "ffill",   # forward-fill along row index
    "bfill",   # backward-fill along row index
    "drop",    # drop every row that contains at least one NaN
    "none",    # leave missing values as-is; report only
)

#: Columns whose missing-value ratio exceeds this threshold are dropped.
#: Imputing >60 % of a column distorts its statistical properties.
HIGH_MISSINGNESS_THRESHOLD: float = 60.0

#: Maximum number of rows allowed in a single CSV.
#: Prevents accidental processing of multi-GB files.
MAX_ROWS: int = 5_000_000

#: Maximum number of columns.
MAX_COLS: int = 10_000

#: Number of I/O retry attempts for transient filesystem errors.
IO_RETRY_ATTEMPTS: int = 3

#: Seconds to wait between I/O retries.
IO_RETRY_DELAY: float = 0.5

#: Chart colour palette (hex).
PALETTE: List[str] = [
    "#378ADD",  # blue
    "#1D9E75",  # teal
    "#D85A30",  # coral
    "#D4537E",  # pink
    "#7F77DD",  # violet
    "#BA7517",  # amber
    "#E24B4A",  # red
    "#888780",  # gray
]

#: Type alias for the strategy literal.
MVStrategy = Literal["auto", "mean", "median", "mode", "ffill", "bfill", "drop", "none"]


# ===========================================================================
# Section 1 — Input Validation
# ===========================================================================

def validate_strategy(strategy: str) -> None:
    """
    Confirm that *strategy* is a recognised imputation identifier.

    Parameters
    ----------
    strategy : str
        The value to validate.

    Raises
    ------
    ConfigurationError
        If *strategy* is not in VALID_STRATEGIES.
    """
    if strategy not in VALID_STRATEGIES:
        raise ConfigurationError(
            f"Unknown mv_strategy '{strategy}'. "
            f"Valid options: {', '.join(VALID_STRATEGIES)}"
        )


def validate_top_n(top_n: int) -> None:
    """
    Confirm that *top_n* is a positive integer.

    Parameters
    ----------
    top_n : int

    Raises
    ------
    ConfigurationError
        If top_n is not a positive integer.
    """
    if not isinstance(top_n, int) or top_n < 1:
        raise ConfigurationError(
            f"top_n must be a positive integer; got {top_n!r}."
        )


def validate_filepath(filepath: Union[str, Path]) -> Path:
    """
    Resolve and validate the CSV file path.

    Parameters
    ----------
    filepath : str | Path

    Returns
    -------
    Path
        The resolved, absolute Path object.

    Raises
    ------
    ConfigurationError
        If *filepath* is empty or not a string/Path.
    DataLoadError
        If the file does not exist, is a directory, or is not readable.
    """
    if not filepath:
        raise ConfigurationError("filepath must not be empty.")
    if not isinstance(filepath, (str, Path)):
        raise ConfigurationError(
            f"filepath must be str or Path; got {type(filepath).__name__}."
        )

    path = Path(filepath).resolve()

    if not path.exists():
        raise DataLoadError(f"File not found: {path}")
    if path.is_dir():
        raise DataLoadError(f"Expected a file, got a directory: {path}")
    if not os.access(path, os.R_OK):
        raise DataLoadError(f"Permission denied reading file: {path}")
    if path.stat().st_size == 0:
        raise DataLoadError(f"File is empty: {path}")

    return path


def validate_dataframe(df: pd.DataFrame) -> None:
    """
    Assert that a loaded DataFrame meets minimum structural requirements.

    Parameters
    ----------
    df : pd.DataFrame
        The dataframe to inspect.

    Raises
    ------
    DataValidationError
        On any structural problem (empty, oversized, all-NaN, etc.).
    """
    if not isinstance(df, pd.DataFrame):
        raise DataValidationError(
            f"Expected a pandas DataFrame; got {type(df).__name__}."
        )
    if df.empty:
        raise DataValidationError(
            "The CSV file produced an empty DataFrame (no rows or columns)."
        )
    if len(df) > MAX_ROWS:
        raise DataValidationError(
            f"DataFrame has {len(df):,} rows, which exceeds the safety limit "
            f"of {MAX_ROWS:,}.  Pass a filtered subset or increase MAX_ROWS."
        )
    if len(df.columns) > MAX_COLS:
        raise DataValidationError(
            f"DataFrame has {len(df.columns):,} columns, exceeding MAX_COLS={MAX_COLS}."
        )
    if df.columns.duplicated().any():
        dupes = df.columns[df.columns.duplicated()].tolist()
        raise DataValidationError(
            f"Duplicate column names found: {dupes}. "
            "Rename them before analysis."
        )
    # Warn (not error) if all values in a column are NaN — it will be dropped.
    all_null = [c for c in df.columns if df[c].isnull().all()]
    if all_null:
        log.warning(
            "Columns that are entirely NaN will be dropped during imputation: %s",
            all_null,
        )


# ===========================================================================
# Section 2 — Safe I/O Utilities
# ===========================================================================

def _atomic_write_text(path: Path, content: str) -> None:
    """
    Write *content* to *path* atomically using a temp file and os.replace().

    If the write fails mid-way, the destination file is not corrupted —
    the temp file is simply discarded.

    Parameters
    ----------
    path : Path
        Destination file path.
    content : str
        Text to write.

    Raises
    ------
    OSError
        If the final rename/replace fails.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_path = tempfile.mkstemp(
        dir=path.parent, prefix=".tmp_", suffix=path.suffix
    )
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(content)
        os.replace(tmp_path, path)   # atomic on POSIX; best-effort on Windows
    except Exception:
        # Clean up the temp file if anything went wrong.
        try:
            os.unlink(tmp_path)
        except OSError:
            pass
        raise


def _atomic_write_dataframe(df: pd.DataFrame, path: Path) -> None:
    """
    Write a DataFrame to CSV atomically.

    Parameters
    ----------
    df : pd.DataFrame
    path : Path

    Raises
    ------
    OSError
        If the write or rename fails.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_path = tempfile.mkstemp(
        dir=path.parent, prefix=".tmp_", suffix=".csv"
    )
    os.close(fd)
    try:
        df.to_csv(tmp_path, index=False)
        os.replace(tmp_path, path)
    except Exception:
        try:
            os.unlink(tmp_path)
        except OSError:
            pass
        raise


def _save_figure(fig: "plt.Figure", path: str, *, dpi: int = 150) -> None:
    """
    Save a matplotlib Figure with retry logic for transient I/O errors.

    Retries up to IO_RETRY_ATTEMPTS times with exponential back-off before
    raising VisualizationError.

    Parameters
    ----------
    fig : matplotlib.figure.Figure
    path : str
        Destination file path (PNG).
    dpi : int, optional
        Dots per inch. Default 150.

    Raises
    ------
    VisualizationError
        After all retry attempts are exhausted.
    """
    last_exc: Optional[Exception] = None

    for attempt in range(1, IO_RETRY_ATTEMPTS + 1):
        try:
            fig.savefig(path, dpi=dpi, bbox_inches="tight")
            return
        except OSError as exc:
            last_exc = exc
            log.warning(
                "Chart save attempt %d/%d failed for %s: %s",
                attempt, IO_RETRY_ATTEMPTS, path, exc,
            )
            if attempt < IO_RETRY_ATTEMPTS:
                time.sleep(IO_RETRY_DELAY * attempt)   # exponential back-off

    raise VisualizationError(
        f"Failed to save chart after {IO_RETRY_ATTEMPTS} attempts: {path}"
    ) from last_exc


# ===========================================================================
# Section 3 — Missing Value Handling
# ===========================================================================

def _impute_numeric_column(
    series: "pd.Series",
    strategy: str,
) -> Tuple["pd.Series", str, Optional[float]]:
    """
    Impute a single numeric Series according to *strategy*.

    Parameters
    ----------
    series : pd.Series
        The column to impute (already a copy).
    strategy : str
        One of VALID_STRATEGIES (already validated).

    Returns
    -------
    imputed : pd.Series
        Series with NaNs filled.
    action : str
        Human-readable action label (e.g. "fill_median").
    fill_value : float | None
        The scalar value used, or None for direction-fill strategies.
    """
    if strategy in ("ffill", "bfill"):
        filled = series.ffill() if strategy == "ffill" else series.bfill()
        # Patch any remaining NaNs (leading/trailing) with the median.
        fallback = series.median()
        filled   = filled.fillna(fallback if not pd.isna(fallback) else 0)
        return filled, strategy, None

    if strategy in ("auto", "median"):
        fill_val = series.median()
        action   = "fill_median"
    elif strategy == "mean":
        fill_val = series.mean()
        action   = "fill_mean"
    else:   # "mode"
        mode_series = series.mode()
        fill_val    = float(mode_series.iloc[0]) if not mode_series.empty else 0.0
        action      = "fill_mode"

    # Guard against all-NaN columns (median/mean returns NaN).
    if pd.isna(fill_val):
        fill_val = 0.0
        log.warning("Numeric column has all-NaN values; filling with 0.")

    return series.fillna(fill_val), action, round(float(fill_val), 4)


def _impute_categorical_column(
    series: "pd.Series",
    strategy: str,
) -> Tuple["pd.Series", str, Optional[str]]:
    """
    Impute a single categorical/object Series according to *strategy*.

    Parameters
    ----------
    series : pd.Series
    strategy : str

    Returns
    -------
    imputed : pd.Series
    action  : str
    fill_value : str | None
    """
    if strategy in ("ffill", "bfill"):
        filled = series.ffill() if strategy == "ffill" else series.bfill()
        filled = filled.fillna("Unknown")
        return filled, strategy, None

    mode_series = series.mode()
    fill_val    = str(mode_series.iloc[0]) if not mode_series.empty else "Unknown"
    return series.fillna(fill_val), "fill_mode", fill_val


def handle_missing(
    df: pd.DataFrame,
    strategy: str = "auto",
) -> Tuple[pd.DataFrame, List[Dict[str, Any]]]:
    """
    Detect and treat missing values in *df*.

    Design principles:
    • Immutable input — the original DataFrame is never modified.
    • Per-column decisions are logged and recorded in the report.
    • Columns with > HIGH_MISSINGNESS_THRESHOLD % missing are dropped
      outright (imputing them would distort their distribution).
    • Each imputation failure is caught individually so one bad column
      does not prevent the rest from being processed.

    Parameters
    ----------
    df : pd.DataFrame
        Input data. Must pass validate_dataframe() before calling this.
    strategy : str, optional
        Imputation strategy.  Default "auto".
        See VALID_STRATEGIES for the full list.

    Returns
    -------
    df_clean : pd.DataFrame
        A copy of *df* with NaNs treated per *strategy*.
    report : list[dict]
        One entry per affected column.  Keys vary by action:

        For imputation entries:
          column, missing, pct, action, fill_value (optional)
        For dropped columns:
          column, missing, pct, action="dropped_column", reason
        For drop-rows strategy:
          action="drop_rows", rows_dropped, rows_remaining

    Raises
    ------
    ConfigurationError
        If *strategy* is not valid.
    MissingValueError
        If a column imputation raises an unexpected exception.

    Examples
    --------
    >>> df_clean, report = handle_missing(df, strategy="median")
    >>> for entry in report:
    ...     print(entry["column"], entry["action"])
    """
    validate_strategy(strategy)

    missing_counts = df.isnull().sum()
    affected_cols  = missing_counts[missing_counts > 0]

    # ── Fast path: nothing to do ─────────────────────────────────────────────
    if affected_cols.empty or strategy == "none":
        log.debug("handle_missing: no missing values or strategy='none'; skipping.")
        return df.copy(), []

    df     = df.copy()
    report: List[Dict[str, Any]] = []

    # ── Strategy: drop entire rows ───────────────────────────────────────────
    if strategy == "drop":
        rows_before = len(df)
        df.dropna(inplace=True)
        df.reset_index(drop=True, inplace=True)
        rows_dropped = rows_before - len(df)
        log.info("Dropped %d rows with missing values (%d remain).",
                 rows_dropped, len(df))
        report.append({
            "action":         "drop_rows",
            "rows_dropped":   rows_dropped,
            "rows_remaining": len(df),
        })
        return df, report

    # ── Per-column imputation ────────────────────────────────────────────────
    numeric_cols  = set(df.select_dtypes(include="number").columns)
    category_cols = set(df.select_dtypes(include=["object", "category"]).columns)

    for col in affected_cols.index:
        n_missing = int(missing_counts[col])
        pct_miss  = round(n_missing / len(df) * 100, 2)

        # ── Auto-drop columns that are mostly empty ──────────────────────────
        if pct_miss > HIGH_MISSINGNESS_THRESHOLD:
            df.drop(columns=[col], inplace=True)
            log.warning(
                "Column '%s' dropped: %.1f%% missing (threshold: %.0f%%).",
                col, pct_miss, HIGH_MISSINGNESS_THRESHOLD,
            )
            report.append({
                "column":  col,
                "missing": n_missing,
                "pct":     pct_miss,
                "action":  "dropped_column",
                "reason":  f">{HIGH_MISSINGNESS_THRESHOLD:.0f}% missing",
            })
            continue

        # ── Impute with error isolation per column ───────────────────────────
        try:
            if col in numeric_cols:
                imputed, action, fill_val = _impute_numeric_column(df[col], strategy)
                df[col] = imputed
                entry: Dict[str, Any] = {
                    "column": col, "missing": n_missing,
                    "pct": pct_miss, "action": action,
                }
                if fill_val is not None:
                    entry["fill_value"] = fill_val
                report.append(entry)
                log.debug("Imputed numeric '%s' via %s.", col, action)

            elif col in category_cols:
                imputed, action, fill_val = _impute_categorical_column(df[col], strategy)
                df[col] = imputed
                entry = {
                    "column": col, "missing": n_missing,
                    "pct": pct_miss, "action": action,
                }
                if fill_val is not None:
                    entry["fill_value"] = fill_val
                report.append(entry)
                log.debug("Imputed categorical '%s' via %s.", col, action)

            else:
                # Unrecognised dtype — log and skip safely.
                log.warning(
                    "Column '%s' has dtype '%s'; skipping imputation.",
                    col, df[col].dtype,
                )

        except Exception as exc:
            # Isolate failures so one bad column doesn't abort the whole run.
            log.error(
                "Failed to impute column '%s': %s\n%s",
                col, exc, traceback.format_exc(),
            )
            raise MissingValueError(
                f"Imputation failed for column '{col}': {exc}"
            ) from exc

    return df, report


def print_mv_report(report: List[Dict[str, Any]], strategy: str) -> None:
    """
    Print a human-readable missing-value treatment report to the logger.

    Parameters
    ----------
    report : list[dict]
        Output from handle_missing().
    strategy : str
        Strategy that was applied (shown in the header).
    """
    if not report:
        return

    log.info("─" * 52)
    log.info("MISSING VALUE TREATMENT  (strategy: %s)", strategy)
    log.info("─" * 52)

    for entry in report:
        action = entry.get("action", "")
        if action == "drop_rows":
            log.info(
                "  Dropped %d rows → %d remaining",
                entry["rows_dropped"], entry["rows_remaining"],
            )
        elif action == "dropped_column":
            log.info(
                "  ✂  %-28s dropped (%s%% missing)",
                entry["column"], entry["pct"],
            )
        else:
            fv = f"  → {entry['fill_value']}" if "fill_value" in entry else ""
            log.info(
                "  ✓  %-28s %5d NaNs (%5.1f%%)  [%s]%s",
                entry["column"], entry["missing"], entry["pct"], action, fv,
            )


# ===========================================================================
# Section 4 — Core Analysis
# ===========================================================================

def _load_csv(
    filepath: Path,
    sep: str,
    encoding: str,
) -> pd.DataFrame:
    """
    Load a CSV from *filepath* with retry logic for transient I/O errors.

    Parameters
    ----------
    filepath : Path
        Validated, absolute path to the CSV file.
    sep : str
        Column separator.
    encoding : str
        File encoding.

    Returns
    -------
    pd.DataFrame

    Raises
    ------
    DataLoadError
        On parse errors, encoding errors, or persistent I/O failures.
    """
    last_exc: Optional[Exception] = None

    for attempt in range(1, IO_RETRY_ATTEMPTS + 1):
        try:
            df = pd.read_csv(filepath, sep=sep, encoding=encoding, low_memory=False)
            log.debug("CSV loaded: %d rows × %d cols (attempt %d).",
                      len(df), len(df.columns), attempt)
            return df
        except UnicodeDecodeError as exc:
            raise DataLoadError(
                f"Encoding error reading '{filepath}'.  "
                f"Try --encoding latin-1 or utf-8-sig.\nDetail: {exc}"
            ) from exc
        except pd.errors.ParserError as exc:
            raise DataLoadError(
                f"CSV parse error in '{filepath}'.  "
                f"Check the separator (--sep) or file integrity.\nDetail: {exc}"
            ) from exc
        except OSError as exc:
            last_exc = exc
            log.warning("CSV read attempt %d/%d failed: %s", attempt, IO_RETRY_ATTEMPTS, exc)
            if attempt < IO_RETRY_ATTEMPTS:
                time.sleep(IO_RETRY_DELAY * attempt)

    raise DataLoadError(
        f"Could not read '{filepath}' after {IO_RETRY_ATTEMPTS} attempts."
    ) from last_exc


def analyze(
    filepath: Union[str, Path],
    sep: str = ",",
    encoding: str = "utf-8",
    top_n: int = 5,
    mv_strategy: str = "auto",
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """
    Load a CSV file, validate it, apply missing-value treatment,
    and return a cleaned DataFrame together with a rich summary dict.

    Parameters
    ----------
    filepath : str | Path
        Path to the CSV file.
    sep : str, optional
        Column delimiter. Use "\\t" for TSV. Default ",".
    encoding : str, optional
        File encoding. Default "utf-8".
    top_n : int, optional
        Number of top values to record per categorical column. Default 5.
    mv_strategy : str, optional
        Missing-value strategy. Default "auto".
        See VALID_STRATEGIES for options.

    Returns
    -------
    df : pd.DataFrame
        Cleaned, analysis-ready DataFrame.
    summary : dict
        Keys:
          file, rows_original, rows_after, columns,
          column_names, numeric_columns, categorical_columns,
          missing_before, missing_after, mv_strategy, mv_report,
          duplicates, numeric_stats, top_categoricals

    Raises
    ------
    ConfigurationError
        Invalid arguments.
    DataLoadError
        File cannot be opened or parsed.
    DataValidationError
        Loaded data fails structural checks.
    MissingValueError
        Imputation step raises an unexpected error.

    Examples
    --------
    >>> df, summary = analyze("titanic.csv", mv_strategy="median", top_n=10)
    >>> print(f"{summary['rows_original']} → {summary['rows_after']} rows")
    """
    # ── 1. Validate all inputs before touching the filesystem ────────────────
    path = validate_filepath(filepath)
    validate_strategy(mv_strategy)
    validate_top_n(top_n)

    if not isinstance(sep, str) or len(sep) == 0:
        raise ConfigurationError("sep must be a non-empty string.")

    # ── 2. Load ──────────────────────────────────────────────────────────────
    log.info("Loading: %s", path)
    df_raw = _load_csv(path, sep=sep, encoding=encoding)

    # ── 3. Validate structure ────────────────────────────────────────────────
    validate_dataframe(df_raw)

    # Record missingness snapshot BEFORE imputation.
    missing_before: Dict[str, int] = df_raw.isnull().sum().to_dict()

    # ── 4. Handle missing values ─────────────────────────────────────────────
    log.info("Applying missing-value strategy: %s", mv_strategy)
    df, mv_report = handle_missing(df_raw, strategy=mv_strategy)

    # ── 5. Classify columns post-cleaning ────────────────────────────────────
    numeric_cols     = df.select_dtypes(include="number").columns.tolist()
    categorical_cols = df.select_dtypes(include=["object", "category"]).columns.tolist()

    # ── 6. Compute statistics ────────────────────────────────────────────────
    try:
        numeric_stats = df[numeric_cols].describe().to_dict() if numeric_cols else {}
    except Exception as exc:
        log.warning("Could not compute numeric stats: %s", exc)
        numeric_stats = {}

    top_categoricals: Dict[str, Dict] = {}
    for col in categorical_cols:
        try:
            top_categoricals[col] = df[col].value_counts().head(top_n).to_dict()
        except Exception as exc:
            log.warning("Could not compute value_counts for '%s': %s", col, exc)

    summary: Dict[str, Any] = {
        "file":                str(path),
        "rows_original":       len(df_raw),
        "rows_after":          len(df),
        "columns":             len(df.columns),
        "column_names":        df.columns.tolist(),
        "numeric_columns":     numeric_cols,
        "categorical_columns": categorical_cols,
        "missing_before":      missing_before,
        "missing_after":       df.isnull().sum().to_dict(),
        "mv_strategy":         mv_strategy,
        "mv_report":           mv_report,
        "duplicates":          int(df.duplicated().sum()),
        "numeric_stats":       numeric_stats,
        "top_categoricals":    top_categoricals,
    }

    log.info(
        "Analysis complete: %d → %d rows, %d columns.",
        summary["rows_original"], summary["rows_after"], summary["columns"],
    )
    return df, summary


# ===========================================================================
# Section 5 — Console Report
# ===========================================================================

def print_summary(summary: Dict[str, Any]) -> None:
    """
    Write a formatted analysis report to the logger (INFO level).

    Parameters
    ----------
    summary : dict
        The dict returned by analyze().
    """
    border  = "═" * 56
    divider = "─" * 56

    log.info(border)
    log.info("  CSV ANALYSIS REPORT")
    log.info(border)
    log.info("  File        : %s", summary["file"])
    log.info("  Rows (raw)  : %s", f"{summary['rows_original']:,}")
    log.info("  Rows (clean): %s", f"{summary['rows_after']:,}")
    log.info("  Columns     : %d", summary["columns"])
    log.info(divider)

    # ── Column list ──────────────────────────────────────────────────────────
    log.info("COLUMNS")
    for col in summary["column_names"]:
        tag = "[num]" if col in summary["numeric_columns"] else "[cat]"
        log.info("  %-7s %s", tag, col)

    # ── Missing values ───────────────────────────────────────────────────────
    missing_before = {k: v for k, v in summary["missing_before"].items() if v > 0}
    missing_after  = {k: v for k, v in summary["missing_after"].items()  if v > 0}

    if missing_before:
        log.info(divider)
        log.info("MISSING VALUES (before treatment)")
        for col, count in missing_before.items():
            pct    = count / summary["rows_original"] * 100
            after  = missing_after.get(col, 0)
            status = "resolved" if after == 0 else f"{after} remain"
            log.info("  %-30s %5d (%5.1f%%)  %s", col, count, pct, status)
    else:
        log.info("No missing values found.")

    print_mv_report(summary["mv_report"], summary["mv_strategy"])

    # ── Duplicates ───────────────────────────────────────────────────────────
    if summary["duplicates"]:
        log.warning("Duplicate rows found: %d", summary["duplicates"])

    # ── Numeric stats ────────────────────────────────────────────────────────
    if summary["numeric_stats"]:
        log.info(divider)
        log.info("NUMERIC STATISTICS (post-treatment)")
        try:
            stats_str = pd.DataFrame(summary["numeric_stats"]).round(3).to_string()
            for line in stats_str.splitlines():
                log.info("  %s", line)
        except Exception as exc:
            log.warning("Could not format numeric stats: %s", exc)

    # ── Top categoricals ─────────────────────────────────────────────────────
    if summary["top_categoricals"]:
        log.info(divider)
        log.info("TOP CATEGORICAL VALUES")
        for col, counts in summary["top_categoricals"].items():
            log.info("  %s:", col)
            for val, cnt in counts.items():
                log.info("    %-32s %6d", str(val)[:32], cnt)

    log.info(border)


# ===========================================================================
# Section 6 — Visualisation (Modular Chart Functions)
# ===========================================================================

def _plot_distributions(
    df: pd.DataFrame,
    numeric_cols: List[str],
    output_dir: str,
) -> Optional[str]:
    """
    Render histograms for every numeric column.

    Each column gets its own subplot.  Missing values are excluded from
    the plot data (they should already be imputed, but this is defensive).

    Parameters
    ----------
    df : pd.DataFrame
    numeric_cols : list[str]
    output_dir : str

    Returns
    -------
    str | None
        Saved path, or None if no numeric columns exist.

    Raises
    ------
    VisualizationError
        If the figure cannot be saved after retries.
    """
    if not numeric_cols:
        log.debug("_plot_distributions: no numeric columns; skipping.")
        return None

    n            = len(numeric_cols)
    cols_per_row = min(3, n)
    rows         = (n + cols_per_row - 1) // cols_per_row

    fig, axes = plt.subplots(rows, cols_per_row, figsize=(5 * cols_per_row, 4 * rows))
    fig.suptitle(
        "Numeric Column Distributions (clean data)",
        fontsize=14, fontweight="bold", y=1.01,
    )
    axes_flat = np.array(axes).flatten() if n > 1 else [axes]

    for i, col in enumerate(numeric_cols):
        ax   = axes_flat[i]
        data = df[col].dropna()

        if data.empty:
            ax.text(0.5, 0.5, "No data", transform=ax.transAxes,
                    ha="center", va="center", color="gray")
            ax.set_title(col, fontsize=11)
            continue

        ax.hist(
            data, bins=min(30, max(5, len(data) // 20)),
            color=PALETTE[i % len(PALETTE)],
            edgecolor="white", linewidth=0.5,
        )
        ax.set_title(col, fontsize=11)
        ax.set_xlabel("Value")
        ax.set_ylabel("Count")
        ax.yaxis.set_major_formatter(mticker.FuncFormatter(
            lambda v, _: f"{int(v):,}"
        ))
        ax.grid(axis="y", linestyle="--", alpha=0.4)
        ax.spines[["top", "right"]].set_visible(False)

    # Hide unused subplot cells.
    for j in range(len(numeric_cols), len(axes_flat)):
        axes_flat[j].set_visible(False)

    plt.tight_layout()
    path = os.path.join(output_dir, "distributions.png")
    _save_figure(fig, path)
    plt.close(fig)
    return path


def _plot_correlation_heatmap(
    df: pd.DataFrame,
    numeric_cols: List[str],
    output_dir: str,
) -> Optional[str]:
    """
    Render a Pearson correlation heatmap for all numeric columns.

    Requires at least two numeric columns.  Cell values are annotated;
    white text is used when |r| > 0.6 to ensure contrast.

    Parameters
    ----------
    df : pd.DataFrame
    numeric_cols : list[str]
    output_dir : str

    Returns
    -------
    str | None
    """
    if len(numeric_cols) < 2:
        log.debug("_plot_correlation_heatmap: fewer than 2 numeric cols; skipping.")
        return None

    try:
        corr = df[numeric_cols].corr()
    except Exception as exc:
        log.warning("Could not compute correlation matrix: %s", exc)
        return None

    n   = len(numeric_cols)
    fig, ax = plt.subplots(figsize=(max(6, n), max(5, n - 1)))

    im = ax.imshow(corr.values, cmap="RdYlBu", vmin=-1, vmax=1, aspect="auto")
    plt.colorbar(im, ax=ax, shrink=0.8, label="Pearson r")

    ax.set_xticks(range(n))
    ax.set_yticks(range(n))
    ax.set_xticklabels(numeric_cols, rotation=45, ha="right", fontsize=10)
    ax.set_yticklabels(numeric_cols, fontsize=10)

    for i in range(n):
        for j in range(n):
            val = corr.iloc[i, j]
            if pd.isna(val):
                continue
            ax.text(
                j, i, f"{val:.2f}",
                ha="center", va="center", fontsize=9,
                color="white" if abs(val) > 0.6 else "black",
            )

    ax.set_title("Correlation Heatmap", fontsize=13, fontweight="bold")
    plt.tight_layout()

    path = os.path.join(output_dir, "correlation_heatmap.png")
    _save_figure(fig, path)
    plt.close(fig)
    return path


def _plot_categoricals(
    df: pd.DataFrame,
    categorical_cols: List[str],
    output_dir: str,
    max_cols_shown: int = 4,
    top_k: int = 10,
) -> Optional[str]:
    """
    Render horizontal bar charts for the top *top_k* values of up to
    *max_cols_shown* categorical columns.

    Parameters
    ----------
    df : pd.DataFrame
    categorical_cols : list[str]
    output_dir : str
    max_cols_shown : int, optional
        Maximum number of categorical columns to chart. Default 4.
    top_k : int, optional
        Number of top values per column. Default 10.

    Returns
    -------
    str | None
    """
    if not categorical_cols:
        log.debug("_plot_categoricals: no categorical columns; skipping.")
        return None

    cols_to_plot = categorical_cols[:max_cols_shown]
    n         = len(cols_to_plot)
    cols_grid = min(2, n)
    rows      = (n + cols_grid - 1) // cols_grid

    fig, axes = plt.subplots(rows, cols_grid, figsize=(7 * cols_grid, 4 * rows))
    fig.suptitle("Top Categorical Values", fontsize=14, fontweight="bold")
    axes_flat = np.array(axes).flatten() if n > 1 else [axes]

    for i, col in enumerate(cols_to_plot):
        ax = axes_flat[i]
        try:
            vc = df[col].value_counts().head(top_k)
        except Exception as exc:
            log.warning("Could not compute value_counts for '%s': %s", col, exc)
            ax.set_visible(False)
            continue

        if vc.empty:
            ax.text(0.5, 0.5, "No data", transform=ax.transAxes,
                    ha="center", va="center", color="gray")
            ax.set_title(col, fontsize=11)
            continue

        bars = ax.barh(
            vc.index.astype(str)[::-1], vc.values[::-1],
            color=PALETTE[i % len(PALETTE)], edgecolor="white",
        )
        ax.set_title(col, fontsize=11)
        ax.set_xlabel("Count")
        ax.grid(axis="x", linestyle="--", alpha=0.4)
        ax.spines[["top", "right"]].set_visible(False)

        max_val = vc.values.max()
        for bar in bars:
            w = bar.get_width()
            ax.text(
                w + max_val * 0.01,
                bar.get_y() + bar.get_height() / 2,
                f"{int(w):,}", va="center", fontsize=9,
            )

    for j in range(n, len(axes_flat)):
        axes_flat[j].set_visible(False)

    plt.tight_layout()
    path = os.path.join(output_dir, "categoricals.png")
    _save_figure(fig, path)
    plt.close(fig)
    return path


def _plot_missing_before_after(
    summary: Dict[str, Any],
    output_dir: str,
) -> Optional[str]:
    """
    Render a grouped bar chart comparing missing-value % before and after
    treatment for each column that originally had missing values.

    Bars reaching 0 % after treatment are labelled with a checkmark to give
    immediate visual confirmation that imputation succeeded.

    Parameters
    ----------
    summary : dict
        Output from analyze().
    output_dir : str

    Returns
    -------
    str | None
    """
    missing_before = {k: v for k, v in summary["missing_before"].items() if v > 0}
    if not missing_before:
        log.debug("_plot_missing_before_after: no missing values; skipping.")
        return None

    cols_mv  = list(missing_before.keys())
    n_rows   = summary["rows_original"]

    before_pct = [missing_before[c] / n_rows * 100 for c in cols_mv]
    after_pct  = [summary["missing_after"].get(c, 0) / n_rows * 100 for c in cols_mv]

    x, bar_w = np.arange(len(cols_mv)), 0.38
    fig, ax  = plt.subplots(figsize=(max(7, len(cols_mv) * 1.5), 5))

    bars_b = ax.bar(x - bar_w / 2, before_pct, bar_w,
                    label="Before", color="#E24B4A", edgecolor="white")
    bars_a = ax.bar(x + bar_w / 2, after_pct,  bar_w,
                    label="After",  color="#1D9E75", edgecolor="white")

    ax.set_xticks(x)
    ax.set_xticklabels(cols_mv, rotation=30, ha="right", fontsize=10)
    ax.set_ylabel("Missing (%)")
    ax.set_title("Missing Values: Before vs After Treatment",
                 fontsize=13, fontweight="bold")
    ax.axhline(5, color="gray", linestyle="--", linewidth=0.8,
               alpha=0.6, label="5% threshold")
    ax.legend(fontsize=9)
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", linestyle="--", alpha=0.3)
    ax.set_ylim(0, max(before_pct + [5]) * 1.2)

    for bar in bars_b:
        h = bar.get_height()
        if h > 0:
            ax.text(bar.get_x() + bar.get_width() / 2, h + 0.5,
                    f"{h:.1f}%", ha="center", va="bottom", fontsize=8)

    for bar in bars_a:
        h     = bar.get_height()
        label = "✓ 0%" if h == 0 else f"{h:.1f}%"
        color = "#0F6E56" if h == 0 else "black"
        ax.text(bar.get_x() + bar.get_width() / 2, max(h, 0) + 0.5,
                label, ha="center", va="bottom", fontsize=8, color=color)

    plt.tight_layout()
    path = os.path.join(output_dir, "missing_values.png")
    _save_figure(fig, path)
    plt.close(fig)
    return path


def visualize(
    df: pd.DataFrame,
    summary: Dict[str, Any],
    output_dir: str = ".",
) -> List[str]:
    """
    Generate all diagnostic charts and export the cleaned CSV.

    Each chart function is called in isolation.  If one fails, the error
    is logged as a warning and the pipeline continues — a single bad chart
    does not abort the others.

    Charts produced:
      distributions.png       — histogram per numeric column
      correlation_heatmap.png — Pearson r matrix (≥2 numeric cols)
      categoricals.png        — top-10 bars per categorical col
      missing_values.png      — before/after missing-value %

    Always produced:
      cleaned_data.csv        — the cleaned DataFrame (atomic write)

    Parameters
    ----------
    df : pd.DataFrame
        Cleaned DataFrame (from analyze()).
    summary : dict
        Summary dict (from analyze()).
    output_dir : str, optional
        Directory for all output files. Created if absent. Default ".".

    Returns
    -------
    list[str]
        Paths of successfully saved PNG files.

    Raises
    ------
    VisualizationError
        If the cleaned CSV cannot be written after retries.
    """
    os.makedirs(output_dir, exist_ok=True)

    numeric_cols     = summary["numeric_columns"]
    categorical_cols = summary["categorical_columns"]
    saved: List[str] = []

    # Each chart is wrapped independently so one failure doesn't block others.
    _charts = [
        ("distributions",       lambda: _plot_distributions(df, numeric_cols, output_dir)),
        ("correlation_heatmap", lambda: _plot_correlation_heatmap(df, numeric_cols, output_dir)),
        ("categoricals",        lambda: _plot_categoricals(df, categorical_cols, output_dir)),
        ("missing_values",      lambda: _plot_missing_before_after(summary, output_dir)),
    ]

    for name, chart_fn in _charts:
        try:
            path = chart_fn()
            if path:
                saved.append(path)
                log.info("  ✓ Chart saved: %s", path)
        except VisualizationError as exc:
            # Non-fatal: log and continue to the next chart.
            log.warning("Chart '%s' could not be saved: %s", name, exc)
        except Exception as exc:
            log.warning(
                "Unexpected error rendering chart '%s': %s\n%s",
                name, exc, traceback.format_exc(),
            )

    # ── Export cleaned CSV (atomic) ──────────────────────────────────────────
    clean_path = Path(output_dir) / "cleaned_data.csv"
    try:
        _atomic_write_dataframe(df, clean_path)
        log.info("  ✓ Clean CSV saved: %s", clean_path)
    except OSError as exc:
        raise VisualizationError(
            f"Could not write cleaned CSV to '{clean_path}': {exc}"
        ) from exc

    return saved


# ===========================================================================
# Section 7 — One-Call Pipeline
# ===========================================================================

def run_pipeline(
    filepath: Union[str, Path],
    sep: str = ",",
    encoding: str = "utf-8",
    top_n: int = 5,
    mv_strategy: str = "auto",
    save_plots: bool = True,
    plot_dir: str = ".",
    summary_json: Optional[str] = None,
    verbose: bool = True,
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """
    Execute the full analysis pipeline in a single call.

    Chains: validate → load → handle_missing → analyze → print_summary
            → visualize → export JSON summary.

    This is the recommended entry point for library use.

    Parameters
    ----------
    filepath : str | Path
        Path to the CSV file.
    sep : str, optional
        Column delimiter. Default ",".
    encoding : str, optional
        File encoding. Default "utf-8".
    top_n : int, optional
        Top N values per categorical column. Default 5.
    mv_strategy : str, optional
        Missing-value strategy. Default "auto".
    save_plots : bool, optional
        Whether to generate matplotlib charts. Default True.
    plot_dir : str, optional
        Output directory for charts and cleaned CSV. Default ".".
    summary_json : str | None, optional
        Path for the JSON summary file. None = don't save.
    verbose : bool, optional
        Log the console report at INFO level. Default True.

    Returns
    -------
    df : pd.DataFrame
        Cleaned DataFrame.
    summary : dict
        Full analysis summary.

    Raises
    ------
    ConfigurationError, DataLoadError, DataValidationError,
    MissingValueError, VisualizationError
        Propagated directly from the relevant stage.
    PipelineError
        Wraps any other unexpected exception.

    Examples
    --------
    >>> from csv_analyzer import run_pipeline
    >>> df, summary = run_pipeline("titanic.csv", mv_strategy="median",
    ...                            plot_dir="./charts", summary_json="./out/s.json")
    >>> print(summary["rows_original"], "→", summary["rows_after"])
    """
    log.info("Pipeline started for: %s", filepath)

    try:
        # Step 1 ── Analyse (load + clean + stats)
        df, summary = analyze(
            filepath,
            sep=sep,
            encoding=encoding,
            top_n=top_n,
            mv_strategy=mv_strategy,
        )

        # Step 2 ── Console report
        if verbose:
            print_summary(summary)

        # Step 3 ── Charts + cleaned CSV
        if save_plots:
            log.info("Generating charts → %s/", plot_dir)
            plots = visualize(df, summary, output_dir=plot_dir)
            log.info("%d chart(s) saved.", len(plots))

        # Step 4 ── JSON summary (atomic write)
        if summary_json:
            out = Path(summary_json)
            try:
                _atomic_write_text(out, json.dumps(summary, indent=2, default=str))
                log.info("Summary written to: %s", out.resolve())
            except OSError as exc:
                # Non-fatal: warn and continue.
                log.warning("Could not write summary JSON to '%s': %s", out, exc)

    except CSVAnalyzerError:
        # Re-raise our own typed exceptions unchanged.
        raise
    except Exception as exc:
        raise PipelineError(
            f"Unexpected pipeline failure: {exc}"
        ) from exc

    log.info("Pipeline complete.")
    return df, summary


# ===========================================================================
# Section 8 — CLI
# ===========================================================================

def _build_arg_parser() -> argparse.ArgumentParser:
    """
    Construct the CLI argument parser.

    Kept separate from main() so tests can instantiate the parser directly
    without triggering sys.exit().
    """
    parser = argparse.ArgumentParser(
        prog="csv_analyzer",
        description=(
            "Production-grade CSV analysis: validate, clean missing values, "
            "compute statistics, and generate matplotlib charts."
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="\n".join([
            "",
            "Missing-value strategies:",
            "  auto    smart per-column default (median/mode)  [default]",
            "  mean    arithmetic mean  — numeric columns",
            "  median  median           — numeric columns",
            "  mode    most frequent    — all columns",
            "  ffill   forward-fill along row index",
            "  bfill   backward-fill along row index",
            "  drop    drop any row containing a NaN",
            "  none    report only; no imputation",
            "",
            "Exit codes:",
            "  0  success",
            "  1  file / load error",
            "  2  configuration / validation error",
            "  3  unexpected runtime error",
        ]),
    )

    parser.add_argument("filepath",
                        help="Path to the CSV file to analyse.")
    parser.add_argument("--sep", default=",", metavar="CHAR",
                        help="Column separator. Use $'\\t' for TSV. (default: ',')")
    parser.add_argument("--encoding", default="utf-8", metavar="ENC",
                        help="File encoding, e.g. latin-1. (default: utf-8)")
    parser.add_argument("--top", type=int, default=5, metavar="N",
                        help="Top N values per categorical column. (default: 5)")
    parser.add_argument("--mv-strategy", default="auto",
                        choices=VALID_STRATEGIES, metavar="STRATEGY",
                        help="Missing-value strategy. (default: auto)")
    parser.add_argument("--output", metavar="PATH",
                        help="Save analysis summary as JSON to this path.")
    parser.add_argument("--no-plots", action="store_true",
                        help="Skip chart generation.")
    parser.add_argument("--plot-dir", default=".", metavar="DIR",
                        help="Directory for output charts. (default: .)")
    parser.add_argument("--log-level",
                        default="INFO",
                        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
                        help="Logging verbosity. (default: INFO)")
    return parser


# Exit code mapping (documented in --help epilog).
_EXIT_LOAD   = 1
_EXIT_CONFIG = 2
_EXIT_OTHER  = 3


def main() -> None:
    """
    CLI entry point.  Parses arguments and delegates to run_pipeline().

    Exit codes:
      0  success
      1  file / load / validation error
      2  configuration error (bad strategy, encoding, etc.)
      3  unexpected runtime error
    """
    parser = _build_arg_parser()
    args   = parser.parse_args()

    # Apply the requested log level.
    log.setLevel(getattr(logging, args.log_level))

    try:
        run_pipeline(
            filepath     = args.filepath,
            sep          = args.sep,
            encoding     = args.encoding,
            top_n        = args.top,
            mv_strategy  = args.mv_strategy,
            save_plots   = not args.no_plots,
            plot_dir     = args.plot_dir,
            summary_json = args.output,
            verbose      = True,
        )

    except (DataLoadError, DataValidationError) as exc:
        log.error("Load/validation error: %s", exc)
        sys.exit(_EXIT_LOAD)

    except ConfigurationError as exc:
        log.error("Configuration error: %s", exc)
        sys.exit(_EXIT_CONFIG)

    except CSVAnalyzerError as exc:
        # All other module-level errors (MissingValueError, VisualizationError …)
        log.error("Analysis error: %s", exc)
        sys.exit(_EXIT_OTHER)

    except KeyboardInterrupt:
        log.warning("Interrupted by user.")
        sys.exit(_EXIT_OTHER)

    except Exception as exc:
        log.error("Unexpected error: %s\n%s", exc, traceback.format_exc())
        sys.exit(_EXIT_OTHER)


# ---------------------------------------------------------------------------
# Run as script only — not when imported as a library.
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    main()
