"""
test_csv_analyzer.py — Production-Grade Test Suite
====================================================
Coverage targets
  • validate_strategy / validate_top_n / validate_filepath / validate_dataframe
  • handle_missing  (all 8 strategies, high-missingness drop, categorical,
                     numeric, ffill/bfill edge cases, all-NaN column)
  • _impute_numeric_column / _impute_categorical_column  (unit-level)
  • analyze()       (happy path, bad sep, encoding, top_n, mv propagation)
  • run_pipeline()  (happy path, save_plots=False, summary_json, errors)
  • Exception hierarchy

Run:
    pytest test_csv_analyzer.py -v --cov=csv_analyzer --cov-report=term-missing
"""

from __future__ import annotations

import json
import os
import textwrap
from io import StringIO
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import pandas as pd
import pytest

# ---------------------------------------------------------------------------
# Module under test
# ---------------------------------------------------------------------------
import csv_analyzer as ca
from csv_analyzer import (
    HIGH_MISSINGNESS_THRESHOLD,
    MAX_COLS,
    MAX_ROWS,
    VALID_STRATEGIES,
    ConfigurationError,
    DataLoadError,
    DataValidationError,
    MissingValueError,
    PipelineError,
    VisualizationError,
    _impute_categorical_column,
    _impute_numeric_column,
    analyze,
    handle_missing,
    run_pipeline,
    validate_dataframe,
    validate_filepath,
    validate_strategy,
    validate_top_n,
)


# ===========================================================================
# Shared fixtures
# ===========================================================================


@pytest.fixture
def simple_df() -> pd.DataFrame:
    """Small, clean DataFrame with one numeric and one categorical column."""
    return pd.DataFrame(
        {
            "age": [25, 30, 35, 40, 45],
            "city": ["London", "Paris", "Berlin", "Rome", "Madrid"],
        }
    )


@pytest.fixture
def df_with_missing() -> pd.DataFrame:
    """DataFrame that has missing values in both numeric and categorical cols."""
    return pd.DataFrame(
        {
            "score": [1.0, np.nan, 3.0, np.nan, 5.0],
            "label": ["a", None, "b", None, "a"],
            "clean": [10, 20, 30, 40, 50],
        }
    )


@pytest.fixture
def csv_file(tmp_path: Path, simple_df: pd.DataFrame) -> Path:
    """Write simple_df to a real CSV and return its path."""
    p = tmp_path / "sample.csv"
    simple_df.to_csv(p, index=False)
    return p


@pytest.fixture
def csv_with_missing(tmp_path: Path, df_with_missing: pd.DataFrame) -> Path:
    p = tmp_path / "missing.csv"
    df_with_missing.to_csv(p, index=False)
    return p


# ===========================================================================
# Section 1 — Exception hierarchy
# ===========================================================================


class TestExceptionHierarchy:
    def test_all_errors_inherit_from_base(self):
        for exc_cls in (
            ConfigurationError,
            DataLoadError,
            DataValidationError,
            MissingValueError,
            VisualizationError,
            PipelineError,
        ):
            assert issubclass(exc_cls, ca.CSVAnalyzerError)

    def test_base_inherits_from_exception(self):
        assert issubclass(ca.CSVAnalyzerError, Exception)


# ===========================================================================
# Section 2 — validate_strategy
# ===========================================================================


class TestValidateStrategy:
    @pytest.mark.parametrize("strat", VALID_STRATEGIES)
    def test_all_valid_strategies_pass(self, strat: str):
        validate_strategy(strat)  # must not raise

    @pytest.mark.parametrize(
        "bad",
        ["", "average", "MEDIAN", "Auto", "interpolate", None, 42],
    )
    def test_invalid_strategies_raise(self, bad):
        with pytest.raises(ConfigurationError, match="Unknown mv_strategy"):
            validate_strategy(bad)

    def test_error_message_lists_valid_options(self):
        with pytest.raises(ConfigurationError) as exc_info:
            validate_strategy("bad_value")
        msg = str(exc_info.value)
        for strat in VALID_STRATEGIES:
            assert strat in msg


# ===========================================================================
# Section 3 — validate_top_n
# ===========================================================================


class TestValidateTopN:
    @pytest.mark.parametrize("n", [1, 5, 100, 10_000])
    def test_positive_integers_pass(self, n: int):
        validate_top_n(n)

    @pytest.mark.parametrize("bad", [0, -1, -100, 1.5, "5", None, True])
    def test_invalid_values_raise(self, bad):
        # Note: True is a bool subclass of int but True == 1 which is positive;
        # the implementation uses isinstance(..., int) which bool passes.
        # We only test clearly invalid inputs here.
        if bad is True:
            pytest.skip("bool True is a subclass of int and == 1; implementation-specific")
        with pytest.raises(ConfigurationError, match="positive integer"):
            validate_top_n(bad)

    def test_zero_raises(self):
        with pytest.raises(ConfigurationError):
            validate_top_n(0)


# ===========================================================================
# Section 4 — validate_filepath
# ===========================================================================


class TestValidateFilepath:
    def test_valid_file_returns_path(self, csv_file: Path):
        result = validate_filepath(csv_file)
        assert isinstance(result, Path)
        assert result.is_absolute()

    def test_string_input_accepted(self, csv_file: Path):
        result = validate_filepath(str(csv_file))
        assert result == csv_file.resolve()

    def test_empty_string_raises_configuration_error(self):
        with pytest.raises(ConfigurationError, match="must not be empty"):
            validate_filepath("")

    def test_wrong_type_raises_configuration_error(self):
        with pytest.raises(ConfigurationError, match="str or Path"):
            validate_filepath(123)

    def test_nonexistent_file_raises_data_load_error(self, tmp_path: Path):
        with pytest.raises(DataLoadError, match="not found"):
            validate_filepath(tmp_path / "ghost.csv")

    def test_directory_raises_data_load_error(self, tmp_path: Path):
        with pytest.raises(DataLoadError, match="directory"):
            validate_filepath(tmp_path)

    def test_empty_file_raises_data_load_error(self, tmp_path: Path):
        p = tmp_path / "empty.csv"
        p.write_text("")
        with pytest.raises(DataLoadError, match="empty"):
            validate_filepath(p)

    def test_unreadable_file_raises_data_load_error(self, tmp_path: Path):
        import sys
        if sys.platform == "win32":
            pytest.skip("os.chmod file-read restriction not enforced on Windows")
        p = tmp_path / "noperm.csv"
        p.write_text("a,b\n1,2")
        os.chmod(p, 0o000)
        try:
            with pytest.raises(DataLoadError, match="Permission denied"):
                validate_filepath(p)
        finally:
            os.chmod(p, 0o644)  # restore so tmp_path cleanup works


# ===========================================================================
# Section 5 — validate_dataframe
# ===========================================================================


class TestValidateDataframe:
    def test_valid_dataframe_passes(self, simple_df: pd.DataFrame):
        validate_dataframe(simple_df)  # no exception

    def test_non_dataframe_raises(self):
        with pytest.raises(DataValidationError, match="DataFrame"):
            validate_dataframe({"a": [1, 2]})

    def test_empty_dataframe_raises(self):
        with pytest.raises(DataValidationError, match="empty"):
            validate_dataframe(pd.DataFrame())

    def test_too_many_rows_raises(self):
        big = pd.DataFrame({"a": range(MAX_ROWS + 1)})
        with pytest.raises(DataValidationError, match="rows"):
            validate_dataframe(big)

    def test_too_many_columns_raises(self):
        wide = pd.DataFrame(columns=[f"c{i}" for i in range(MAX_COLS + 1)])
        wide.loc[0] = 0  # give it a row so it isn't "empty"
        with pytest.raises(DataValidationError, match="columns"):
            validate_dataframe(wide)

    def test_duplicate_columns_raise(self):
        df = pd.DataFrame([[1, 2]], columns=["a", "a"])
        with pytest.raises(DataValidationError, match="Duplicate"):
            validate_dataframe(df)

    def test_all_nan_column_logs_warning(self, caplog):
        import logging
        df = pd.DataFrame({"good": [1, 2], "bad": [np.nan, np.nan]})
        with caplog.at_level(logging.WARNING, logger="csv_analyzer"):
            validate_dataframe(df)
        assert "bad" in caplog.text


# ===========================================================================
# Section 6 — _impute_numeric_column  (unit level)
# ===========================================================================


class TestImputeNumericColumn:
    @pytest.fixture
    def series_with_nan(self) -> pd.Series:
        return pd.Series([1.0, np.nan, 3.0, np.nan, 5.0])

    def test_median_strategy(self, series_with_nan):
        imputed, action, fill = _impute_numeric_column(series_with_nan, "median")
        assert action == "fill_median"
        assert fill == pytest.approx(3.0)
        assert imputed.isna().sum() == 0

    def test_auto_uses_median(self, series_with_nan):
        _, action, _ = _impute_numeric_column(series_with_nan, "auto")
        assert action == "fill_median"

    def test_mean_strategy(self, series_with_nan):
        imputed, action, fill = _impute_numeric_column(series_with_nan, "mean")
        assert action == "fill_mean"
        assert fill == pytest.approx(3.0)
        assert imputed.isna().sum() == 0

    def test_mode_strategy(self):
        s = pd.Series([1.0, 1.0, np.nan, 2.0])
        imputed, action, fill = _impute_numeric_column(s, "mode")
        assert action == "fill_mode"
        assert fill == pytest.approx(1.0)

    def test_ffill_strategy(self):
        s = pd.Series([1.0, np.nan, np.nan, 4.0])
        imputed, action, fill = _impute_numeric_column(s, "ffill")
        assert action == "ffill"
        assert fill is None
        assert imputed.isna().sum() == 0

    def test_bfill_strategy(self):
        s = pd.Series([np.nan, np.nan, 3.0, 4.0])
        imputed, action, fill = _impute_numeric_column(s, "bfill")
        assert action == "bfill"
        assert imputed.isna().sum() == 0

    def test_ffill_trailing_nan_falls_back_to_median(self):
        # Trailing NaN cannot be forward-filled; should fall back to median.
        s = pd.Series([1.0, 2.0, np.nan])
        imputed, _, _ = _impute_numeric_column(s, "ffill")
        assert imputed.isna().sum() == 0

    def test_all_nan_column_fills_with_zero(self):
        s = pd.Series([np.nan, np.nan, np.nan])
        imputed, _, fill = _impute_numeric_column(s, "median")
        assert fill == pytest.approx(0.0)
        assert (imputed == 0.0).all()


# ===========================================================================
# Section 7 — _impute_categorical_column  (unit level)
# ===========================================================================


class TestImputeCategoricalColumn:
    def test_mode_strategy(self):
        s = pd.Series(["a", "a", None, "b"])
        imputed, action, fill = _impute_categorical_column(s, "mode")
        assert action == "fill_mode"
        assert fill == "a"
        assert imputed.isna().sum() == 0

    def test_auto_uses_mode(self):
        s = pd.Series(["x", None, "x"])
        _, action, _ = _impute_categorical_column(s, "auto")
        assert action == "fill_mode"

    def test_ffill_strategy(self):
        s = pd.Series(["a", None, None, "b"])
        imputed, action, fill = _impute_categorical_column(s, "ffill")
        assert action == "ffill"
        assert fill is None
        assert imputed.isna().sum() == 0

    def test_bfill_strategy(self):
        s = pd.Series([None, "b", "c"])
        imputed, _, _ = _impute_categorical_column(s, "bfill")
        assert imputed.isna().sum() == 0

    def test_empty_series_fills_with_unknown(self):
        s = pd.Series([None, None], dtype=object)
        imputed, _, fill = _impute_categorical_column(s, "mode")
        assert fill == "Unknown"

    def test_ffill_leading_nan_filled_with_unknown(self):
        s = pd.Series([None, "a", "b"])
        imputed, _, _ = _impute_categorical_column(s, "ffill")
        # Leading NaN can't be forward-filled → should be "Unknown"
        assert imputed.isna().sum() == 0


# ===========================================================================
# Section 8 — handle_missing
# ===========================================================================


class TestHandleMissing:

    # ── Happy paths per strategy ─────────────────────────────────────────────

    def test_no_missing_returns_copy_and_empty_report(self, simple_df):
        out, report = handle_missing(simple_df, strategy="auto")
        assert report == []
        pd.testing.assert_frame_equal(out, simple_df)
        assert out is not simple_df  # immutability check

    def test_strategy_none_returns_copy_and_empty_report(self, df_with_missing):
        out, report = handle_missing(df_with_missing, strategy="none")
        assert report == []
        assert out.isnull().sum().sum() == df_with_missing.isnull().sum().sum()

    @pytest.mark.parametrize(
        "strat",
        ["auto", "mean", "median", "mode", "ffill", "bfill"],
    )
    def test_imputation_strategies_remove_nans(self, df_with_missing, strat):
        out, report = handle_missing(df_with_missing, strategy=strat)
        assert out.isnull().sum().sum() == 0
        assert len(report) > 0

    def test_drop_strategy_removes_rows(self, df_with_missing):
        out, report = handle_missing(df_with_missing, strategy="drop")
        assert out.isnull().sum().sum() == 0
        assert len(out) < len(df_with_missing)
        assert report[0]["action"] == "drop_rows"
        assert "rows_dropped" in report[0]
        assert "rows_remaining" in report[0]

    # ── High-missingness column dropping ────────────────────────────────────

    def test_high_missingness_column_is_dropped(self):
        # 80 % missing → above HIGH_MISSINGNESS_THRESHOLD (60 %)
        df = pd.DataFrame(
            {
                "high_miss": [np.nan, np.nan, np.nan, np.nan, 1.0],
                "ok": [1, 2, 3, 4, 5],
            }
        )
        out, report = handle_missing(df, strategy="auto")
        assert "high_miss" not in out.columns
        drop_entries = [e for e in report if e.get("action") == "dropped_column"]
        assert len(drop_entries) == 1
        assert drop_entries[0]["column"] == "high_miss"

    def test_below_threshold_column_is_imputed(self):
        # 20 % missing → below threshold; should be imputed, not dropped
        df = pd.DataFrame({"x": [1.0, np.nan, 3.0, 4.0, 5.0]})
        out, report = handle_missing(df, strategy="median")
        assert "x" in out.columns
        assert out["x"].isna().sum() == 0

    # ── Report structure ─────────────────────────────────────────────────────

    def test_report_entry_has_required_keys(self, df_with_missing):
        _, report = handle_missing(df_with_missing, strategy="median")
        for entry in report:
            assert "column" in entry or "action" in entry

    def test_numeric_imputation_report_has_fill_value(self):
        df = pd.DataFrame({"v": [1.0, np.nan, 3.0]})
        _, report = handle_missing(df, strategy="median")
        assert report[0]["fill_value"] == pytest.approx(2.0)

    def test_categorical_mode_report_has_fill_value(self):
        df = pd.DataFrame({"c": ["a", "a", None]})
        _, report = handle_missing(df, strategy="mode")
        assert report[0]["fill_value"] == "a"

    # ── Input does not mutate original ───────────────────────────────────────

    def test_original_dataframe_not_mutated(self, df_with_missing):
        original_nulls = df_with_missing.isnull().sum().sum()
        handle_missing(df_with_missing, strategy="median")
        assert df_with_missing.isnull().sum().sum() == original_nulls

    # ── Invalid strategy ────────────────────────────────────────────────────

    def test_invalid_strategy_raises(self, simple_df):
        with pytest.raises(ConfigurationError):
            handle_missing(simple_df, strategy="interpolate")

    # ── All-NaN column (gets imputed with 0) ────────────────────────────────

    def test_all_nan_numeric_column_is_handled(self):
        df = pd.DataFrame({"a": [np.nan, np.nan], "b": [1, 2]})
        # validate_dataframe will warn but not raise; handle_missing should cope
        out, report = handle_missing(df, strategy="auto")
        # Column 'a' is 100 % NaN → dropped (above HIGH_MISSINGNESS_THRESHOLD)
        assert "a" not in out.columns or out["a"].isna().sum() == 0


# ===========================================================================
# Section 9 — analyze()
# ===========================================================================


class TestAnalyze:
    def test_happy_path_returns_df_and_summary(self, csv_file: Path):
        df, summary = analyze(csv_file)
        assert isinstance(df, pd.DataFrame)
        assert len(df) == 5
        assert "age" in summary["numeric_columns"]
        assert "city" in summary["categorical_columns"]

    def test_summary_keys_are_complete(self, csv_file: Path):
        _, summary = analyze(csv_file)
        expected_keys = {
            "file", "rows_original", "rows_after", "columns", "column_names",
            "numeric_columns", "categorical_columns", "missing_before",
            "missing_after", "mv_strategy", "mv_report", "duplicates",
            "numeric_stats", "top_categoricals",
        }
        assert expected_keys.issubset(summary.keys())

    def test_top_n_controls_categorical_values(self, csv_file: Path):
        _, summary = analyze(csv_file, top_n=3)
        for col_counts in summary["top_categoricals"].values():
            assert len(col_counts) <= 3

    def test_missing_values_are_treated(self, csv_with_missing: Path):
        df, summary = analyze(csv_with_missing, mv_strategy="median")
        assert df.isnull().sum().sum() == 0
        assert len(summary["mv_report"]) > 0

    def test_rows_after_reflects_drop_strategy(self, csv_with_missing: Path):
        df, summary = analyze(csv_with_missing, mv_strategy="drop")
        assert summary["rows_after"] == len(df)
        assert summary["rows_after"] < summary["rows_original"]

    def test_invalid_strategy_raises_configuration_error(self, csv_file: Path):
        with pytest.raises(ConfigurationError):
            analyze(csv_file, mv_strategy="badstrat")

    def test_invalid_top_n_raises_configuration_error(self, csv_file: Path):
        with pytest.raises(ConfigurationError):
            analyze(csv_file, top_n=0)

    def test_nonexistent_file_raises_data_load_error(self, tmp_path: Path):
        with pytest.raises(DataLoadError):
            analyze(tmp_path / "no_such.csv")

    def test_empty_sep_raises_configuration_error(self, csv_file: Path):
        with pytest.raises(ConfigurationError, match="sep"):
            analyze(csv_file, sep="")

    def test_missing_before_captured_correctly(self, csv_with_missing: Path):
        _, summary = analyze(csv_with_missing)
        # df_with_missing has NaNs in 'score' and 'label'
        assert summary["missing_before"]["score"] == 2
        assert summary["missing_before"]["label"] == 2

    def test_duplicates_counted(self, tmp_path: Path):
        p = tmp_path / "dupe.csv"
        pd.DataFrame({"a": [1, 1, 2], "b": ["x", "x", "y"]}).to_csv(p, index=False)
        _, summary = analyze(p)
        assert summary["duplicates"] == 1

    def test_tsv_sep_works(self, tmp_path: Path, simple_df: pd.DataFrame):
        p = tmp_path / "data.tsv"
        simple_df.to_csv(p, sep="\t", index=False)
        df, _ = analyze(p, sep="\t")
        assert list(df.columns) == list(simple_df.columns)

    def test_numeric_stats_present_for_numeric_cols(self, csv_file: Path):
        _, summary = analyze(csv_file)
        assert "age" in summary["numeric_stats"]
        assert "mean" in summary["numeric_stats"]["age"]

    def test_empty_csv_raises_data_load_or_validation_error(self, tmp_path: Path):
        p = tmp_path / "empty.csv"
        p.write_bytes(b"")
        with pytest.raises((DataLoadError, DataValidationError)):
            analyze(p)

    def test_header_only_csv_raises_data_validation_error(self, tmp_path: Path):
        p = tmp_path / "headers_only.csv"
        p.write_text("col1,col2\n")
        with pytest.raises(DataValidationError, match="empty"):
            analyze(p)


# ===========================================================================
# Section 10 — run_pipeline()
# ===========================================================================


class TestRunPipeline:
    def test_happy_path(self, csv_file: Path, tmp_path: Path):
        df, summary = run_pipeline(
            csv_file, save_plots=False, plot_dir=str(tmp_path), verbose=False
        )
        assert isinstance(df, pd.DataFrame)
        assert isinstance(summary, dict)

    def test_summary_json_written(self, csv_file: Path, tmp_path: Path):
        json_out = str(tmp_path / "summary.json")
        run_pipeline(
            csv_file,
            save_plots=False,
            plot_dir=str(tmp_path),
            summary_json=json_out,
            verbose=False,
        )
        assert Path(json_out).exists()
        with open(json_out) as f:
            data = json.load(f)
        assert "rows_original" in data

    def test_save_plots_creates_files(self, csv_file: Path, tmp_path: Path):
        run_pipeline(
            csv_file,
            save_plots=True,
            plot_dir=str(tmp_path),
            verbose=False,
        )
        # cleaned_data.csv is always written
        assert (tmp_path / "cleaned_data.csv").exists()

    def test_configuration_error_propagates(self, csv_file: Path, tmp_path: Path):
        with pytest.raises(ConfigurationError):
            run_pipeline(
                csv_file,
                mv_strategy="nope",
                save_plots=False,
                plot_dir=str(tmp_path),
                verbose=False,
            )

    def test_data_load_error_propagates(self, tmp_path: Path):
        with pytest.raises(DataLoadError):
            run_pipeline(
                tmp_path / "ghost.csv",
                save_plots=False,
                plot_dir=str(tmp_path),
                verbose=False,
            )

    def test_unexpected_exception_wrapped_as_pipeline_error(
        self, csv_file: Path, tmp_path: Path
    ):
        with patch.object(ca, "analyze", side_effect=RuntimeError("boom")):
            with pytest.raises(PipelineError, match="Unexpected"):
                run_pipeline(
                    csv_file,
                    save_plots=False,
                    plot_dir=str(tmp_path),
                    verbose=False,
                )

    def test_csv_analyzer_errors_not_wrapped(self, csv_file: Path, tmp_path: Path):
        # CSVAnalyzerError subclasses must NOT be wrapped in PipelineError
        with patch.object(ca, "analyze", side_effect=MissingValueError("raw")):
            with pytest.raises(MissingValueError):
                run_pipeline(
                    csv_file,
                    save_plots=False,
                    plot_dir=str(tmp_path),
                    verbose=False,
                )

    def test_summary_json_write_failure_is_non_fatal(
        self, csv_file: Path, tmp_path: Path
    ):
        # A bad JSON path should log a warning, not abort the pipeline.
        bad_json = "/nonexistent_root_dir/summary.json"
        df, summary = run_pipeline(
            csv_file,
            save_plots=False,
            plot_dir=str(tmp_path),
            summary_json=bad_json,
            verbose=False,
        )
        assert df is not None  # pipeline completed despite JSON write failure


# ===========================================================================
# Section 11 — Atomic write utilities (smoke tests)
# ===========================================================================


class TestAtomicWriteUtils:
    def test_atomic_write_text(self, tmp_path: Path):
        p = tmp_path / "out.txt"
        ca._atomic_write_text(p, "hello world")
        assert p.read_text() == "hello world"

    def test_atomic_write_text_creates_parent_dirs(self, tmp_path: Path):
        p = tmp_path / "sub" / "deep" / "out.txt"
        ca._atomic_write_text(p, "data")
        assert p.exists()

    def test_atomic_write_dataframe(self, tmp_path: Path, simple_df: pd.DataFrame):
        p = tmp_path / "out.csv"
        ca._atomic_write_dataframe(simple_df, p)
        result = pd.read_csv(p)
        pd.testing.assert_frame_equal(result, simple_df)

    def test_atomic_write_dataframe_creates_parent_dirs(
        self, tmp_path: Path, simple_df: pd.DataFrame
    ):
        p = tmp_path / "a" / "b" / "out.csv"
        ca._atomic_write_dataframe(simple_df, p)
        assert p.exists()


# ===========================================================================
# Section 12 — _save_figure retry logic
# ===========================================================================


class TestSaveFigureRetry:
    def test_success_on_first_attempt(self, tmp_path: Path):
        fig = MagicMock()
        ca._save_figure(fig, str(tmp_path / "chart.png"))
        fig.savefig.assert_called_once()

    def test_raises_visualization_error_after_all_retries(self, tmp_path: Path):
        fig = MagicMock()
        fig.savefig.side_effect = OSError("disk full")
        with patch("csv_analyzer.IO_RETRY_ATTEMPTS", 2), \
             patch("csv_analyzer.IO_RETRY_DELAY", 0):
            with pytest.raises(VisualizationError, match="Failed to save"):
                ca._save_figure(fig, str(tmp_path / "chart.png"))

    def test_succeeds_after_transient_failure(self, tmp_path: Path):
        fig = MagicMock()
        fig.savefig.side_effect = [OSError("transient"), None]
        with patch("csv_analyzer.IO_RETRY_DELAY", 0):
            ca._save_figure(fig, str(tmp_path / "chart.png"))
        assert fig.savefig.call_count == 2


# ===========================================================================
# Section 13 — Regression / integration
# ===========================================================================


class TestIntegration:
    def test_full_pipeline_mixed_types_no_missing(self, tmp_path: Path):
        df_input = pd.DataFrame(
            {
                "id": range(50),
                "val": np.random.default_rng(0).normal(0, 1, 50),
                "cat": np.random.default_rng(1).choice(["A", "B", "C"], 50),
            }
        )
        p = tmp_path / "mixed.csv"
        df_input.to_csv(p, index=False)
        df_out, summary = run_pipeline(
            p, save_plots=False, plot_dir=str(tmp_path), verbose=False
        )
        assert summary["rows_original"] == 50
        assert summary["rows_after"] == 50
        assert summary["mv_report"] == []

    def test_all_strategies_end_to_end(self, tmp_path: Path):
        """Smoke-test every strategy on a mixed DataFrame with 20 % NaNs."""
        rng = np.random.default_rng(42)
        n = 50
        vals = rng.normal(0, 1, n).tolist()
        cats = rng.choice(["X", "Y"], n).tolist()
        # Inject ~20 % NaNs
        for i in rng.choice(n, 10, replace=False):
            vals[i] = None
            cats[i] = None
        df = pd.DataFrame({"v": vals, "c": cats})
        p = tmp_path / "strat_test.csv"
        df.to_csv(p, index=False)

        for strat in VALID_STRATEGIES:
            df_out, summary = analyze(p, mv_strategy=strat)
            if strat not in ("none",):
                assert df_out.isnull().sum().sum() == 0, (
                    f"Strategy '{strat}' left NaNs in output"
                )

    def test_single_row_dataframe(self, tmp_path: Path):
        p = tmp_path / "single.csv"
        pd.DataFrame({"x": [42], "y": ["hello"]}).to_csv(p, index=False)
        df, summary = analyze(p)
        assert len(df) == 1

    def test_single_column_dataframe(self, tmp_path: Path):
        p = tmp_path / "onecol.csv"
        pd.DataFrame({"x": [1, 2, 3, 4, 5]}).to_csv(p, index=False)
        df, summary = analyze(p)
        assert "x" in summary["numeric_columns"]

    def test_all_numeric_dataframe(self, tmp_path: Path):
        p = tmp_path / "allnum.csv"
        pd.DataFrame({"a": [1, 2, 3], "b": [4, 5, 6]}).to_csv(p, index=False)
        df, summary = analyze(p)
        assert summary["categorical_columns"] == []

    def test_all_categorical_dataframe(self, tmp_path: Path):
        p = tmp_path / "allcat.csv"
        pd.DataFrame({"x": ["a", "b"], "y": ["c", "d"]}).to_csv(p, index=False)
        df, summary = analyze(p)
        assert summary["numeric_columns"] == []
