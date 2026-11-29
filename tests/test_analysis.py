"""Tests for summaries, statistics and observations (backend/analysis.py)."""

import pandas as pd

from backend.analysis import (
    analyse_dataset,
    build_summary,
    categorical_stats,
    count_outliers,
    describe_correlation,
    group_and_aggregate,
    numerical_stats,
)
from backend.formatting import format_number, format_percent


def test_summary_counts(small_dataset):
    summary = build_summary(small_dataset["df"], small_dataset["types"])
    assert summary["rows"] == 8
    assert summary["columns"] == 7
    assert summary["missing"] == 3      # one Units value + two Region values
    assert summary["duplicates"] == 1
    assert summary["numerical"] == 3
    assert summary["categorical"] == 2


def test_numerical_stats():
    stats = numerical_stats(pd.Series([10, 20, 30, None, 40]))
    assert stats["mean"] == 25
    assert stats["median"] == 25
    assert stats["min"] == 10
    assert stats["max"] == 40
    assert stats["sum"] == 100
    assert stats["range"] == 30
    assert round(stats["std"], 4) == 12.9099
    assert stats["count"] == 4
    assert stats["missing"] == 1


def test_numerical_stats_uses_currency():
    stats = numerical_stats(pd.Series([1000.5, 2000]), currency="£")
    assert stats["formatted"]["sum"] == "£3,000.50"


def test_categorical_stats():
    stats = categorical_stats(pd.Series(["A", "B", "A", "C", "A", "B", None]))
    assert stats["unique"] == 3
    assert stats["most_common"] == "A"
    assert stats["most_common_count"] == 3
    assert stats["least_common"] == "C"
    assert stats["top_values"][0] == {"value": "A", "count": 3, "percent": "50%"}
    assert not stats["all_unique"]


def test_outliers_detected():
    assert count_outliers(pd.Series([10, 11, 12, 11, 10, 12, 500])) == 1
    assert count_outliers(pd.Series([1, 2, 3, 4, 5])) == 0


def test_group_totals(small_dataset):
    totals = group_and_aggregate(small_dataset["df"], "Region", "Revenue", "sum")
    assert totals.to_dict() == {"North": 550, "East": 260, "South": 250}
    assert totals.index[0] == "North"   # largest first


def test_group_average_and_count(small_dataset):
    df = small_dataset["df"]
    assert group_and_aggregate(df, "Region", "Revenue", "mean")["South"] == 125
    assert group_and_aggregate(df, "Product", None, "count").to_dict() == {"Tablet": 3, "Laptop": 3, "Phone": 2}
    assert group_and_aggregate(df, "Region", "Revenue", "max")["North"] == 300
    assert group_and_aggregate(df, "Region", "Revenue", "min")["North"] == 100
    assert group_and_aggregate(df, "Region", "Revenue", "median")["North"] == 150


def test_group_by_month_is_in_date_order(small_dataset):
    monthly = group_and_aggregate(small_dataset["df"], "Date", "Revenue", "sum", "M")
    assert list(monthly.index) == ["Jan 2024", "Feb 2024", "Mar 2024", "Apr 2024"]
    assert monthly["Mar 2024"] == 560


def test_describe_correlation():
    assert describe_correlation(0.9) == "strong positive"
    assert describe_correlation(-0.4) == "moderate negative"
    assert describe_correlation(0.05) == "no meaningful"


def test_observations_are_based_on_real_data(small_dataset):
    analysis = analyse_dataset(small_dataset)
    text = " ".join(analysis["observations"])
    assert "8 rows and 7 columns" in text
    assert "3 missing values" in text
    assert "1 duplicate row" in text
    assert "The average Revenue is £162.50." in text
    assert "North has the highest total Revenue (£550)" in text


def test_quality_report(small_dataset):
    quality = analyse_dataset(small_dataset)["quality"]
    assert quality["missing_by_column"][0] == {"column": "Region", "missing": 2, "percent": "25%"}
    assert quality["constant_columns"] == []


def test_formatting_helpers():
    assert format_number(1234) == "1,234"
    assert format_number(245.6, "£") == "£245.60"
    assert format_number(-12.5, "$") == "-$12.50"
    assert format_number(None) == "—"
    assert format_percent(1, 8) == "12.5%"
    assert format_percent(1, 0) == "0%"
