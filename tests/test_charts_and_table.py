"""Tests for chart data (backend/charts.py) and the data table (backend/table.py)."""

import pytest

from backend.charts import ChartError, build_chart
from backend.table import get_table_page


def test_grouped_bar_chart(small_dataset):
    chart = build_chart(small_dataset, "Revenue", "Region", "sum", "bar")
    assert chart["labels"] == ["North", "East", "South"]
    assert chart["values"] == [550, 260, 250]
    assert chart["currency"] == "£"
    assert "North has the highest" in chart["summary"]["sentence"]


def test_time_chart_uses_dates_in_order(small_dataset):
    chart = build_chart(small_dataset, "Revenue", "Date", "sum", "line")
    assert chart["labels"] == ["Jan 2024", "Feb 2024", "Mar 2024", "Apr 2024"]


def test_ungrouped_bar_chart_is_a_histogram(small_dataset):
    chart = build_chart(small_dataset, "Revenue", None, "sum", "bar")
    assert sum(chart["values"]) == 8
    assert chart["title"] == "Distribution of Revenue"


def test_count_chart_needs_no_value_column(small_dataset):
    chart = build_chart(small_dataset, "", "Product", "count", "pie")
    assert sum(chart["values"]) == 8


@pytest.mark.parametrize("value, group, aggregation, chart_type", [
    ("Revenue", "Region", "mean", "pie"),      # averages are not parts of a whole
    ("Revenue", "Date", "sum", "pie"),         # pie of time periods is misleading
    ("Region", None, "sum", "bar"),            # not a numerical column
    ("Revenue", "Revenue", "sum", "bar"),      # cannot group by a number column
    ("Revenue", "Region", "sum", "radar"),     # unknown chart type
])
def test_invalid_chart_requests(small_dataset, value, group, aggregation, chart_type):
    with pytest.raises(ChartError):
        build_chart(small_dataset, value, group, aggregation, chart_type)


def test_table_paging(small_dataset):
    page = get_table_page(small_dataset["df"], page=2, page_size=10)
    assert page["page"] == 1            # only one page exists, so it is corrected
    assert page["total_rows"] == 8
    assert len(page["rows"]) == 8


def test_table_search_ignores_case(small_dataset):
    page = get_table_page(small_dataset["df"], search="laptop")
    assert page["total_matches"] == 3


def test_table_sorts_numbers_numerically(small_dataset):
    page = get_table_page(small_dataset["df"], sort_column="Revenue", direction="desc")
    revenue_index = page["columns"].index("Revenue")
    assert [row[revenue_index] for row in page["rows"]][:3] == [300, 260, 200]


def test_table_sorts_text_and_puts_missing_last(small_dataset):
    page = get_table_page(small_dataset["df"], sort_column="Region")
    region_index = page["columns"].index("Region")
    regions = [row[region_index] for row in page["rows"]]
    assert regions[:4] == ["East", "North", "North", "North"]
    assert regions[-1] is None


def test_table_values_are_json_friendly(small_dataset):
    page = get_table_page(small_dataset["df"])
    first_row = page["rows"][0]
    assert first_row[1] == "2024-01-05"   # dates become text
    assert page["rows"][3][4] is None      # missing Units becomes None (null in JSON)
