"""
Preparing data for Chart.js.

The browser sends four choices:
    value      - the numerical column to show (e.g. Revenue)
    group      - an optional column to group by (e.g. Region or Date)
    aggregation- how to combine values in a group (sum, mean, count, ...)
    chart_type - bar, line or pie

and receives labels, values and some explanatory text. Rules here stop the
charts from being misleading, for example pie charts are only drawn for
totals or counts of positive values, and categories are aggregated rather
than plotted row by row.
"""

import numpy as np

from backend.analysis import AGGREGATION_LABELS, choose_date_frequency, group_and_aggregate
from backend.formatting import first_lower, format_number, format_percent

CHART_TYPES = ["bar", "line", "pie"]
MAX_CATEGORIES = 12      # more bars than this become hard to read
MAX_PIE_SLICES = 8       # more slices than this cannot be told apart
MAX_LINE_POINTS = 200    # when plotting rows one by one
HISTOGRAM_BINS = 10


class ChartError(Exception):
    """A chart request that cannot be drawn. The message is shown to the user."""


def check_choices(dataset, value, group, aggregation, chart_type):
    """Make sure the requested columns and options make sense."""
    types = dataset["types"]
    if chart_type not in CHART_TYPES:
        raise ChartError("Please choose a bar, line or pie chart.")
    if aggregation not in AGGREGATION_LABELS:
        raise ChartError("Please choose a valid way to combine values.")
    if aggregation != "count" and value not in types["numerical"]:
        raise ChartError("Please choose a numerical column to visualise.")
    if group and group not in types["categorical"] + types["date"]:
        raise ChartError("Please choose a category or date column to group by.")
    if not group and value not in types["numerical"]:
        raise ChartError("Counting records needs a column to group by.")


def value_description(aggregation, value):
    """'Total Revenue', 'Average Price' or 'Number of records'."""
    if aggregation == "count":
        return "Number of records"
    return f"{AGGREGATION_LABELS[aggregation].capitalize()} {value}"


def ungrouped_chart(dataset, value, chart_type):
    """Without grouping: a line across records, or a histogram of values."""
    series = dataset["df"][value].dropna()
    if series.empty:
        raise ChartError(f"{value} has no values to chart.")

    if chart_type == "line":
        step = max(1, int(np.ceil(len(series) / MAX_LINE_POINTS)))
        sampled = series.iloc[::step]
        note = f"Showing every {step} record(s) in file order." if step > 1 else "Showing each record in file order."
        return {
            "labels": [f"Row {index + 1}" for index in sampled.index],
            "values": sampled.tolist(),
            "title": f"{value} across records",
            "x_label": "Record",
            "y_label": value,
            "note": note,
        }

    # Bar and pie: how many values fall into each range (a histogram).
    bins = min(HISTOGRAM_BINS, max(1, series.nunique()))
    counts, edges = np.histogram(series, bins=bins)
    currency = dataset["currencies"].get(value)
    labels = [
        f"{format_number(edges[i], currency)} – {format_number(edges[i + 1], currency)}"
        for i in range(len(counts))
    ]
    return {
        "labels": labels,
        "values": counts.tolist(),
        "title": f"Distribution of {value}",
        "x_label": f"{value} range",
        "y_label": "Number of records",
        "note": "Each section shows how many records fall in that range of values.",
        "is_count": True,
    }


def limit_categories(results, chart_type):
    """
    Keep the biggest groups so the chart stays readable.
    Bars show the top 12. Pies show the top 7 plus one 'Other' slice that
    combines the rest (pies are only drawn for totals and counts, so adding
    the remaining groups together is correct).
    """
    if chart_type == "pie":
        if len(results) <= MAX_PIE_SLICES:
            return results, None
        top = results.iloc[:MAX_PIE_SLICES - 1].copy()
        top["Other"] = results.iloc[MAX_PIE_SLICES - 1:].sum()
        hidden = len(results) - (MAX_PIE_SLICES - 1)
        return top, f"Showing the largest {MAX_PIE_SLICES - 1} groups; the other {hidden} are combined as 'Other'."

    if len(results) <= MAX_CATEGORIES:
        return results, None
    return results.iloc[:MAX_CATEGORIES], f"Showing the top {MAX_CATEGORIES} of {len(results)} groups."


def grouped_chart(dataset, value, group, aggregation, chart_type):
    """With grouping: aggregate values per category or per time period."""
    df = dataset["df"]
    is_date = group in dataset["types"]["date"]
    frequency = choose_date_frequency(df[group]) if is_date else None
    value_column = None if aggregation == "count" else value

    results = group_and_aggregate(df, group, value_column, aggregation, frequency)
    if results.empty:
        raise ChartError("There is no data to show for this combination.")

    if chart_type == "pie":
        if is_date:
            raise ChartError("Pie charts are not suitable for time periods. Try a line or bar chart.")
        if aggregation not in ("sum", "count"):
            raise ChartError("Pie charts show parts of a whole, so they only work with Total or Count.")
        if (results < 0).any():
            raise ChartError("Pie charts cannot show negative values. Try a bar chart instead.")

    all_results = results  # kept whole for the summary table
    note = None
    if not is_date:
        results, note = limit_categories(results, chart_type)
    else:
        names = {"D": "day", "W": "week", "M": "month", "Y": "year"}
        note = f"Grouped by {names[frequency]}."

    measure = value_description(aggregation, value)
    return {
        "labels": [str(label) for label in results.index],
        "values": [float(number) for number in results.values],
        "title": f"{measure} by {group}",
        "x_label": group,
        "y_label": measure,
        "note": note,
        "is_count": aggregation == "count",
        "is_time": is_date,
        "results": all_results,
    }


def summarise_results(results, aggregation, value, currency, is_time):
    """Readable sentences and a table describing grouped results."""
    measure = first_lower(value_description(aggregation, value))

    def fmt(number):
        return format_number(number, None if aggregation == "count" else currency)

    total = results.sum()
    show_share = aggregation in ("sum", "count") and (results >= 0).all() and total > 0

    rows = [
        [str(label), fmt(number), format_percent(number, total) if show_share else ""]
        for label, number in results.items()
    ]

    if is_time:
        first, last = results.iloc[0], results.iloc[-1]
        sentence = f"The {measure} went from {fmt(first)} in {results.index[0]} to {fmt(last)} in {results.index[-1]}."
    else:
        highest = results.idxmax()
        lowest = results.idxmin()
        sentence = (
            f"{highest} has the highest {measure} ({fmt(results.max())}) and "
            f"{lowest} has the lowest ({fmt(results.min())})."
        )
    return {
        "sentence": sentence,
        "headers": ["Group", value_description(aggregation, value), "Share" if show_share else ""],
        "rows": rows,
    }


def build_chart(dataset, value, group, aggregation, chart_type):
    """The main entry point used by the /api/chart route."""
    check_choices(dataset, value, group, aggregation, chart_type)
    currency = None if aggregation == "count" else dataset["currencies"].get(value)

    if not group:
        chart = ungrouped_chart(dataset, value, chart_type)
        chart["summary"] = None
    else:
        chart = grouped_chart(dataset, value, group, aggregation, chart_type)
        chart["summary"] = summarise_results(chart.pop("results"), aggregation, value, currency, chart["is_time"])

    chart["chart_type"] = chart_type
    chart["currency"] = None if chart.get("is_count") else currency
    return chart
