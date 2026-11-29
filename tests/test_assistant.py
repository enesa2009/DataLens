"""Tests for the Ask DataLens question assistant (backend/assistant.py)."""

import pytest

from backend.assistant import answer_question, find_columns, normalise


def ask(dataset, question):
    return answer_question(dataset, question)


def test_normalise():
    assert normalise("What's the Total_Revenue?") == "what s the total revenue"


def test_finds_columns_with_plurals_and_capitals():
    matches, _, _ = find_columns(" which regions have the highest revenue ", ["Region", "Revenue"])
    assert [match[2] for match in matches] == ["Region", "Revenue"]


def test_synonyms_map_to_columns():
    matches, _, notes = find_columns(" total sales ", ["Revenue", "Profit"])
    assert [match[2] for match in matches] == ["Revenue"]
    assert notes


def test_revenue_is_not_treated_as_profit():
    matches, _, _ = find_columns(" total profit ", ["Revenue"])
    assert matches == []


@pytest.mark.parametrize("question, expected", [
    ("How many rows are there?", "8 rows"),
    ("How many columns are there?", "7 columns"),
    ("What columns are available?", "Order ID, Date, Region"),
    ("How many missing values are there?", "3 missing values"),
    ("Are there duplicate rows?", "1 duplicate row"),
])
def test_general_questions(small_dataset, question, expected):
    assert expected in ask(small_dataset, question)["answer"]


@pytest.mark.parametrize("question, expected", [
    ("What is the average Revenue?", "£162.50"),
    ("what is the AVERAGE revenue", "£162.50"),
    ("What is the total Sales?", "£1,300"),
    ("What is the median Revenue?", "£135"),
    ("What is the highest Revenue?", "£300"),
    ("What is the lowest Revenue?", "£50"),
    ("What is the range of Revenue?", "£250"),
    ("What is the standard deviation of Profit?", "£24.49"),
])
def test_numerical_questions(small_dataset, question, expected):
    result = ask(small_dataset, question)
    assert result["understood"]
    assert expected in result["answer"]


def test_highest_value_without_column_lists_every_column(small_dataset):
    result = ask(small_dataset, "What is the highest recorded value?")
    assert result["table"] is not None
    assert len(result["table"]["rows"]) == 3


def test_categorical_questions(small_dataset):
    assert "North" in ask(small_dataset, "What is the most common Region?")["answer"]
    assert "3 different values" in ask(small_dataset, "How many different products are there?")["answer"]


def test_grouped_questions(small_dataset):
    assert ask(small_dataset, "Which region has the highest revenue?")["answer"].startswith("North has the highest total Revenue: £550")
    assert ask(small_dataset, "Which region has the lowest revenue?")["answer"].startswith("South")

    result = ask(small_dataset, "Compare the average revenue between regions")
    assert "average Revenue" in result["answer"]
    assert result["table"]["rows"][:2] == [["East", "£260"], ["North", "£183.33"]]

    result = ask(small_dataset, "What is the total revenue for each product?")
    assert ["Laptop", "£660"] in result["table"]["rows"]


def test_count_by_group(small_dataset):
    result = ask(small_dataset, "Number of orders by product")
    assert "number of records" in result["answer"]
    assert ["Tablet", "3"] in result["table"]["rows"]


def test_value_filters(small_dataset):
    assert "£550" in ask(small_dataset, "What is the total revenue in the North?")["answer"]
    assert "3 rows" in ask(small_dataset, "How many orders are from laptops?")["answer"]


def test_correlation_question(small_dataset):
    result = ask(small_dataset, "Is Revenue correlated with Profit?")
    assert "strong positive correlation" in result["answer"]
    assert result["chart"]["type"] == "scatter"


def test_trend_question(small_dataset):
    result = ask(small_dataset, "Is revenue increasing over time?")
    assert "per month" in result["answer"]
    assert "Jan 2024" in result["answer"] and "Apr 2024" in result["answer"]
    assert result["chart"]["type"] == "line"


def test_trend_without_date_column(tmp_path):
    from backend.data_loader import load_dataset
    from tests.conftest import write_csv

    dataset = load_dataset(write_csv(tmp_path, "t.csv", "Name,Score\nA,1\nB,2\nC,3\n"))
    result = ask(dataset, "Is score increasing over time?")
    assert not result["understood"]
    assert "no date column" in result["answer"]


def test_unsupported_question_is_handled_politely(small_dataset):
    result = ask(small_dataset, "What is the meaning of life?")
    assert not result["understood"]
    assert result["suggestions"]


def test_empty_and_long_questions(small_dataset):
    assert not ask(small_dataset, "   ")["understood"]
    assert not ask(small_dataset, "x" * 500)["understood"]
