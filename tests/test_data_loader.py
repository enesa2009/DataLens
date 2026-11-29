"""Tests for reading and validating CSV files (backend/data_loader.py)."""

import pytest

from backend.data_loader import DatasetError, detect_delimiter, is_allowed_file, load_dataset
from tests.conftest import write_csv


def test_allowed_file_extensions():
    assert is_allowed_file("sales.csv")
    assert is_allowed_file("SALES.CSV")
    assert not is_allowed_file("sales.xlsx")
    assert not is_allowed_file("sales")
    assert not is_allowed_file("")
    assert not is_allowed_file("evil.csv.exe")


def test_valid_csv_loads_with_correct_types(small_dataset):
    df = small_dataset["df"]
    types = small_dataset["types"]
    assert df.shape == (8, 7)
    assert types["numerical"] == ["Units", "Revenue", "Profit"]
    assert types["categorical"] == ["Region", "Product"]
    assert types["date"] == ["Date"]
    assert types["identifier"] == ["Order ID"]


def test_currency_text_becomes_numbers(small_dataset):
    assert small_dataset["df"]["Revenue"].sum() == 1300
    assert small_dataset["currencies"] == {"Revenue": "£", "Profit": "£"}


def test_numbers_with_thousands_separators(tmp_path):
    path = write_csv(tmp_path, "t.csv", 'Name,Amount\nA,"1,200"\nB,"2,500.50"\n')
    dataset = load_dataset(path)
    assert dataset["df"]["Amount"].tolist() == [1200, 2500.5]
    assert "Amount" not in dataset["currencies"]


@pytest.mark.parametrize("text, expected", [
    ("a,b,c\n1,2,3", ","),
    ("a;b;c\n1;2;3", ";"),
    ("a\tb\tc\n1\t2\t3", "\t"),
    ("single\n1", ","),
])
def test_detect_delimiter(text, expected):
    assert detect_delimiter(text) == expected


def test_semicolon_file_loads(tmp_path):
    path = write_csv(tmp_path, "t.csv", "City;Population\nLeeds;800000\nYork;200000\n")
    dataset = load_dataset(path)
    assert list(dataset["df"].columns) == ["City", "Population"]


def test_windows_1252_encoding(tmp_path):
    path = write_csv(tmp_path, "t.csv", "Café,Price\nLatté,3\nCrème,4\n", encoding="cp1252")
    dataset = load_dataset(path)
    assert "Café" in dataset["df"].columns


def test_day_first_dates_are_understood(tmp_path):
    path = write_csv(tmp_path, "t.csv", "Date,Sales\n25/01/2024,5\n03/02/2024,7\n10/03/2024,9\n")
    df = load_dataset(path)["df"]
    assert df["Date"].dt.month.tolist() == [1, 2, 3]


def test_empty_file_is_rejected(tmp_path):
    path = write_csv(tmp_path, "t.csv", "")
    with pytest.raises(DatasetError, match="empty"):
        load_dataset(path)


def test_headers_without_rows_are_rejected(tmp_path):
    path = write_csv(tmp_path, "t.csv", "a,b,c\n")
    with pytest.raises(DatasetError, match="no rows"):
        load_dataset(path)


def test_missing_column_names_are_rejected(tmp_path):
    path = write_csv(tmp_path, "t.csv", ",,\n1,2,3\n4,5,6\n")
    with pytest.raises(DatasetError, match="no column names"):
        load_dataset(path)


def test_numbers_as_header_are_rejected(tmp_path):
    path = write_csv(tmp_path, "t.csv", "1,2,3\n4,5,6\n")
    with pytest.raises(DatasetError, match="column names"):
        load_dataset(path)


def test_some_blank_headers_are_renamed(tmp_path):
    path = write_csv(tmp_path, "t.csv", "Name,,Score\nA,x,1\nB,y,2\n")
    dataset = load_dataset(path)
    assert list(dataset["df"].columns) == ["Name", "Column 2", "Score"]
    assert dataset["warnings"]


def test_inconsistent_rows_give_friendly_error(tmp_path):
    path = write_csv(tmp_path, "t.csv", "a,b\n1,2\n3,4,5,6\n")
    with pytest.raises(DatasetError, match="different number of values"):
        load_dataset(path)


def test_binary_file_is_rejected(tmp_path):
    path = tmp_path / "t.csv"
    path.write_bytes(b"PK\x03\x04\x00\x00binary content")
    with pytest.raises(DatasetError, match="does not look like a text CSV"):
        load_dataset(str(path))


def test_dataset_without_numbers_loads_with_warning(tmp_path):
    path = write_csv(tmp_path, "t.csv", "Name,Colour\nA,Red\nB,Blue\n")
    dataset = load_dataset(path)
    assert dataset["types"]["numerical"] == []
    assert any("No numerical columns" in message for message in dataset["warnings"])


def test_empty_trailing_columns_and_rows_are_removed(tmp_path):
    path = write_csv(tmp_path, "t.csv", "a,b,\n1,2,\n,,\n3,4,\n")
    df = load_dataset(path)["df"]
    assert df.shape == (2, 2)
