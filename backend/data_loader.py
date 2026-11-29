"""
Reading and validating CSV files.

The main function is load_dataset(path). It:
  1. reads the raw bytes and works out the text encoding,
  2. works out which delimiter separates the columns (, ; tab or |),
  3. loads the data with Pandas,
  4. tidies column names and removes completely empty rows/columns,
  5. converts text such as "£1,200" into real numbers,
  6. recognises date columns,
  7. decides whether each column is numerical, categorical, date or an ID.

Problems are reported with DatasetError, whose message is always safe and
friendly enough to show directly to the user.
"""

import io
import re
import warnings

import pandas as pd

ALLOWED_EXTENSIONS = {"csv"}

# Encodings tried in order. "utf-8-sig" also handles files saved by Excel
# with a byte-order mark. "latin-1" can decode any bytes, so it is the last
# resort and guarantees that some text is produced.
ENCODINGS_TO_TRY = ["utf-8-sig", "cp1252", "latin-1"]

POSSIBLE_DELIMITERS = [",", ";", "\t", "|"]

CURRENCY_SYMBOLS = "£$€¥₹"

# A value "looks like a date" if it matches one of these simple shapes,
# e.g. 2024-01-31, 31/01/2024, 2024-01, 31 Jan 2024 or Jan 31, 2024.
DATE_LIKE_PATTERN = re.compile(
    r"^\d{1,4}[-/.]\d{1,2}([-/.]\d{1,4})?([ T]\d{1,2}:\d{2}(:\d{2})?)?$"
    r"|^\d{1,2} [A-Za-z]{3,9},? \d{4}$"
    r"|^[A-Za-z]{3,9} \d{1,2},? \d{4}$"
)

# Column names that suggest a column is an identifier, e.g. "ID", "Order ID".
ID_NAME_PATTERN = re.compile(r"(^|[\s_\-])id$|^id[\s_\-]|^id$", re.IGNORECASE)


class DatasetError(Exception):
    """A problem with an uploaded file. The message is shown to the user."""


def is_allowed_file(filename):
    """Return True if the filename ends with an allowed extension (.csv)."""
    if not filename or "." not in filename:
        return False
    extension = filename.rsplit(".", 1)[1].lower()
    return extension in ALLOWED_EXTENSIONS


# ---------------------------------------------------------------------------
# Step 1 and 2: reading the text and finding the delimiter
# ---------------------------------------------------------------------------

def read_text(path):
    """Read a file and decode it into text, trying several encodings."""
    with open(path, "rb") as file:
        raw_bytes = file.read()

    if not raw_bytes.strip():
        raise DatasetError("The file is empty. Please upload a CSV file that contains data.")

    # UTF-16 files (sometimes produced by Excel) start with a special marker.
    if raw_bytes.startswith((b"\xff\xfe", b"\xfe\xff")):
        try:
            return raw_bytes.decode("utf-16")
        except UnicodeDecodeError:
            raise DatasetError("The file's text encoding could not be read.")

    # Null bytes almost always mean a binary file (e.g. an Excel .xlsx file
    # that has been renamed to .csv).
    if b"\x00" in raw_bytes[:8192]:
        raise DatasetError(
            "This file does not look like a text CSV file. If it is an Excel "
            "workbook, open it in Excel and use 'Save As > CSV' first."
        )

    for encoding in ENCODINGS_TO_TRY:
        try:
            return raw_bytes.decode(encoding)
        except UnicodeDecodeError:
            continue

    raise DatasetError("The file's text encoding could not be read.")


def detect_delimiter(text):
    """Pick the delimiter that appears most often in the first line."""
    first_line = text.lstrip().splitlines()[0] if text.strip() else ""
    counts = {delimiter: first_line.count(delimiter) for delimiter in POSSIBLE_DELIMITERS}
    best_delimiter = max(counts, key=counts.get)
    return best_delimiter if counts[best_delimiter] > 0 else ","


def parse_csv_text(text, delimiter):
    """Turn CSV text into a DataFrame, translating Pandas errors into friendly ones."""
    try:
        return pd.read_csv(io.StringIO(text), sep=delimiter, skipinitialspace=True)
    except pd.errors.EmptyDataError:
        raise DatasetError("The file does not contain any data.")
    except pd.errors.ParserError as error:
        line_match = re.search(r"line (\d+)", str(error))
        where = f" (problem found on line {line_match.group(1)})" if line_match else ""
        raise DatasetError(
            "The file could not be read as a CSV. Some rows have a different "
            f"number of values from the header row{where}."
        )
    except (ValueError, UnicodeError):
        raise DatasetError("The file could not be read as a CSV file.")


# ---------------------------------------------------------------------------
# Step 4: tidying the table
# ---------------------------------------------------------------------------

def is_unnamed(column_name):
    """Pandas names blank header cells 'Unnamed: 3'. Detect those (and blanks)."""
    name = str(column_name).strip()
    return name == "" or name.startswith("Unnamed:")


def looks_like_number(text):
    """Return True if a piece of text is just a number, e.g. '12' or '3.5'."""
    return re.fullmatch(r"-?\d+(\.\d+)?", str(text).strip()) is not None


def tidy_table(df):
    """
    Remove empty rows/columns and fix column names.

    Returns the tidied DataFrame and a list of warning messages for the user.
    """
    messages = []

    # Drop rows and columns where every single cell is empty
    # (often caused by trailing commas or blank lines in the file).
    df = df.dropna(how="all")
    empty_unnamed = [col for col in df.columns if is_unnamed(col) and df[col].isna().all()]
    df = df.drop(columns=empty_unnamed)

    if df.shape[1] == 0:
        raise DatasetError("The file does not contain any columns of data.")

    names = [str(col).strip() for col in df.columns]

    if all(is_unnamed(name) for name in names):
        raise DatasetError(
            "The file has no column names. The first row of a CSV should "
            "contain a name for each column, such as 'Date,Region,Revenue'."
        )
    if all(looks_like_number(name) for name in names):
        raise DatasetError(
            "The first row looks like data rather than column names. Please "
            "add a header row with a name for each column."
        )

    fixed_names = []
    for position, name in enumerate(names, start=1):
        if is_unnamed(name):
            fixed_names.append(f"Column {position}")
        else:
            fixed_names.append(name)
    renamed_count = sum(1 for name in names if is_unnamed(name))
    if renamed_count:
        messages.append(
            f"{renamed_count} column(s) had no name and were called 'Column N' instead."
        )
    df.columns = fixed_names

    if df.empty:
        raise DatasetError("The file has column names but no rows of data.")

    return df.reset_index(drop=True), messages


# ---------------------------------------------------------------------------
# Step 5 and 6: converting text columns into numbers and dates
# ---------------------------------------------------------------------------

def is_text_column(series):
    """True for columns that hold text (object or string dtype in Pandas 2 or 3)."""
    return pd.api.types.is_object_dtype(series) or pd.api.types.is_string_dtype(series)


def convert_numeric_text(df):
    """
    Turn text columns such as "£1,200.50" or " 1,024 " into real numbers.

    A column is only converted if at least 95% of its values become valid
    numbers, so genuine text columns are left alone.
    Returns a dictionary of {column name: currency symbol} for columns that
    used a currency symbol, so we can show the same symbol back to the user.
    """
    currencies = {}
    for column in df.columns:
        if not is_text_column(df[column]):
            continue

        values = df[column].dropna().astype(str).str.strip()
        values = values[values != ""]
        if values.empty:
            continue

        cleaned = values.str.replace(f"[{CURRENCY_SYMBOLS},\\s]", "", regex=True)
        numbers = pd.to_numeric(cleaned, errors="coerce")
        if numbers.notna().mean() < 0.95:
            continue

        # Convert the whole column (missing values stay missing).
        full_text = df[column].astype("string").str.strip()
        full_cleaned = full_text.str.replace(f"[{CURRENCY_SYMBOLS},\\s]", "", regex=True)
        df[column] = pd.to_numeric(full_cleaned, errors="coerce").astype("float64")

        # Remember the currency symbol if most values started with one.
        first_characters = values.str.lstrip("-").str[0]
        for symbol in CURRENCY_SYMBOLS:
            if (first_characters == symbol).mean() >= 0.5:
                currencies[column] = symbol
                break
    return currencies


def guess_day_first(values):
    """
    Decide whether dates like 03/04/2024 mean 3 April (day first) or
    March 4 (month first). If any first number is above 12 it must be a day;
    if any second number is above 12 the first must be a month.
    Otherwise default to day first (the UK convention).
    """
    parts = values.str.extract(r"^(\d{1,2})[-/.](\d{1,2})[-/.]")
    first = pd.to_numeric(parts[0], errors="coerce")
    second = pd.to_numeric(parts[1], errors="coerce")
    if (first > 12).any():
        return True
    if (second > 12).any():
        return False
    return True


def try_parse_dates(series):
    """Return the column converted to dates, or None if it is not a date column."""
    values = series.dropna().astype(str).str.strip()
    if values.empty or values.str.match(DATE_LIKE_PATTERN).mean() < 0.8:
        return None

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        if values.str.match(r"^\d{4}-\d{1,2}").all():
            parsed = pd.to_datetime(series, errors="coerce", format="ISO8601")
        else:
            day_first = guess_day_first(values)
            parsed = pd.to_datetime(series, errors="coerce", dayfirst=day_first, format="mixed")

    if parsed.notna().sum() < 0.8 * len(values):
        return None
    return parsed


def convert_date_columns(df):
    """Convert every text column that holds dates into a real date column."""
    for column in df.columns:
        if is_text_column(df[column]):
            parsed = try_parse_dates(df[column])
            if parsed is not None:
                df[column] = parsed


# ---------------------------------------------------------------------------
# Step 7: deciding the type of each column
# ---------------------------------------------------------------------------

def is_identifier_column(name, series):
    """
    An ID column: named like an ID, with every value different.
    The series passed in should come from the table with duplicate rows
    removed, because a duplicated row also repeats its ID.
    """
    if not ID_NAME_PATTERN.search(str(name)):
        return False
    values = series.dropna()
    if values.empty or values.nunique() != len(values):
        return False
    if pd.api.types.is_numeric_dtype(values):
        return bool((values % 1 == 0).all())
    return True


def detect_column_types(df):
    """
    Sort columns into four groups:
      numerical   - numbers we can calculate with (Revenue, Price)
      categorical - text labels (Region, Product)
      date        - dates or times
      identifier  - ID columns (Order ID); averages of IDs are meaningless
    """
    types = {"numerical": [], "categorical": [], "date": [], "identifier": []}
    unique_rows = df.drop_duplicates()
    for column in df.columns:
        series = df[column]
        if is_identifier_column(column, unique_rows[column]):
            types["identifier"].append(column)
        elif pd.api.types.is_bool_dtype(series):
            types["categorical"].append(column)
        elif pd.api.types.is_numeric_dtype(series):
            types["numerical"].append(column)
        elif pd.api.types.is_datetime64_any_dtype(series):
            types["date"].append(column)
        else:
            types["categorical"].append(column)
    return types


# ---------------------------------------------------------------------------
# The main entry point
# ---------------------------------------------------------------------------

def load_dataset(path, original_filename="dataset.csv"):
    """
    Read a CSV file and return a dataset dictionary:

        {
            "df": the Pandas DataFrame,
            "filename": the name the user uploaded,
            "types": {"numerical": [...], "categorical": [...], ...},
            "currencies": {"Revenue": "£", ...},
            "warnings": ["...messages for the user..."],
        }
    """
    text = read_text(path)
    delimiter = detect_delimiter(text)
    df = parse_csv_text(text, delimiter)
    df, messages = tidy_table(df)

    currencies = convert_numeric_text(df)
    convert_date_columns(df)
    types = detect_column_types(df)

    if not types["numerical"]:
        messages.append(
            "No numerical columns were found, so number-based statistics and "
            "charts are limited. Counts and categories are still available."
        )

    return {
        "df": df,
        "filename": original_filename,
        "types": types,
        "currencies": currencies,
        "warnings": messages,
    }
