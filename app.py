
import os
import re
import uuid
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from flask import Flask, jsonify, render_template, request, session
from werkzeug.utils import secure_filename


# --------------------------------------------------
# FLASK SETUP
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent
UPLOAD_DIR = BASE_DIR / "uploads"
UPLOAD_DIR.mkdir(exist_ok=True)

MAX_UPLOAD_MB = 10
MAX_UPLOAD_BYTES = MAX_UPLOAD_MB * 1024 * 1024
FILE_LIFETIME_SECONDS = 3 * 60 * 60

app = Flask(
    __name__,
    template_folder="frontend",
    static_folder="frontend",
    static_url_path="/static"
)

app.secret_key = os.environ.get("SECRET_KEY") or os.urandom(32)
app.config["MAX_CONTENT_LENGTH"] = MAX_UPLOAD_BYTES
app.config["UPLOAD_FOLDER"] = str(UPLOAD_DIR)

ALLOWED_EXTENSIONS = {"csv"}


# --------------------------------------------------
# FILE AND DATASET HELPERS
# --------------------------------------------------

def allowed_file(filename):
    return (
        bool(filename)
        and "." in filename
        and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS
    )


def clean_old_uploads():
    """Delete uploaded files that have been stored for more than three hours."""
    current_time = time.time()

    for file_path in UPLOAD_DIR.iterdir():
        if not file_path.is_file():
            continue

        try:
            if current_time - file_path.stat().st_mtime > FILE_LIFETIME_SECONDS:
                file_path.unlink(missing_ok=True)
        except OSError:
            pass


def get_current_dataframe():
    """Load the dataset belonging to the current browser session."""
    filename = session.get("dataset_file")

    if not filename:
        return None

    # Only allow a filename, never a path supplied by the browser.
    if Path(filename).name != filename:
        session.pop("dataset_file", None)
        return None

    file_path = UPLOAD_DIR / filename

    if not file_path.exists():
        session.pop("dataset_file", None)
        session.pop("original_filename", None)
        return None

    try:
        return read_csv_file(file_path)
    except Exception:
        session.pop("dataset_file", None)
        session.pop("original_filename", None)
        return None


def read_csv_file(file_path):
    """Read CSV files using common encodings."""
    encodings = ["utf-8-sig", "utf-8", "cp1252", "latin-1"]

    last_error = None

    for encoding in encodings:
        try:
            df = pd.read_csv(file_path, encoding=encoding)
            break
        except UnicodeDecodeError as error:
            last_error = error
    else:
        raise ValueError("The CSV file could not be read. Please check its encoding.") from last_error

    if df.empty:
        raise ValueError("This CSV file does not contain any data rows.")

    if len(df.columns) == 0:
        raise ValueError("No columns were found in this CSV file.")

    if len(df.columns) > 200:
        raise ValueError("This dataset has too many columns. The maximum supported is 200.")

    if len(df) > 250000:
        raise ValueError("This dataset has too many rows. The maximum supported is 250,000.")

    # Make duplicate column names unique.
    original_columns = [str(column).strip() or f"Column {i + 1}" for i, column in enumerate(df.columns)]
    seen = {}
    unique_columns = []

    for column in original_columns:
        count = seen.get(column, 0)
        seen[column] = count + 1
        unique_columns.append(column if count == 0 else f"{column}_{count + 1}")

    df.columns = unique_columns

    # Treat whitespace-only strings as missing values.
    df = df.replace(r"^\s*$", np.nan, regex=True)

    return df


def save_dataset(df, original_filename):
    """Store a dataset under a random server-side filename."""
    random_filename = f"{uuid.uuid4().hex}.csv"
    file_path = UPLOAD_DIR / random_filename

    df.to_csv(file_path, index=False)

    session["dataset_file"] = random_filename
    session["original_filename"] = secure_filename(original_filename) or "dataset.csv"

    return session["original_filename"]


def json_safe(value):
    """Convert Pandas and NumPy values into JSON-compatible values."""
    if value is None:
        return None

    if isinstance(value, (np.integer,)):
        return int(value)

    if isinstance(value, (np.floating,)):
        value = float(value)

    if isinstance(value, float):
        return value if np.isfinite(value) else None

    if isinstance(value, (np.bool_, bool)):
        return bool(value)

    if pd.isna(value):
        return None

    if isinstance(value, (pd.Timestamp, datetime)):
        return value.isoformat()

    return value


def display_value(value):
    if value is None or pd.isna(value):
        return None

    if isinstance(value, (pd.Timestamp, datetime)):
        return value.strftime("%Y-%m-%d")

    if isinstance(value, (np.integer,)):
        return int(value)

    if isinstance(value, (np.floating, float)):
        number = float(value)
        return int(number) if number.is_integer() else round(number, 4)

    return str(value)


# --------------------------------------------------
# COLUMN DETECTION
# --------------------------------------------------

def detect_column_types(df):
    numerical = []
    categorical = []
    dates = []
    identifiers = []

    for column in df.columns:
        series = df[column]
        non_missing = series.dropna()

        if len(non_missing) == 0:
            categorical.append(column)
            continue

        name = str(column).lower()

        # Detect identifier columns before numerical columns.
        is_identifier_name = bool(
            re.search(r"(^id$|_id$|id_|identifier|postcode|postal code|zip code)", name)
        )

        if is_identifier_name:
            identifiers.append(column)
            continue

        if pd.api.types.is_datetime64_any_dtype(series):
            dates.append(column)
            continue

        # Try recognising dates stored as text.
        if not pd.api.types.is_numeric_dtype(series) and len(non_missing) >= 2:
            if any(word in name for word in ["date", "time", "month"]):
                parsed_dates = pd.to_datetime(non_missing, errors="coerce")
                if parsed_dates.notna().mean() >= 0.75:
                    dates.append(column)
                    continue

        # Try converting numeric-looking text into numbers.
        if pd.api.types.is_numeric_dtype(series):
            numeric_series = pd.to_numeric(series, errors="coerce")
        else:
            cleaned = series.astype(str).str.replace(",", "", regex=False)
            numeric_series = pd.to_numeric(cleaned, errors="coerce")

        numeric_share = numeric_series.notna().sum() / max(len(non_missing), 1)

        if numeric_share >= 0.85 and numeric_series.notna().sum() > 0:
            df[column] = numeric_series
            numerical.append(column)
            continue

        categorical.append(column)

    return {
        "numerical": numerical,
        "categorical": categorical,
        "date": dates,
        "identifier": identifiers
    }


def detect_currency(column, series):
    """Recognise common currency symbols found in column names or values."""
    text = str(column).lower()

    if "£" in text or "gbp" in text or "sterling" in text:
        return "£"

    if "$" in text or "usd" in text or "dollar" in text:
        return "$"

    if "€" in text or "eur" in text or "euro" in text:
        return "€"

    sample = series.dropna().astype(str).head(30).tolist()

    for value in sample:
        if "£" in value:
            return "£"
        if "€" in value:
            return "€"
        if "$" in value:
            return "$"

    return None


def format_stat(value, currency=None):
    if value is None or pd.isna(value):
        return "—"

    number = float(value)

    if number.is_integer():
        formatted = f"{int(number):,}"
    else:
        formatted = f"{number:,.2f}"

    return f"{currency or ''}{formatted}"


# --------------------------------------------------
# STATISTICS AND ANALYSIS
# --------------------------------------------------

def calculate_numerical_statistics(df, numerical_columns):
    results = {}
    currencies = {}

    for column in numerical_columns:
        series = pd.to_numeric(df[column], errors="coerce").dropna()

        if series.empty:
            continue

        q1 = series.quantile(0.25)
        q3 = series.quantile(0.75)
        iqr = q3 - q1

        lower_bound = q1 - 1.5 * iqr
        upper_bound = q3 + 1.5 * iqr

        outliers = int(((series < lower_bound) | (series > upper_bound)).sum())

        currency = detect_currency(column, df[column])
        currencies[column] = currency

        mean = float(series.mean())
        median = float(series.median())
        minimum = float(series.min())
        maximum = float(series.max())
        total = float(series.sum())
        std = float(series.std()) if len(series) > 1 else 0.0
        value_range = maximum - minimum

        results[column] = {
            "mean": json_safe(mean),
            "median": json_safe(median),
            "min": json_safe(minimum),
            "max": json_safe(maximum),
            "sum": json_safe(total),
            "std": json_safe(std),
            "range": json_safe(value_range),
            "outliers": outliers,
            "formatted": {
                "mean": format_stat(mean, currency),
                "median": format_stat(median, currency),
                "min": format_stat(minimum, currency),
                "max": format_stat(maximum, currency),
                "sum": format_stat(total, currency),
                "std": format_stat(std),
                "range": format_stat(value_range, currency)
            }
        }

    return results, currencies


def calculate_categorical_statistics(df, categorical_columns):
    results = {}

    for column in categorical_columns:
        series = df[column].dropna().astype(str)
        counts = series.value_counts()

        if counts.empty:
            continue

        top_values = []
        for value, count in counts.head(5).items():
            percentage = (count / len(series)) * 100

            top_values.append({
                "value": str(value),
                "count": int(count),
                "percent": f"{percentage:.1f}%"
            })

        results[column] = {
            "unique": int(series.nunique()),
            "all_unique": bool(series.nunique() == len(series)),
            "most_common": str(counts.index[0]),
            "most_common_count": int(counts.iloc[0]),
            "least_common": str(counts.index[-1]),
            "least_common_count": int(counts.iloc[-1]),
            "top_values": top_values
        }

    return results


def generate_column_information(df, types):
    columns = []

    for column in df.columns:
        series = df[column]
        non_missing = series.dropna()

        if column in types["numerical"]:
            column_type = "numerical"
        elif column in types["date"]:
            column_type = "date"
        elif column in types["identifier"]:
            column_type = "identifier"
        else:
            column_type = "categorical"

        example = display_value(non_missing.iloc[0]) if not non_missing.empty else None

        columns.append({
            "name": str(column),
            "type": column_type,
            "missing": int(series.isna().sum()),
            "unique": int(series.nunique(dropna=True)),
            "example": example
        })

    return columns


def generate_quality_information(df, numerical_columns):
    missing_by_column = []

    for column in df.columns:
        missing = int(df[column].isna().sum())

        if missing:
            missing_by_column.append({
                "column": str(column),
                "missing": missing
            })

    missing_by_column.sort(key=lambda item: item["missing"], reverse=True)

    high_missing = [
        str(column)
        for column in df.columns
        if len(df) > 0 and df[column].isna().mean() > 0.30
    ]

    constant_columns = [
        str(column)
        for column in df.columns
        if df[column].nunique(dropna=False) <= 1
    ]

    outlier_columns = []

    for column in numerical_columns:
        series = df[column].dropna()

        if len(series) < 4:
            continue

        q1 = series.quantile(0.25)
        q3 = series.quantile(0.75)
        iqr = q3 - q1

        if iqr == 0:
            outliers = int((series != series.median()).sum())
        else:
            outliers = int(((series < q1 - 1.5 * iqr) | (series > q3 + 1.5 * iqr)).sum())

        if outliers:
            outlier_columns.append({
                "column": str(column),
                "outliers": outliers
            })

    return {
        "missing_by_column": missing_by_column,
        "high_missing": high_missing,
        "constant_columns": constant_columns,
        "outlier_columns": outlier_columns
    }


def generate_observations(df, numerical, categorical, statistics, categorical_stats):
    observations = []

    if len(df) > 0:
        observations.append(
            f"Your dataset contains {len(df):,} records across {len(df.columns):,} columns."
        )

    if numerical:
        largest_average = max(
            numerical,
            key=lambda column: statistics[column]["mean"]
        )

        observations.append(
            f"{largest_average} has the highest average value "
            f"({statistics[largest_average]['formatted']['mean']})."
        )

        largest_range = max(
            numerical,
            key=lambda column: statistics[column]["range"]
        )

        observations.append(
            f"{largest_range} has the widest numerical range: "
            f"{statistics[largest_range]['formatted']['range']}."
        )

    for column in categorical:
        stats = categorical_stats.get(column)

        if stats and not stats["all_unique"]:
            observations.append(
                f"The most common value in {column} is "
                f"{stats['most_common']}, appearing {stats['most_common_count']:,} times."
            )
            break

    duplicate_count = int(df.duplicated().sum())

    if duplicate_count:
        observations.append(
            f"{duplicate_count:,} duplicate rows were found."
        )

    missing_count = int(df.isna().sum().sum())

    if missing_count:
        observations.append(
            f"There are {missing_count:,} missing cells across the dataset."
        )
    else:
        observations.append("All cells in the dataset contain a value.")

    return observations[:8]


def generate_suggestions(df, numerical, categorical):
    suggestions = []

    if numerical:
        column = numerical[0]
        suggestions.extend([
            f"What is the average {column}?",
            f"What is the highest {column}?",
            f"What is the lowest {column}?"
        ])

    if categorical:
        column = categorical[0]
        suggestions.append(f"What is the most common {column}?")

    suggestions.append("How many rows are in the dataset?")
    return suggestions[:5]


def analyse_dataframe(df, filename):
    types = detect_column_types(df)

    numerical = types["numerical"]
    categorical = types["categorical"]
    dates = types["date"]
    identifiers = types["identifier"]

    missing = int(df.isna().sum().sum())
    duplicates = int(df.duplicated().sum())

    numerical_stats, currencies = calculate_numerical_statistics(df, numerical)
    categorical_stats = calculate_categorical_statistics(df, categorical)
    quality = generate_quality_information(df, numerical)

    summary = {
        "rows": int(len(df)),
        "columns": int(len(df.columns)),
        "missing": missing,
        "duplicates": duplicates,
        "numerical": len(numerical),
        "categorical": len(categorical),
        "date": len(dates),
        "identifier": len(identifiers)
    }

    warnings = []

    if missing:
        warnings.append(
            f"This dataset contains {missing:,} missing values. Check the data quality section."
        )

    if duplicates:
        warnings.append(
            f"{duplicates:,} duplicate rows were found. Consider whether they should be included in calculations."
        )

    if len(df.columns) == 1:
        warnings.append("This dataset contains only one column, so some charts and comparisons may be limited.")

    if not numerical:
        warnings.append("No numerical columns were detected. Numerical statistics will not be available.")

    observations = generate_observations(
        df, numerical, categorical, numerical_stats, categorical_stats
    )

    return {
        "filename": filename,
        "summary": summary,
        "warnings": warnings,
        "columns": generate_column_information(df, types),
        "observations": observations,
        "quality": quality,
        "types": types,
        "numerical": numerical_stats,
        "categorical": categorical_stats,
        "suggestions": generate_suggestions(df, numerical, categorical),
        "currencies": currencies
    }


# --------------------------------------------------
# API: UPLOAD AND SAMPLE DATA
# --------------------------------------------------

@app.route("/")
def index():
    return render_template("index.html", max_upload_mb=MAX_UPLOAD_MB)


@app.route("/api/upload", methods=["POST"])
def upload_dataset():
    clean_old_uploads()

    uploaded_file = request.files.get("file")

    if not uploaded_file or uploaded_file.filename == "":
        return jsonify({"error": "Please choose a CSV file to upload."}), 400

    if not allowed_file(uploaded_file.filename):
        return jsonify({"error": "Only CSV files (.csv) are supported."}), 400

    try:
        # Read into memory first so invalid files are not saved.
        df = pd.read_csv(uploaded_file, encoding="utf-8-sig")

        if df.empty:
            return jsonify({"error": "This CSV file does not contain any data rows."}), 400

        if len(df.columns) > 200:
            return jsonify({"error": "This dataset has too many columns. The maximum supported is 200."}), 400

        if len(df) > 250000:
            return jsonify({"error": "This dataset has too many rows. The maximum supported is 250,000."}), 400

        df.columns = [
            str(column).strip() or f"Column {i + 1}"
            for i, column in enumerate(df.columns)
        ]
        df = df.replace(r"^\s*$", np.nan, regex=True)

        original_name = secure_filename(uploaded_file.filename) or "dataset.csv"
        filename = save_dataset(df, original_name)

        analysis = analyse_dataframe(df, filename)
        return jsonify(analysis)

    except UnicodeDecodeError:
        try:
            uploaded_file.stream.seek(0)
            df = pd.read_csv(uploaded_file, encoding="cp1252")
            df = df.replace(r"^\s*$", np.nan, regex=True)

            if df.empty:
                return jsonify({"error": "This CSV file does not contain any data rows."}), 400

            original_name = secure_filename(uploaded_file.filename) or "dataset.csv"
            filename = save_dataset(df, original_name)

            return jsonify(analyse_dataframe(df, filename))

        except Exception:
            return jsonify({"error": "The CSV file could not be read. Please check that it is a valid CSV."}), 400

    except pd.errors.EmptyDataError:
        return jsonify({"error": "The CSV file is empty."}), 400

    except pd.errors.ParserError:
        return jsonify({"error": "The CSV file has an invalid format. Please check its rows and columns."}), 400

    except Exception as error:
        app.logger.exception("Dataset upload failed")
        return jsonify({"error": f"Could not analyse this file: {str(error)}"}), 400


@app.route("/api/sample", methods=["POST"])
def load_sample():
    clean_old_uploads()

    sample = pd.DataFrame({
        "Order ID": range(1001, 1021),
        "Date": pd.date_range("2026-01-01", periods=20, freq="D"),
        "Region": [
            "North", "South", "East", "West", "North",
            "South", "East", "West", "North", "South",
            "East", "West", "North", "South", "East",
            "West", "North", "South", "East", "West"
        ],
        "Product": [
            "Laptop", "Phone", "Tablet", "Laptop", "Phone",
            "Tablet", "Laptop", "Phone", "Tablet", "Laptop",
            "Phone", "Tablet", "Laptop", "Phone", "Tablet",
            "Laptop", "Phone", "Tablet", "Laptop", "Phone"
        ],
        "Sales": [
            1250, 850, 420, 1400, 920,
            510, 1320, 780, 460, 1550,
            990, 390, 1180, 870, 540,
            1490, 910, 480, 1380, 1020
        ],
        "Quantity": [
            2, 3, 1, 2, 4, 2, 3, 2, 1, 3,
            4, 1, 2, 3, 2, 3, 2, 1, 4, 2
        ],
        "Customer Rating": [
            4.5, 4.2, 3.9, 4.8, 4.1,
            3.8, 4.6, 4.0, 4.3, 4.7,
            4.2, 3.7, 4.5, 4.1, 4.0,
            4.8, 4.4, 3.9, 4.6, 4.3
        ]
    })

    filename = save_dataset(sample, "sample_sales_data.csv")
    return jsonify(analyse_dataframe(sample, filename))


# --------------------------------------------------
# API: REMOVE DATASET
# --------------------------------------------------

@app.route("/api/reset", methods=["POST"])
def reset_dataset():
    filename = session.pop("dataset_file", None)
    session.pop("original_filename", None)

    if filename and Path(filename).name == filename:
        try:
            (UPLOAD_DIR / filename).unlink(missing_ok=True)
        except OSError:
            pass

    return jsonify({"success": True})


# --------------------------------------------------
# API: SEARCH, SORT AND PAGINATE ROWS
# --------------------------------------------------

@app.route("/api/rows", methods=["GET"])
def get_rows():
    df = get_current_dataframe()

    if df is None:
        return jsonify({"error": "Please upload a dataset first."}), 400

    try:
        page = max(1, int(request.args.get("page", 1)))
        page_size = int(request.args.get("page_size", 25))
        page_size = min(max(page_size, 1), 100)

        search = request.args.get("search", "").strip()
        sort_column = request.args.get("sort")
        direction = request.args.get("direction", "asc").lower()

        if direction not in ["asc", "desc"]:
            direction = "asc"

        filtered = df.copy()

        if search:
            mask = filtered.astype(str).apply(
                lambda column: column.str.contains(
                    re.escape(search), case=False, na=False
                )
            ).any(axis=1)

            filtered = filtered[mask]

        total_rows = len(df)
        total_matches = len(filtered)

        if sort_column:
            if sort_column not in filtered.columns:
                return jsonify({"error": "The selected sort column does not exist."}), 400

            filtered = filtered.sort_values(
                by=sort_column,
                ascending=(direction == "asc"),
                na_position="last",
                kind="stable"
            )

        total_pages = max(1, (total_matches + page_size - 1) // page_size)
        page = min(page, total_pages)

        start = (page - 1) * page_size
        end = min(start + page_size, total_matches)

        selected = filtered.iloc[start:end]

        rows = [
            [json_safe(value) for value in row]
            for row in selected.itertuples(index=False, name=None)
        ]

        return jsonify({
            "page": page,
            "rows": rows,
            "columns": [str(column) for column in df.columns],
            "first_row_number": start + 1 if total_matches else 0,
            "last_row_number": end,
            "total_matches": total_matches,
            "total_rows": total_rows,
            "total_pages": total_pages
        })

    except ValueError:
        return jsonify({"error": "Invalid table page or page size."}), 400
    except Exception:
        app.logger.exception("Table request failed")
        return jsonify({"error": "Could not load the data table."}), 500


# --------------------------------------------------
# API: CHARTS
# --------------------------------------------------

@app.route("/api/chart", methods=["GET"])
def get_chart():
    df = get_current_dataframe()

    if df is None:
        return jsonify({"error": "Please upload a dataset first."}), 400

    types = detect_column_types(df)

    value_column = request.args.get("value", "")
    group_column = request.args.get("group", "")
    aggregation = request.args.get("aggregation", "sum")
    chart_type = request.args.get("chart_type", "bar")

    if chart_type not in ["bar", "line", "pie"]:
        return jsonify({"error": "Unsupported chart type."}), 400

    if aggregation not in ["sum", "mean", "median", "count", "min", "max"]:
        return jsonify({"error": "Unsupported chart calculation."}), 400

    numerical = types["numerical"]
    currency = None

    if group_column and group_column not in df.columns:
        return jsonify({"error": "The selected group column does not exist."}), 400

    if aggregation != "count":
        if value_column not in numerical:
            return jsonify({"error": "Please select a numerical column."}), 400
        currency = detect_currency(value_column, df[value_column])

    if group_column:
        if aggregation == "count":
            grouped = df.groupby(group_column, dropna=False).size()
        else:
            grouped_data = df.groupby(group_column, dropna=False)[value_column]

            if aggregation == "sum":
                grouped = grouped_data.sum()
            elif aggregation == "mean":
                grouped = grouped_data.mean()
            elif aggregation == "median":
                grouped = grouped_data.median()
            elif aggregation == "min":
                grouped = grouped_data.min()
            else:
                grouped = grouped_data.max()

        grouped = grouped.dropna()
        grouped = grouped.sort_values(ascending=False)

        if len(grouped) > 100:
            grouped = grouped.head(100)

        labels = [
            str(display_value(label) if display_value(label) is not None else "Missing")
            for label in grouped.index
        ]
        values = [float(value) for value in grouped.values]

        if group_column in types["date"]:
            chart_type = "line" if chart_type == "line" else chart_type

        title = (
            f"{aggregation.title()} of {value_column} by {group_column}"
            if aggregation != "count"
            else f"Number of records by {group_column}"
        )

        note = f"Grouped by {group_column}. Showing up to 100 groups."

        headers = [group_column, aggregation.title() if aggregation != "count" else "Records"]
        rows = [
            [label, format_stat(value, currency)]
            for label, value in zip(labels, values)
        ]

        if values:
            highest_index = int(np.argmax(values))
            sentence = (
                f"{labels[highest_index]} has the highest "
                f"{aggregation if aggregation != 'count' else 'record count'}: "
                f"{format_stat(values[highest_index], currency)}."
            )
        else:
            sentence = "There are no values available to display."

        summary = {
            "sentence": sentence,
            "headers": headers,
            "rows": rows
        }

    else:
        if aggregation == "count":
            labels = [str(i + 1) for i in range(len(df))]
            values = [1] * len(df)
            title = "Number of records"
            note = "Each bar represents one record."
        else:
            series = df[value_column].dropna()

            if len(series) > 100:
                series = series.head(100)

            labels = [str(index + 1) for index in range(len(series))]
            values = [float(value) for value in series.tolist()]
            title = f"{value_column} by record"
            note = "Showing individual recorded values."

        summary = None

    if chart_type == "pie" and len(values) > 12:
        return jsonify({"error": "Pie charts work best with 12 or fewer groups. Choose a bar or line chart instead."}), 400

    return jsonify({
        "title": title,
        "note": note,
        "chart_type": chart_type,
        "labels": labels,
        "values": values,
        "y_label": value_column if aggregation != "count" else "Records",
        "x_label": group_column or "Record",
        "currency": currency,
        "summary": summary
    })


# --------------------------------------------------
# QUESTION ASSISTANT HELPERS
# --------------------------------------------------

def find_column_in_question(question, df):
    question_lower = question.lower()

    # Prefer the longest column name if names overlap.
    columns = sorted(df.columns, key=lambda item: len(str(item)), reverse=True)

    for column in columns:
        name = str(column).lower()

        if name in question_lower:
            return column

        # Also recognise a simple plural form.
        if name.endswith("s") and name[:-1] in question_lower:
            return column

        if not name.endswith("s") and name + "s" in question_lower:
            return column

    # Common synonyms.
    synonyms = {
        "revenue": ["sales", "income", "turnover"],
        "sales": ["revenue", "income", "turnover"],
        "profit": ["earnings"],
        "price": ["cost", "amount"],
        "quantity": ["units", "volume"],
        "region": ["area", "location"],
        "customer": ["client"],
        "date": ["day", "time"]
    }

    for column in columns:
        name = str(column).lower()

        for keyword, alternatives in synonyms.items():
            if name == keyword and any(word in question_lower for word in alternatives):
                return column

    return None


def make_answer(answer, details=None, understood=True, explanation=None,
                suggestions=None, chart=None, table=None):
    return {
        "understood": understood,
        "answer": answer,
        "details": details or [],
        "suggestions": suggestions or [],
        "chart": chart,
        "table": table,
        "explanation": explanation
    }


def answer_data_question(df, question):
    question_lower = question.lower().strip()
    types = detect_column_types(df)
    numerical = types["numerical"]
    categorical = types["categorical"]

    column = find_column_in_question(question_lower, df)

    # Row and column counts.
    if any(word in question_lower for word in ["how many rows", "number of rows", "row count", "records", "how many records"]):
        return make_answer(
            f"Your dataset contains {len(df):,} rows.",
            [f"Each row represents one record.", f"There are {len(df.columns):,} columns."],
            explanation="Counted the number of rows in the dataset."
        )

    if any(word in question_lower for word in ["how many columns", "number of columns", "column count"]):
        return make_answer(
            f"Your dataset contains {len(df.columns):,} columns.",
            [", ".join(str(item) for item in df.columns)],
            explanation="Counted the columns in the dataset."
        )

    if any(word in question_lower for word in ["missing", "empty", "null", "blank"]):
        missing = int(df.isna().sum().sum())

        if column:
            missing = int(df[column].isna().sum())
            return make_answer(
                f"{column} contains {missing:,} missing value(s).",
                [f"Total rows: {len(df):,}.", f"Complete values: {df[column].notna().sum():,}."],
                explanation=f"Counted empty cells in the {column} column."
            )

        return make_answer(
            f"There are {missing:,} missing values across the dataset.",
            [
                f"Rows: {len(df):,}.",
                f"Columns: {len(df.columns):,}."
            ],
            explanation="Counted all empty cells in the dataset."
        )

    # Duplicate rows.
    if "duplicate" in question_lower or "repeated rows" in question_lower:
        count = int(df.duplicated().sum())
        return make_answer(
            f"There are {count:,} duplicate rows.",
            ["Duplicate rows have the same values in every column."],
            explanation="Used Pandas to identify repeated rows."
        )

    # List available columns.
    if any(word in question_lower for word in ["what columns", "which columns", "column names", "list columns"]):
        return make_answer(
            "Your dataset contains these columns:",
            [str(item) for item in df.columns],
            explanation="Read the column headings from your CSV file."
        )

    # Numerical calculations.
    if column and column in numerical:
        series = df[column].dropna()

        if series.empty:
            return make_answer(f"There are no numerical values available in {column}.")

        currency = detect_currency(column, df[column])

        if any(word in question_lower for word in ["average", "mean"]):
            value = float(series.mean())
            return make_answer(
                f"The average {column} is {format_stat(value, currency)}.",
                [f"Values included: {len(series):,}.", f"Missing values ignored: {df[column].isna().sum():,}."],
                explanation=f"Added the valid values in {column} and divided by their count."
            )

        if any(word in question_lower for word in ["median", "middle value"]):
            value = float(series.median())
            return make_answer(
                f"The median {column} is {format_stat(value, currency)}.",
                [f"Values included: {len(series):,}."],
                explanation=f"Found the middle value of the sorted {column} values."
            )

        if any(word in question_lower for word in ["total", "sum", "altogether"]):
            value = float(series.sum())
            return make_answer(
                f"The total {column} is {format_stat(value, currency)}.",
                [f"Values included: {len(series):,}."],
                explanation=f"Added all valid values in {column}."
            )

        if any(word in question_lower for word in ["highest", "maximum", "largest", "max"]):
            index = series.idxmax()
            value = float(series.loc[index])
            return make_answer(
                f"The highest {column} is {format_stat(value, currency)}.",
                [f"Record: {index + 1}."] if isinstance(index, (int, np.integer)) else [],
                explanation=f"Compared the valid values in {column} and selected the largest."
            )

        if any(word in question_lower for word in ["lowest", "minimum", "smallest", "minimum", "min"]):
            index = series.idxmin()
            value = float(series.loc[index])
            return make_answer(
                f"The lowest {column} is {format_stat(value, currency)}.",
                [f"Record: {index + 1}."] if isinstance(index, (int, np.integer)) else [],
                explanation=f"Compared the valid values in {column} and selected the smallest."
            )

        if any(word in question_lower for word in ["count", "how many", "number of"]):
            return make_answer(
                f"There are {len(series):,} recorded numerical values in {column}.",
                [f"Missing values: {df[column].isna().sum():,}."],
                explanation=f"Counted the non-empty values in {column}."
            )

    # Categorical calculations.
    if column and column in categorical:
        series = df[column].dropna().astype(str)
        counts = series.value_counts()

        if counts.empty:
            return make_answer(f"There are no recorded values in {column}.")

        if any(word in question_lower for word in ["most common", "popular", "highest", "top", "largest", "maximum"]):
            value = str(counts.index[0])
            count = int(counts.iloc[0])

            return make_answer(
                f"The most common {column} is {value}, appearing {count:,} times.",
                [f"Distinct values: {series.nunique():,}.", f"Non-empty records: {len(series):,}."],
                explanation=f"Counted each distinct value in {column} and selected the most frequent."
            )

        if any(word in question_lower for word in ["least common", "least popular", "lowest", "smallest", "minimum"]):
            value = str(counts.index[-1])
            count = int(counts.iloc[-1])

            return make_answer(
                f"The least common {column} is {value}, appearing {count:,} times.",
                explanation=f"Counted each distinct value in {column} and selected the least frequent."
            )

        if any(word in question_lower for word in ["unique", "different values", "distinct"]):
            return make_answer(
                f"{column} contains {series.nunique():,} unique values.",
                [f"Non-empty records: {len(series):,}."],
                explanation=f"Counted the distinct values in {column}."
            )

    # Questions that mention a column but not a recognised calculation.
    if column:
        return make_answer(
            f"I found the column '{column}', but I couldn't identify the calculation you want.",
            ["Try asking for its average, total, median, highest or lowest value."],
            understood=False,
            suggestions=[
                f"What is the average {column}?",
                f"What is the highest {column}?",
                f"What is the lowest {column}?"
            ]
        )

    # General help.
    return make_answer(
        "I couldn't understand that question yet.",
        [
            "Try asking about averages, totals, highest or lowest values, medians, missing values, or row counts.",
            "Use the exact column name from your dataset where possible."
        ],
        understood=False,
        suggestions=generate_suggestions(df, numerical, categorical)
    )


# --------------------------------------------------
# API: ASK DATALENS
# --------------------------------------------------

@app.route("/api/ask", methods=["POST"])
def ask_datalens():
    df = get_current_dataframe()

    if df is None:
        return jsonify({"error": "Please upload a dataset first."}), 400

    data = request.get_json(silent=True) or {}
    question = str(data.get("question", "")).strip()

    if not question:
        return jsonify({"error": "Please enter a question."}), 400

    if len(question) > 300:
        return jsonify({"error": "Your question is too long. Please use 300 characters or fewer."}), 400

    try:
        answer = answer_data_question(df, question)
        return jsonify(answer)
    except Exception:
        app.logger.exception("Question assistant failed")
        return jsonify({"error": "I couldn't calculate an answer for that question."}), 500


# --------------------------------------------------
# ERROR HANDLERS
# --------------------------------------------------

@app.errorhandler(413)
def file_too_large(error):
    return jsonify({
        "error": f"This file is too large. The maximum upload size is {MAX_UPLOAD_MB} MB."
    }), 413


@app.errorhandler(404)
def not_found(error):
    if request.path.startswith("/api/"):
        return jsonify({"error": "This DataLens endpoint could not be found."}), 404
    return error


@app.errorhandler(500)
def server_error(error):
    app.logger.exception("Unexpected server error")
    if request.path.startswith("/api/"):
        return jsonify({"error": "An unexpected server error occurred. Please try again."}), 500
    return "An unexpected server error occurred.", 500


# --------------------------------------------------
# RUN APPLICATION
# --------------------------------------------------

if __name__ == "__main__":
    clean_old_uploads()
    app.run(debug=True, port=5550)
