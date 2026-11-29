"""
Dataset analysis: summaries, statistics, quality checks and observations.

Every number produced here is calculated from the uploaded data with
Pandas. Nothing is hardcoded, and observations are only written when the
data supports them.
"""


from backend.formatting import format_number, format_percent, plural, to_python

# A column is flagged as having "a lot" of missing values above this share.
HIGH_MISSING_SHARE = 0.3

# Correlations at least this strong are mentioned in the observations.
STRONG_CORRELATION = 0.7

# Words that help us pick a sensible "main" numerical column for observations.
MONEY_WORDS = ["revenue", "sales", "income", "profit", "amount", "total", "price", "cost", "value"]

# Names used when describing aggregations in sentences.
AGGREGATION_LABELS = {
    "sum": "total",
    "mean": "average",
    "median": "median",
    "count": "number of records",
    "min": "lowest",
    "max": "highest",
}


# ---------------------------------------------------------------------------
# Dataset summary and column information
# ---------------------------------------------------------------------------

def build_summary(df, types):
    """The headline numbers shown on the summary cards."""
    return {
        "rows": int(len(df)),
        "columns": int(df.shape[1]),
        "missing": int(df.isna().sum().sum()),
        "duplicates": int(df.duplicated().sum()),
        "numerical": len(types["numerical"]),
        "categorical": len(types["categorical"]),
        "date": len(types["date"]),
        "identifier": len(types["identifier"]),
    }


def column_type_of(column, types):
    """Return 'numerical', 'categorical', 'date' or 'identifier' for a column."""
    for type_name, columns in types.items():
        if column in columns:
            return type_name
    return "categorical"


def describe_columns(df, types):
    """One row of information for every column (type, missing, unique values)."""
    details = []
    for column in df.columns:
        series = df[column]
        non_missing = series.dropna()
        details.append({
            "name": column,
            "type": column_type_of(column, types),
            "dtype": str(series.dtype),
            "missing": int(series.isna().sum()),
            "unique": int(non_missing.nunique()),
            "example": to_python(non_missing.iloc[0]) if not non_missing.empty else None,
        })
    return details


# ---------------------------------------------------------------------------
# Numerical and categorical statistics
# ---------------------------------------------------------------------------

def count_outliers(series):
    """
    Count unusual values using the common "IQR rule": a value is unusual if
    it is far below the lower quartile or far above the upper quartile.
    """
    values = series.dropna()
    if len(values) < 4:
        return 0
    lower_quartile = values.quantile(0.25)
    upper_quartile = values.quantile(0.75)
    spread = upper_quartile - lower_quartile
    if spread == 0:
        return 0
    low_limit = lower_quartile - 1.5 * spread
    high_limit = upper_quartile + 1.5 * spread
    return int(((values < low_limit) | (values > high_limit)).sum())


def numerical_stats(series, currency=None):
    """Average, median, minimum, maximum, total, standard deviation and range."""
    values = series.dropna()
    if values.empty:
        return None

    stats = {
        "mean": values.mean(),
        "median": values.median(),
        "min": values.min(),
        "max": values.max(),
        "sum": values.sum(),
        "std": values.std() if len(values) > 1 else 0.0,
        "range": values.max() - values.min(),
    }
    result = {name: to_python(value) for name, value in stats.items()}
    result["formatted"] = {name: format_number(value, currency) for name, value in result.items()}
    result["count"] = int(values.count())
    result["missing"] = int(series.isna().sum())
    result["outliers"] = count_outliers(values)
    return result


def categorical_stats(series, top_n=5):
    """Most/least common values, number of unique values and top frequencies."""
    values = series.dropna().astype(str)
    if values.empty:
        return None

    counts = values.value_counts()
    total = int(counts.sum())
    top_values = [
        {"value": value, "count": int(count), "percent": format_percent(count, total)}
        for value, count in counts.head(top_n).items()
    ]
    return {
        "unique": int(counts.size),
        "all_unique": bool(counts.size == total),
        "most_common": counts.index[0],
        "most_common_count": int(counts.iloc[0]),
        "least_common": counts.index[-1],
        "least_common_count": int(counts.iloc[-1]),
        "top_values": top_values,
        "count": total,
    }


def date_stats(series):
    """The earliest and latest date in a date column."""
    values = series.dropna()
    if values.empty:
        return None
    return {"first": to_python(values.min()), "last": to_python(values.max())}


# ---------------------------------------------------------------------------
# Data quality
# ---------------------------------------------------------------------------

def quality_report(df, numerical_details):
    """Missing values per column, mostly-empty columns, constant columns and outliers."""
    rows = len(df)
    missing_by_column = [
        {"column": column, "missing": int(count), "percent": format_percent(count, rows)}
        for column, count in df.isna().sum().items()
        if count > 0
    ]
    missing_by_column.sort(key=lambda item: item["missing"], reverse=True)

    high_missing = [
        item["column"] for item in missing_by_column
        if item["missing"] / rows > HIGH_MISSING_SHARE
    ]
    constant_columns = [
        column for column in df.columns
        if df[column].dropna().nunique() == 1 and rows > 1
    ]
    outlier_columns = [
        {"column": column, "outliers": stats["outliers"]}
        for column, stats in numerical_details.items()
        if stats and stats["outliers"] > 0
    ]
    return {
        "missing_by_column": missing_by_column,
        "high_missing": high_missing,
        "constant_columns": constant_columns,
        "outlier_columns": outlier_columns,
    }


# ---------------------------------------------------------------------------
# Correlations and grouping
# ---------------------------------------------------------------------------

def correlation_between(df, first, second):
    """Pearson correlation between two numerical columns (None if not possible)."""
    pair = df[[first, second]].dropna()
    if len(pair) < 3 or pair[first].nunique() < 2 or pair[second].nunique() < 2:
        return None
    return float(pair[first].corr(pair[second]))


def find_correlations(df, numerical_columns):
    """All pairs of numerical columns with their correlation, strongest first."""
    pairs = []
    for index, first in enumerate(numerical_columns):
        for second in numerical_columns[index + 1:]:
            value = correlation_between(df, first, second)
            if value is not None:
                pairs.append({"first": first, "second": second, "r": round(value, 3)})
    pairs.sort(key=lambda pair: abs(pair["r"]), reverse=True)
    return pairs


def describe_correlation(r):
    """Turn a correlation coefficient into words."""
    strength = abs(r)
    if strength < 0.1:
        return "no meaningful"
    if strength < 0.3:
        label = "weak"
    elif strength < 0.5:
        label = "moderate"
    else:
        label = "strong"
    direction = "positive" if r > 0 else "negative"
    return f"{label} {direction}"


def choose_date_frequency(series):
    """Group by day, month or year depending on how long the dates span."""
    values = series.dropna()
    if values.empty:
        return "M"
    span_days = (values.max() - values.min()).days
    if span_days <= 62:
        return "D"
    if span_days <= 365 * 4:
        return "M"
    return "Y"


def period_label(period, frequency):
    """Readable labels for time periods, e.g. 'Jan 2024'."""
    start = period.start_time
    if frequency == "D":
        return start.strftime("%d %b %Y")
    if frequency == "W":
        return "w/c " + start.strftime("%d %b %Y")
    if frequency == "Y":
        return start.strftime("%Y")
    return start.strftime("%b %Y")


def group_and_aggregate(df, group_column, value_column, aggregation, date_frequency=None):
    """
    Group rows by one column and combine another column within each group.

    Examples:
        group_and_aggregate(df, "Region", "Revenue", "sum")   -> total Revenue per Region
        group_and_aggregate(df, "Date", "Revenue", "sum", "M") -> total Revenue per month

    aggregation is one of: sum, mean, median, count, min, max.
    Categories are returned largest first; time periods in date order.
    """
    data = df.dropna(subset=[group_column])

    if date_frequency:
        keys = data[group_column].dt.to_period(date_frequency)
    else:
        keys = data[group_column].astype(str)

    if aggregation == "count" or value_column is None:
        result = data.groupby(keys).size()
    else:
        result = data.groupby(keys)[value_column].agg(aggregation).dropna()

    if date_frequency:
        result = result.sort_index()
        result.index = [period_label(period, date_frequency) for period in result.index]
    else:
        # "stable" keeps tied groups in alphabetical order, so results never jump around.
        result = result.sort_values(ascending=False, kind="stable")
    return result


# ---------------------------------------------------------------------------
# Automatic observations
# ---------------------------------------------------------------------------

def pick_main_numerical_column(numerical_columns):
    """Prefer a money-like column (Revenue, Sales...) for headline observations."""
    for word in MONEY_WORDS:
        for column in numerical_columns:
            if word in column.lower():
                return column
    return numerical_columns[0] if numerical_columns else None


def pick_main_categorical_column(df, categorical_columns):
    """Pick a category column that is good for grouping (2 to 30 different values)."""
    for column in categorical_columns:
        if 2 <= df[column].nunique() <= 30:
            return column
    return None


def quality_observations(summary, quality):
    """Sentences about missing values and duplicates."""
    sentences = []
    if summary["missing"] == 0:
        sentences.append("There are no missing values in the dataset.")
    else:
        worst = quality["missing_by_column"][0]
        sentences.append(
            f"There are {plural(summary['missing'], 'missing value')} in the dataset. "
            f"The column with the most is {worst['column']} ({worst['missing']:,}, {worst['percent']} of rows)."
        )
    if summary["duplicates"] == 0:
        sentences.append("There are no duplicate rows.")
    else:
        sentences.append(f"There are {plural(summary['duplicates'], 'duplicate row')}.")
    return sentences


def numerical_observations(numerical_details, currencies, limit=3):
    """Sentences about the average and highest value of the first few numerical columns."""
    sentences = []
    for column, stats in list(numerical_details.items())[:limit]:
        if not stats:
            continue
        currency = currencies.get(column)
        sentences.append(f"The average {column} is {format_number(stats['mean'], currency)}.")
        sentences.append(
            f"The highest recorded {column} is {format_number(stats['max'], currency)} "
            f"and the lowest is {format_number(stats['min'], currency)}."
        )
    return sentences


def categorical_observations(categorical_details, limit=3):
    """Sentences about the most common value of the first few categorical columns."""
    sentences = []
    for column, stats in list(categorical_details.items())[:limit]:
        if not stats or stats["all_unique"]:
            continue
        sentences.append(
            f"The most common {column} is {stats['most_common']} "
            f"({plural(stats['most_common_count'], 'record')})."
        )
    return sentences


def group_observation(df, category_column, value_column, currencies):
    """A sentence such as 'North has the highest total Revenue (£12,400).'"""
    totals = group_and_aggregate(df, category_column, value_column, "sum")
    if len(totals) < 2:
        return None
    currency = currencies.get(value_column)
    return (
        f"{totals.index[0]} has the highest total {value_column} "
        f"({format_number(totals.iloc[0], currency)}) of all {category_column} values, "
        f"and {totals.index[-1]} has the lowest ({format_number(totals.iloc[-1], currency)})."
    )


def trend_observation(df, date_column, value_column, currencies):
    """A sentence comparing the first and last time period."""
    frequency = choose_date_frequency(df[date_column])
    totals = group_and_aggregate(df, date_column, value_column, "sum", frequency)
    if len(totals) < 3:
        return None
    currency = currencies.get(value_column)
    return (
        f"Total {value_column} was {format_number(totals.iloc[0], currency)} in {totals.index[0]} "
        f"and {format_number(totals.iloc[-1], currency)} in {totals.index[-1]}."
    )


def generate_observations(dataset, summary, details):
    """Build a list of short, factual statements about the dataset."""
    df = dataset["df"]
    types = dataset["types"]
    currencies = dataset["currencies"]

    sentences = [
        f"The dataset contains {plural(summary['rows'], 'row')} and {plural(summary['columns'], 'column')}."
    ]
    sentences += quality_observations(summary, details["quality"])
    sentences += numerical_observations(details["numerical"], currencies)
    sentences += categorical_observations(details["categorical"])

    main_number = pick_main_numerical_column(types["numerical"])
    main_category = pick_main_categorical_column(df, types["categorical"])
    if main_number and main_category:
        sentence = group_observation(df, main_category, main_number, currencies)
        if sentence:
            sentences.append(sentence)
    if main_number and types["date"]:
        sentence = trend_observation(df, types["date"][0], main_number, currencies)
        if sentence:
            sentences.append(sentence)

    for pair in details["correlations"][:2]:
        if abs(pair["r"]) >= STRONG_CORRELATION:
            sentences.append(
                f"{pair['first']} and {pair['second']} have a {describe_correlation(pair['r'])} "
                f"correlation (r = {pair['r']:.2f})."
            )
    return sentences


# ---------------------------------------------------------------------------
# Everything together
# ---------------------------------------------------------------------------

def analyse_dataset(dataset):
    """Run every analysis and return one JSON-friendly dictionary for the dashboard."""
    df = dataset["df"]
    types = dataset["types"]
    currencies = dataset["currencies"]

    summary = build_summary(df, types)
    numerical = {column: numerical_stats(df[column], currencies.get(column)) for column in types["numerical"]}
    categorical = {column: categorical_stats(df[column]) for column in types["categorical"]}
    dates = {column: date_stats(df[column]) for column in types["date"]}

    details = {
        "numerical": numerical,
        "categorical": categorical,
        "dates": dates,
        "quality": quality_report(df, numerical),
        "correlations": find_correlations(df, types["numerical"]),
    }

    return {
        "filename": dataset["filename"],
        "summary": summary,
        "columns": describe_columns(df, types),
        "types": types,
        "currencies": currencies,
        "warnings": dataset["warnings"],
        "observations": generate_observations(dataset, summary, details),
        **details,
    }
