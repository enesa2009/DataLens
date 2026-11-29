"""
Ask DataLens - a rule-based question assistant.

This is NOT a generative AI model. It answers questions with a set of clear
rules, which means every answer is calculated from the real data and can be
checked. It works in four steps:

  1. Understand the question
       - tidy the text (lowercase, remove punctuation)
       - find column names mentioned in it ("revenue" -> the Revenue column),
         including simple plurals and a few sensible synonyms
       - find category values mentioned in it ("North" -> Region = North),
         which are used as filters
  2. Decide what kind of question it is (the "intent") using keywords,
     e.g. "average" -> mean, "correlated" -> correlation, "by" -> grouping
  3. Calculate the answer with Pandas
  4. Return a dictionary the frontend can display

Adding a real AI model later:
  answer_question() is the only function app.py calls. A future AI module
  could be tried first and fall back to this one, without changing the rest
  of the application. Datasets must never be sent to an external service
  without the user's explicit approval.
"""

import re

import numpy as np

from backend.analysis import (
    AGGREGATION_LABELS,
    categorical_stats,
    choose_date_frequency,
    correlation_between,
    describe_correlation,
    find_correlations,
    group_and_aggregate,
    pick_main_categorical_column,
    pick_main_numerical_column,
)
from backend.formatting import first_upper, format_number, format_percent, plural, to_python

MAX_QUESTION_LENGTH = 300
MAX_TABLE_ROWS = 20
MAX_SCATTER_POINTS = 500

# ---------------------------------------------------------------------------
# Vocabulary
# ---------------------------------------------------------------------------

# Synonyms are only used when a column whose name contains the key word
# exists, and the synonym itself is not a column name. Revenue is deliberately
# NOT treated as a synonym of profit: they mean different things.
SYNONYMS = {
    "revenue": ["sales", "income", "turnover", "takings"],
    "sales": ["revenue", "turnover", "takings"],
    "quantity": ["units", "qty", "volume"],
    "units": ["quantity", "qty", "volume"],
    "price": ["unit price", "prices"],
    "region": ["area", "territory", "location"],
    "category": ["type", "segment"],
    "product": ["item"],
    "customer": ["client", "buyer"],
    "salary": ["pay", "wage", "wages", "earnings"],
    "country": ["nation"],
    "city": ["town"],
}

# (calculation name, words that ask for it). The order matters: for example
# "standard deviation" must be recognised before the single word "deviation".
STAT_WORDS = [
    ("std", ["standard deviation", "std dev", "std", "stdev", "spread", "variation", "variability", "deviation"]),
    ("range", ["range"]),
    ("median", ["median", "middle value"]),
    ("mean", ["average", "mean", "avg", "typical"]),
    ("sum", ["total", "totals", "sum", "altogether", "in total"]),
    ("max", ["highest", "maximum", "max", "largest", "biggest", "greatest", "top", "most", "best", "peak", "higher"]),
    ("min", ["lowest", "minimum", "min", "smallest", "least", "fewest", "worst", "bottom", "lower"]),
]

STAT_LABELS = {
    "mean": "average",
    "median": "median",
    "sum": "total",
    "max": "highest",
    "min": "lowest",
    "std": "standard deviation",
    "range": "range",
    "count": "number of values",
}

def stat_phrase(stat, column):
    """'average Revenue', but 'standard deviation of Revenue'."""
    if stat in ("std", "range", "count"):
        return f"{STAT_LABELS[stat]} of {column}"
    return f"{STAT_LABELS[stat]} {column}"


COUNT_WORDS = ["how many", "count", "number of", "frequency"]
RECORD_WORDS = ["records", "record", "rows", "row", "entries", "entry", "orders", "transactions", "observations"]
GROUP_WORDS = ["by", "per", "each", "every", "between", "across", "compare", "comparison", "versus", "vs",
               "breakdown", "split", "which", "for all"]
HELP_WORDS = ["help", "what can i ask", "what can you do", "what questions", "how does this work", "examples"]
MISSING_WORDS = ["missing", "null", "nulls", "empty", "blank", "blanks", "nan", "incomplete"]
DUPLICATE_WORDS = ["duplicate", "duplicates", "duplicated", "repeated", "identical rows"]
COLUMN_WORDS = ["columns", "column", "fields", "field", "variables", "headers", "features"]
ROW_SIZE_WORDS = ["how big", "how large", "size of", "dataset size", "row count", "shape", "dimensions"]
UNIQUE_WORDS = ["different", "unique", "distinct", "types of", "kinds of"]
COMMON_WORDS = ["most common", "most frequent", "most frequently", "most often", "most popular", "appears most",
                "appear most", "mode", "most usual"]
RARE_WORDS = ["least common", "least frequent", "least often", "rarest", "least popular", "appears least"]
CORRELATION_WORDS = ["correlated", "correlation", "correlate", "correlates", "relationship", "related", "relate",
                     "relation", "associated", "association", "connection", "link between", "affect", "affects",
                     "impact"]
TREND_WORDS = ["trend", "trends", "over time", "increase", "increasing", "increased", "decrease", "decreasing",
               "decreased", "grow", "growing", "grown", "growth", "decline", "declining", "change", "changed",
               "changes", "changing", "rise", "rising", "fall", "falling", "time series", "timeline"]
FREQUENCY_WORDS = [
    ("D", ["daily", "day", "days"]),
    ("W", ["weekly", "week", "weeks"]),
    ("M", ["monthly", "month", "months"]),
    ("Q", ["quarterly", "quarter", "quarters"]),
    ("Y", ["yearly", "year", "years", "annual", "annually"]),
]
FREQUENCY_NAMES = {"D": "day", "W": "week", "M": "month", "Q": "quarter", "Y": "year"}


# ---------------------------------------------------------------------------
# Small text helpers
# ---------------------------------------------------------------------------

def normalise(text):
    """Lowercase, turn punctuation/underscores into spaces and tidy spacing."""
    text = re.sub(r"[\W_]+", " ", str(text).lower())
    return " ".join(text.split())


def phrase_pattern(phrase):
    """A regex that matches a phrase only as whole words."""
    return re.compile(rf"(?<!\w){re.escape(phrase)}(?!\w)")


def contains_any(text, phrases):
    """True if the text contains any of the phrases as whole words."""
    return any(phrase_pattern(phrase).search(text) for phrase in phrases)


def name_variants(name):
    """Different ways a column name may appear: 'category', 'categories', ..."""
    variants = {name, name.replace(" ", "")}
    if name.endswith("y"):
        variants.add(name[:-1] + "ies")
    if name.endswith("s"):
        variants.add(name[:-1])
    else:
        variants.update({name + "s", name + "es"})
    # Longest first, so 'categories' is tried before 'category'.
    return sorted(variants, key=len, reverse=True)


def mask(text, start, end):
    """Blank out part of the text so it is not matched twice."""
    return text[:start] + " " * (end - start) + text[end:]


def find_and_mask(text, phrases):
    """Find the first phrase in the text; return (position, end, new text) or None."""
    for phrase in phrases:
        match = phrase_pattern(phrase).search(text)
        if match:
            return match.start(), match.end(), mask(text, match.start(), match.end())
    return None


# ---------------------------------------------------------------------------
# Step 1: understanding the question
# ---------------------------------------------------------------------------

def find_columns(text, columns):
    """
    Find the columns mentioned in the question.

    Returns (matches, remaining_text, notes). Each match is
    (start, end, column). Matched words are blanked out of remaining_text so
    words inside column names (e.g. "Total" in "Total Sales") do not get
    mistaken for instructions.
    """
    matches, notes = [], []
    by_length = sorted(columns, key=lambda column: len(normalise(column)), reverse=True)

    # Pass 1: the column names themselves.
    for column in by_length:
        name = normalise(column)
        if len(name) < 2:
            continue
        found = find_and_mask(text, name_variants(name))
        if found:
            start, end, text = found
            matches.append((start, end, column))

    # Pass 2: sensible synonyms, e.g. "sales" for a "Revenue" column.
    matched_columns = {match[2] for match in matches}
    for column in by_length:
        if column in matched_columns:
            continue
        name_words = normalise(column).split()
        for key, synonyms in SYNONYMS.items():
            if key not in name_words:
                continue
            phrases = [variant for synonym in synonyms for variant in name_variants(synonym)]
            found = find_and_mask(text, phrases)
            if found:
                start, end, new_text = found
                word = text[start:end]
                text = new_text
                matches.append((start, end, column))
                matched_columns.add(column)
                notes.append(f"I took '{word}' to mean the {column} column.")
                break

    matches.sort()
    return matches, text, notes


def drop_describing_columns(matches, categorical_columns):
    """
    In phrases like "product category" the first word only describes the
    second. When two category columns appear right next to each other, keep
    only the second one.
    """
    kept = []
    for match in matches:
        if kept and kept[-1][2] in categorical_columns and match[2] in categorical_columns \
                and match[0] - kept[-1][1] <= 1:
            kept.pop()
        kept.append(match)
    return kept


def find_value_filters(text, df, categorical_columns):
    """
    Find category values mentioned in the question, e.g. "North" in
    "What is the total revenue in the North?". Returns ({column: [values]}, text).
    """
    candidates = []
    for column in categorical_columns:
        values = df[column].dropna().astype(str).unique()
        if len(values) > 200:
            continue
        for value in values:
            name = normalise(value)
            if len(name) >= 2 and not name.isdigit():
                candidates.append((name, column, value))

    filters = {}
    for name, column, value in sorted(candidates, key=lambda item: len(item[0]), reverse=True):
        found = find_and_mask(text, name_variants(name))
        if found:
            text = found[2]
            filters.setdefault(column, []).append(value)
    return filters, text


def understand_question(question, dataset):
    """Work out which columns, values and keywords a question contains."""
    df, types = dataset["df"], dataset["types"]
    text = " " + normalise(question) + " "

    matches, text, notes = find_columns(text, list(df.columns))
    matches = drop_describing_columns(matches, types["categorical"])
    mentioned = [match[2] for match in matches]
    filters, text = find_value_filters(text, df, types["categorical"])

    return {
        "text": text,
        "mentioned": mentioned,
        "numerical": [column for column in mentioned if column in types["numerical"]],
        "categorical": [column for column in mentioned if column in types["categorical"]],
        "date": [column for column in mentioned if column in types["date"]],
        "filters": filters,
        "notes": notes,
    }


def find_stats(text):
    """Which calculations does the question ask for? e.g. ['mean', 'max']."""
    return [name for name, words in STAT_WORDS if contains_any(text, words)]


# ---------------------------------------------------------------------------
# Building answers
# ---------------------------------------------------------------------------

def make_answer(answer, explanation="", details=None, table=None, chart=None,
                understood=True, suggestions=None):
    """
    The standard shape of every answer sent to the browser:
        answer      - the main sentence
        explanation - how the answer was calculated
        details     - extra sentences (notes, filters used, ...)
        table       - optional {"headers": [...], "rows": [[...], ...]}
        chart       - optional data for a small chart
        understood  - False when the question could not be answered
        suggestions - optional example questions the user can click
    """
    return {
        "answer": answer,
        "explanation": explanation,
        "details": details or [],
        "table": table,
        "chart": chart,
        "understood": understood,
        "suggestions": suggestions or [],
    }


def apply_filters(df, filters):
    """Keep only the rows matching the values found in the question."""
    descriptions = []
    for column, values in filters.items():
        df = df[df[column].astype(str).isin(values)]
        descriptions.append(f"{column} is {' or '.join(values)}")
    return df, " and ".join(descriptions)


def money(dataset, column, value):
    """Format a value using the column's currency symbol (if it has one)."""
    return format_number(value, dataset["currencies"].get(column))


def make_formatter(dataset, value, aggregation):
    """Return a function that formats results: plain counts, or values with currency."""
    def formatter(number):
        if aggregation == "count":
            return format_number(number)
        return money(dataset, value, number)
    return formatter


def rows_with_note(rows, total):
    """Limit table rows and say how many were left out."""
    detail = f"Showing the first {MAX_TABLE_ROWS} of {total} rows." if total > MAX_TABLE_ROWS else None
    return rows[:MAX_TABLE_ROWS], detail


def suggest_questions(dataset):
    """Example questions built from the columns of this particular dataset."""
    df, types = dataset["df"], dataset["types"]
    number = pick_main_numerical_column(types["numerical"])
    category = pick_main_categorical_column(df, types["categorical"])
    questions = ["How many rows are there?", "How many missing values are there?"]
    if number:
        questions.append(f"What is the average {number}?")
    if number and category:
        questions.append(f"Which {category} has the highest {number}?")
        questions.append(f"What is the total {number} for each {category}?")
    if category:
        questions.append(f"What is the most common {category}?")
    if number and types["date"]:
        questions.append(f"Is {number} increasing over time?")
    others = [column for column in types["numerical"] if column != number]
    if number and others:
        questions.append(f"Is {number} correlated with {others[0]}?")
    if not number:
        questions.append("What columns are available?")
    return questions[:8]


# ---------------------------------------------------------------------------
# Step 3: one handler per kind of question
# ---------------------------------------------------------------------------

def answer_help(dataset, parsed):
    return make_answer(
        "I can answer questions about this dataset using calculations on the real data. "
        "Try asking about counts, averages, totals, highest and lowest values, the most common "
        "categories, comparisons between groups, correlations and trends over time.",
        suggestions=suggest_questions(dataset),
        explanation="Ask DataLens is a rule-based assistant: it recognises column names and keywords "
                    "in your question, then calculates the answer with Pandas.",
    )


def answer_missing(dataset, parsed):
    df = dataset["df"]
    if parsed["mentioned"]:
        column = parsed["mentioned"][0]
        count = int(df[column].isna().sum())
        return make_answer(
            f"The {column} column has {plural(count, 'missing value')} "
            f"({format_percent(count, len(df))} of rows).",
            explanation="A value counts as missing when its cell is empty or holds a marker such as NA or NaN.",
        )

    total = int(df.isna().sum().sum())
    counts = df.isna().sum()
    rows = [[column, f"{int(count):,}", format_percent(count, len(df))] for column, count in counts.items() if count > 0]
    if total == 0:
        return make_answer("There are no missing values in this dataset. Every cell has a value.")
    return make_answer(
        f"There are {plural(total, 'missing value')} in the dataset, spread across "
        f"{plural(len(rows), 'column')}.",
        table={"headers": ["Column", "Missing", "Share of rows"], "rows": rows},
        explanation="A value counts as missing when its cell is empty or holds a marker such as NA or NaN.",
    )


def answer_duplicates(dataset, parsed):
    df = dataset["df"]
    duplicated = df.duplicated()
    count = int(duplicated.sum())
    explanation = "A duplicate row is identical to an earlier row in every column."
    if count == 0:
        return make_answer("There are no duplicate rows in this dataset.", explanation=explanation)
    row_numbers = [str(index + 1) for index in df.index[duplicated][:10]]
    return make_answer(
        f"Yes. There {'is' if count == 1 else 'are'} {plural(count, 'duplicate row')} "
        f"({format_percent(count, len(df))} of the dataset).",
        details=[f"Duplicate row numbers include: {', '.join(row_numbers)}."],
        explanation=explanation,
    )


def answer_columns(dataset, parsed):
    df, types = dataset["df"], dataset["types"]
    type_of = {column: type_name for type_name, columns in types.items() for column in columns}
    rows = [[column, type_of.get(column, "categorical").capitalize()] for column in df.columns]
    return make_answer(
        f"The dataset has {plural(df.shape[1], 'column')}: {', '.join(map(str, df.columns))}.",
        table={"headers": ["Column", "Type"], "rows": rows},
    )


def answer_row_count(dataset, parsed):
    df, where = apply_filters(dataset["df"], parsed["filters"])
    if where:
        return make_answer(
            f"There are {plural(len(df), 'row')} where {where}, out of {len(dataset['df']):,} in total.",
            explanation="I counted the rows that match the values mentioned in your question.",
        )
    return make_answer(f"The dataset has {plural(len(df), 'row')} and {plural(df.shape[1], 'column')}.")


def answer_unique(dataset, parsed):
    df, where = apply_filters(dataset["df"], parsed["filters"])
    column = (parsed["categorical"] or parsed["mentioned"])[0]
    values = df[column].dropna().astype(str)
    counts = values.value_counts()
    suffix = f" where {where}" if where else ""
    rows = [[value, f"{int(count):,}"] for value, count in counts.items()]
    rows, detail = rows_with_note(rows, len(counts))
    return make_answer(
        f"There are {plural(counts.size, 'different value')} in {column}{suffix}.",
        table={"headers": [column, "Records"], "rows": rows},
        details=[detail] if detail else None,
        explanation="Missing values are not counted as a separate value.",
    )


def answer_most_common(dataset, parsed, least=False):
    df, where = apply_filters(dataset["df"], parsed["filters"])
    columns = parsed["categorical"] or parsed["mentioned"] or dataset["types"]["categorical"]
    if not columns:
        return make_answer("This dataset has no category columns to count.", understood=False)
    column = columns[0]
    stats = categorical_stats(df[column])
    if not stats:
        return make_answer(f"{column} has no values to count.", understood=False)
    if stats["all_unique"]:
        return make_answer(f"Every value in {column} is different, so no value is more common than another.")

    value = stats["least_common"] if least else stats["most_common"]
    count = stats["least_common_count"] if least else stats["most_common_count"]
    word = "least" if least else "most"
    suffix = f" (where {where})" if where else ""
    rows = [[item["value"], f"{item['count']:,}", item["percent"]] for item in stats["top_values"]]
    return make_answer(
        f"The {word} common {column} is {value}, appearing in {plural(count, 'record')} "
        f"({format_percent(count, stats['count'])} of records with a value){suffix}.",
        table={"headers": [column, "Records", "Share"], "rows": rows},
        explanation=f"I counted how often each {column} value appears.",
        chart={"type": "bar", "labels": [item["value"] for item in stats["top_values"]],
               "values": [item["count"] for item in stats["top_values"]], "label": "Records"},
    )


def choose_group_aggregation(text, has_number):
    """Total by default; average, median, count etc. when the question says so."""
    stats = find_stats(text)
    for name in ("mean", "median", "sum"):
        if name in stats:
            return name
    if not has_number or contains_any(text, RECORD_WORDS):
        return "count"
    # "maximum revenue by region" means the max per group, but
    # "which region has the highest revenue" means the highest total.
    if not contains_any(text, ["which"]) and contains_any(text, ["by", "per", "each", "for every"]):
        for name in ("max", "min"):
            if name in stats:
                return name
    return "sum"


def choose_group_column(parsed):
    """Group by a mentioned category column, or by a column whose values were mentioned."""
    filtered_columns = set(parsed["filters"])
    candidates = [column for column in parsed["categorical"] if column not in filtered_columns]
    if candidates:
        return candidates[0]
    for column, values in parsed["filters"].items():
        if len(values) >= 2:
            return column
    return parsed["categorical"][0] if parsed["categorical"] else None


def answer_grouped(dataset, parsed):
    text = parsed["text"]
    group = choose_group_column(parsed)
    value = parsed["numerical"][0] if parsed["numerical"] else None
    notes = list(parsed["notes"])
    if value is None and not contains_any(text, COUNT_WORDS + RECORD_WORDS):
        # e.g. "Lowest-performing Product": use the main numerical column.
        value = pick_main_numerical_column(dataset["types"]["numerical"])
        if value:
            notes.append(f"You didn't name a value to compare, so I used {value}.")
    aggregation = choose_group_aggregation(text, value is not None)

    filters = {column: values for column, values in parsed["filters"].items()
               if not (column == group and len(values) < 2)}
    df, where = apply_filters(dataset["df"], filters)
    if df.empty:
        return make_answer(f"No rows match {where}.", understood=False)

    results = group_and_aggregate(df, group, None if aggregation == "count" else value, aggregation)
    if results.empty:
        return make_answer("There is no data to compare for those columns.", understood=False)

    measure = "number of records" if aggregation == "count" else f"{AGGREGATION_LABELS[aggregation]} {value}"
    fmt = make_formatter(dataset, value, aggregation)
    rows = [[label, fmt(number)] for label, number in results.items()]
    rows, detail = rows_with_note(rows, len(results))

    # Three ways to phrase the answer: "which is lowest", "which is highest",
    # or a comparison of every group.
    stats = find_stats(text)
    winner_value = None
    if aggregation in ("max", "min"):
        answer = (f"Here is the {measure} in each {group}. {results.idxmax()} has the largest "
                  f"({fmt(results.max())}) and {results.idxmin()} the smallest ({fmt(results.min())}).")
    elif "min" in stats and "max" not in stats:
        winner_value = results.min()
        answer = f"{results.idxmin()} has the lowest {measure}: {fmt(winner_value)}."
    elif "max" in stats or contains_any(text, ["which"]):
        winner_value = results.max()
        answer = f"{results.idxmax()} has the highest {measure}: {fmt(winner_value)}."
    else:
        answer = (f"Here is the {measure} for each {group}. {results.idxmax()} is highest "
                  f"({fmt(results.max())}) and {results.idxmin()} is lowest ({fmt(results.min())}).")

    # For totals and counts, also say what share of the whole the winning group has.
    total = results.sum()
    if winner_value is not None and aggregation in ("sum", "count") and total > 0 and (results >= 0).all():
        answer += f" That is {format_percent(winner_value, total)} of the overall total."

    details = notes + ([f"Only rows where {where} were included."] if where else []) + ([detail] if detail else [])
    shown = results.iloc[:MAX_TABLE_ROWS]
    return make_answer(
        answer,
        table={"headers": [group, first_upper(measure)], "rows": rows},
        details=details,
        explanation=f"I grouped the rows by {group} and calculated the {measure} in each group.",
        chart={"type": "bar", "labels": list(shown.index), "values": [float(n) for n in shown.values],
               "label": first_upper(measure), "currency": None if aggregation == "count" else dataset["currencies"].get(value)},
    )


def answer_correlation(dataset, parsed):
    df, numbers = dataset["df"], dataset["types"]["numerical"]
    mentioned = parsed["numerical"]
    if len(numbers) < 2:
        return make_answer("Correlation needs at least two numerical columns, and this dataset has fewer.",
                           understood=False)

    if len(mentioned) >= 2:
        first, second = mentioned[0], mentioned[1]
    else:
        pairs = find_correlations(df, numbers)
        if mentioned:
            pairs = [pair for pair in pairs if mentioned[0] in (pair["first"], pair["second"])]
        if not pairs:
            return make_answer("There is not enough data to calculate a correlation.", understood=False)
        first, second = pairs[0]["first"], pairs[0]["second"]

    r = correlation_between(df, first, second)
    if r is None:
        return make_answer(f"There is not enough data to compare {first} and {second}.", understood=False)

    strength = describe_correlation(r)
    if strength == "no meaningful":
        meaning = f"There is no clear straight-line relationship between {first} and {second}."
    elif r > 0:
        meaning = f"Higher {first} values tend to go with higher {second} values."
    else:
        meaning = f"Higher {first} values tend to go with lower {second} values."

    pair = df[[first, second]].dropna()
    sample = pair.iloc[::max(1, len(pair) // MAX_SCATTER_POINTS)]
    details = parsed["notes"] + ([] if len(mentioned) >= 2 else [f"I compared {first} with {second}, the strongest related pair I found."])
    return make_answer(
        f"{first} and {second} have a {strength} correlation (r = {r:.2f}). {meaning}",
        details=details,
        explanation=f"I used the Pearson correlation coefficient on {len(pair):,} rows where both values exist. "
                    "It ranges from -1 to +1. Correlation shows that values move together, "
                    "not that one causes the other.",
        chart={"type": "scatter", "points": [{"x": to_python(x), "y": to_python(y)} for x, y in sample.itertuples(index=False)],
               "x_label": first, "y_label": second},
    )


def choose_frequency(text, dates):
    """Day, week, month, quarter or year: from the question, otherwise automatic."""
    for frequency, words in FREQUENCY_WORDS:
        if contains_any(text, words):
            return frequency
    return choose_date_frequency(dates)


def describe_direction(values):
    """Fit a straight line through the values and describe its direction."""
    x = np.arange(len(values))
    slope = np.polyfit(x, values, 1)[0]
    average = np.mean(np.abs(values))
    relative_change = slope * (len(values) - 1) / average if average else 0
    if relative_change > 0.05:
        return "increasing"
    if relative_change < -0.05:
        return "decreasing"
    return "fairly stable"


def answer_trend(dataset, parsed):
    types = dataset["types"]
    if not types["date"]:
        return make_answer("This dataset has no date column, so I can't measure changes over time.",
                           suggestions=suggest_questions(dataset), understood=False)

    date_column = (parsed["date"] or types["date"])[0]
    text = parsed["text"]
    value = parsed["numerical"][0] if parsed["numerical"] else pick_main_numerical_column(types["numerical"])
    aggregation = "count" if value is None or (not parsed["numerical"] and contains_any(text, COUNT_WORDS)) else "sum"
    for name in ("mean", "median"):
        if name in find_stats(text):
            aggregation = name

    df, where = apply_filters(dataset["df"], parsed["filters"])
    frequency = choose_frequency(text, df[date_column])
    results = group_and_aggregate(df, date_column, None if aggregation == "count" else value, aggregation, frequency)
    if len(results) < 2:
        return make_answer("There are not enough different time periods to describe a trend.", understood=False)

    measure = "number of records" if aggregation == "count" else f"{AGGREGATION_LABELS[aggregation]} {value}"
    fmt = make_formatter(dataset, value, aggregation)
    direction = describe_direction(results.values.astype(float))
    first, last = results.iloc[0], results.iloc[-1]
    change = f" ({(last - first) / abs(first) * 100:+.1f}%)" if first else ""

    details = list(parsed["notes"])
    if not parsed["numerical"] and value:
        details.append(f"You didn't name a column, so I used {value}.")
    details.append(f"Highest {FREQUENCY_NAMES[frequency]}: {results.idxmax()} ({fmt(results.max())}).")
    details.append(f"Lowest {FREQUENCY_NAMES[frequency]}: {results.idxmin()} ({fmt(results.min())}).")
    if where:
        details.append(f"Only rows where {where} were included.")

    rows = [[label, fmt(number)] for label, number in results.items()]
    rows, detail = rows_with_note(rows, len(results))

    answer = (f"The overall trend in the {measure} per {FREQUENCY_NAMES[frequency]} is {direction}. It went from "
              f"{fmt(first)} in {results.index[0]} to {fmt(last)} in {results.index[-1]}{change}.")
    # "Which month had the highest revenue?" -> name that period first.
    stats = find_stats(text)
    if contains_any(text, ["which", "what", "when"]) and ("max" in stats or "min" in stats):
        best = results.idxmin() if "min" in stats and "max" not in stats else results.idxmax()
        word = "lowest" if best == results.idxmin() and "min" in stats else "highest"
        answer = f"{best} had the {word} {measure} ({fmt(results[best])}). " + answer

    return make_answer(
        answer,
        details=details + ([detail] if detail else []),
        table={"headers": [FREQUENCY_NAMES[frequency].capitalize(), first_upper(measure)], "rows": rows},
        explanation=f"I grouped the rows by {FREQUENCY_NAMES[frequency]} using {date_column}, calculated the "
                    f"{measure} for each, and fitted a straight trend line across {len(results)} periods.",
        chart={"type": "line", "labels": list(results.index), "values": [float(n) for n in results.values],
               "label": first_upper(measure), "currency": None if aggregation == "count" else dataset["currencies"].get(value)},
    )


def calculate_stat(series, stat):
    """Calculate one statistic for one column of numbers."""
    values = series.dropna()
    if values.empty:
        return None
    calculations = {
        "mean": values.mean, "median": values.median, "sum": values.sum,
        "max": values.max, "min": values.min,
        "std": lambda: values.std() if len(values) > 1 else 0.0,
        "range": lambda: values.max() - values.min(),
        "count": values.count,
    }
    return calculations[stat]()


def describe_record(df, row_index, dataset):
    """A short description of one row using its category/date columns."""
    columns = (dataset["types"]["categorical"] + dataset["types"]["date"])[:3]
    parts = [f"{column}: {to_python(df.at[row_index, column])}" for column in columns
             if to_python(df.at[row_index, column]) is not None]
    return f"It is in row {row_index + 1}" + (f" ({', '.join(parts)})." if parts else ".")


def answer_number_stats(dataset, parsed, stats):
    df, where = apply_filters(dataset["df"], parsed["filters"])
    if df.empty:
        return make_answer(f"No rows match {where}.", understood=False)
    columns = parsed["numerical"] or dataset["types"]["numerical"]
    if not columns:
        return make_answer("This dataset has no numerical columns to calculate with.", understood=False)

    suffix = f" where {where}" if where else ""
    if len(columns) == 1 and len(stats) == 1:
        column, stat = columns[0], stats[0]
        result = calculate_stat(df[column], stat)
        if result is None:
            return make_answer(f"{column} has no values to calculate with{suffix}.", understood=False)
        shown = format_number(result) if stat == "count" else money(dataset, column, result)
        values = df[column].dropna()
        details = list(parsed["notes"])
        if stat in ("max", "min"):
            details.append(describe_record(df, values.idxmax() if stat == "max" else values.idxmin(), dataset))
        missing = int(df[column].isna().sum())
        return make_answer(
            f"The {stat_phrase(stat, column)}{suffix} is {shown}.",
            details=details,
            explanation=f"Calculated from {plural(len(values), 'value')}"
                        + (f"; {plural(missing, 'missing value')} {'was' if missing == 1 else 'were'} ignored." if missing else "."),
        )

    rows = []
    for column in columns:
        for stat in stats:
            result = calculate_stat(df[column], stat)
            shown = format_number(result) if stat == "count" else money(dataset, column, result)
            rows.append([column, STAT_LABELS[stat].capitalize(), shown])
    intro = f"Here is a summary of {columns[0]}" if len(columns) == 1 else "Here are the results for each numerical column"
    return make_answer(
        f"{intro}{suffix}.",
        table={"headers": ["Column", "Calculation", "Result"], "rows": rows},
        details=parsed["notes"] + (["You didn't name a column, so I calculated it for every numerical column."]
                                   if not parsed["numerical"] else []),
        explanation="Missing values are ignored in each calculation.",
    )


def answer_column_summary(dataset, parsed):
    """When a column is mentioned without a clear calculation, describe it."""
    column = parsed["mentioned"][0]
    types = dataset["types"]
    if column in types["numerical"]:
        return answer_number_stats(dataset, {**parsed, "numerical": [column]}, ["mean", "median", "min", "max", "sum"])
    if column in types["date"]:
        values = dataset["df"][column].dropna()
        return make_answer(f"{column} runs from {to_python(values.min())} to {to_python(values.max())}, "
                           f"with {plural(values.nunique(), 'different date')}.")
    return answer_most_common(dataset, {**parsed, "categorical": [column]})


def answer_not_understood(dataset, parsed):
    return make_answer(
        "Sorry, I couldn't work out how to answer that from this dataset. "
        "Try naming a column and a calculation, such as one of these:",
        suggestions=suggest_questions(dataset),
        explanation="Ask DataLens recognises column names and keywords such as average, total, highest, "
                    "most common, by, correlated and over time.",
        understood=False,
    )


# ---------------------------------------------------------------------------
# Step 2: choosing the right handler
# ---------------------------------------------------------------------------

def answer_question(dataset, question):
    """
    Answer a plain-English question about a dataset.
    This is the only function the rest of the application needs to call.
    """
    question = (question or "").strip()
    if not question:
        return make_answer("Please type a question about your dataset.", understood=False)
    if len(question) > MAX_QUESTION_LENGTH:
        return make_answer(f"Please keep questions under {MAX_QUESTION_LENGTH} characters.", understood=False)

    parsed = understand_question(question, dataset)
    text = parsed["text"]
    stats = find_stats(text)
    has_group_column = bool(parsed["categorical"]) or any(len(v) >= 2 for v in parsed["filters"].values())
    asks_count = contains_any(text, COUNT_WORDS)

    if contains_any(text, HELP_WORDS):
        return answer_help(dataset, parsed)
    if contains_any(text, MISSING_WORDS):
        return answer_missing(dataset, parsed)
    if contains_any(text, DUPLICATE_WORDS):
        return answer_duplicates(dataset, parsed)
    if contains_any(text, COLUMN_WORDS) and not parsed["mentioned"]:
        return answer_columns(dataset, parsed)
    if contains_any(text, CORRELATION_WORDS):
        return answer_correlation(dataset, parsed)
    mentions_period = any(contains_any(text, words) for _, words in FREQUENCY_WORDS)
    if contains_any(text, TREND_WORDS) or (parsed["date"] and contains_any(text, GROUP_WORDS)) \
            or (mentions_period and contains_any(text, GROUP_WORDS + ["over", "when"])):
        return answer_trend(dataset, parsed)
    if parsed["categorical"] and contains_any(text, UNIQUE_WORDS):
        return answer_unique(dataset, parsed)
    if contains_any(text, RARE_WORDS):
        return answer_most_common(dataset, parsed, least=True)
    if contains_any(text, COMMON_WORDS):
        return answer_most_common(dataset, parsed)
    if has_group_column and (parsed["numerical"] or asks_count) and contains_any(text, GROUP_WORDS):
        return answer_grouped(dataset, parsed)
    if parsed["categorical"] and ("max" in stats or "min" in stats) and not parsed["numerical"] \
            and dataset["types"]["numerical"]:
        return answer_grouped(dataset, parsed)
    if parsed["categorical"] and asks_count and not parsed["numerical"]:
        return answer_unique(dataset, parsed)
    if asks_count and not parsed["numerical"] or contains_any(text, ROW_SIZE_WORDS):
        return answer_row_count(dataset, parsed)
    if stats or (asks_count and parsed["numerical"]):
        return answer_number_stats(dataset, parsed, stats or ["count"])
    if parsed["mentioned"]:
        return answer_column_summary(dataset, parsed)
    return answer_not_understood(dataset, parsed)
