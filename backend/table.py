"""
Searching, sorting and paging the interactive data table.

The browser asks for one page of rows at a time. Doing this on the server
keeps the page fast even for datasets with tens of thousands of rows.
"""

import pandas as pd

from backend.formatting import to_python

ALLOWED_PAGE_SIZES = [10, 25, 50, 100]
DEFAULT_PAGE_SIZE = 25


def search_rows(df, search_text):
    """Keep only rows where any cell contains the search text (ignoring case)."""
    search_text = (search_text or "").strip().lower()
    if not search_text:
        return df

    matches = pd.Series(False, index=df.index)
    for column in df.columns:
        as_text = df[column].astype("string").str.lower()
        matches |= as_text.str.contains(search_text, regex=False, na=False)
    return df[matches]


def sort_rows(df, sort_column, direction):
    """
    Sort by one column. Numbers and dates sort by value; text sorts
    alphabetically ignoring case. Missing values always go last.
    """
    if sort_column not in df.columns:
        return df

    ascending = direction != "desc"
    series = df[sort_column]
    if pd.api.types.is_numeric_dtype(series) or pd.api.types.is_datetime64_any_dtype(series):
        return df.sort_values(sort_column, ascending=ascending, na_position="last", kind="stable")

    return df.sort_values(
        sort_column,
        ascending=ascending,
        na_position="last",
        kind="stable",
        key=lambda column: column.astype("string").str.lower(),
    )


def get_table_page(df, page=1, page_size=DEFAULT_PAGE_SIZE, search="", sort_column=None, direction="asc"):
    """Return one page of rows plus the information needed for pagination."""
    if page_size not in ALLOWED_PAGE_SIZES:
        page_size = DEFAULT_PAGE_SIZE

    filtered = search_rows(df, search)
    if sort_column:
        filtered = sort_rows(filtered, sort_column, direction)

    total_matches = len(filtered)
    total_pages = max(1, -(-total_matches // page_size))  # round up
    page = min(max(1, page), total_pages)

    start = (page - 1) * page_size
    page_rows = filtered.iloc[start:start + page_size]

    rows = [[to_python(value) for value in row] for row in page_rows.itertuples(index=False)]
    return {
        "columns": list(df.columns),
        "rows": rows,
        "page": page,
        "page_size": page_size,
        "total_pages": total_pages,
        "total_matches": total_matches,
        "total_rows": len(df),
        "first_row_number": start + 1 if rows else 0,
        "last_row_number": start + len(rows),
    }
