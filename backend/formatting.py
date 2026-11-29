"""
Helpers for presenting values to users.

Pandas and NumPy use their own number types (for example numpy.int64) and
use NaN for missing values. Neither can be sent directly as JSON, so the
functions here convert them into plain Python values and readable text.
"""

import math

import numpy as np
import pandas as pd


def is_missing(value):
    """Return True if a value is missing (None, NaN or NaT)."""
    if value is None:
        return True
    try:
        return bool(pd.isna(value))
    except (TypeError, ValueError):
        # pd.isna() on a list or array returns many values, not one.
        return False


def to_python(value):
    """Convert one NumPy/Pandas value into a plain Python value for JSON."""
    if is_missing(value):
        return None
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating, float)):
        number = float(value)
        return None if math.isinf(number) else number
    if isinstance(value, (np.bool_,)):
        return bool(value)
    if isinstance(value, pd.Timestamp):
        return format_date(value)
    return value


def format_date(timestamp):
    """Show a date as 2024-01-31, adding the time only when there is one."""
    if timestamp.hour == 0 and timestamp.minute == 0 and timestamp.second == 0:
        return timestamp.strftime("%Y-%m-%d")
    return timestamp.strftime("%Y-%m-%d %H:%M")


def format_number(value, currency=None):
    """
    Turn a number into readable text.

    Whole numbers get thousands separators (12,400).
    Other numbers are rounded to two decimal places (245.60).
    A currency symbol is only added when the original data used one.
    """
    if is_missing(value):
        return "—"

    number = float(value)
    if number.is_integer() and abs(number) < 1e15:
        text = f"{abs(number):,.0f}"
    else:
        text = f"{abs(number):,.2f}"

    sign = "-" if number < 0 else ""
    symbol = currency or ""
    return f"{sign}{symbol}{text}"


def format_percent(part, whole):
    """Return a percentage such as '12.5%' (or '0%' when whole is zero)."""
    if not whole:
        return "0%"
    percent = part / whole * 100
    if percent.is_integer():
        return f"{percent:.0f}%"
    return f"{percent:.1f}%"


def plural(count, word, plural_word=None):
    """Return '1 row' or '3 rows' depending on the count."""
    if count == 1:
        return f"{count:,} {word}"
    return f"{count:,} {plural_word or word + 's'}"


def first_upper(text):
    """Capitalise only the first letter: 'total Revenue' -> 'Total Revenue'.
    (Python's str.capitalize() would also lowercase 'Revenue'.)"""
    return text[:1].upper() + text[1:]


def first_lower(text):
    """Lowercase only the first letter: 'Total Revenue' -> 'total Revenue'."""
    return text[:1].lower() + text[1:]
