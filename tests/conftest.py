"""
Shared test set-up (pytest loads this file automatically).

It provides small, hand-made datasets so every expected number in the tests
can be checked by hand.
"""

import os
import sys

import pytest

# Make "import app" and "import backend..." work when running pytest from the project folder.
PROJECT_FOLDER = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_FOLDER)

from backend.data_loader import load_dataset  # noqa: E402

# 8 rows. Row 8 is an exact duplicate of row 7. One Region and one Units value are missing.
#   Revenue total = 100+200+150+50+300+260+120+120 = 1300 (average 162.50)
#   North revenue = 100+150+300 = 550, East = 260, South = 200+50 = 250
SMALL_CSV = """Order ID,Date,Region,Product,Units,Revenue,Profit
1,2024-01-05,North,Laptop,1,£100.00,£20.00
2,2024-01-20,South,Phone,2,£200.00,£50.00
3,2024-02-03,North,Phone,3,£150.00,£30.00
4,2024-02-14,South,Tablet,,£50.00,£5.00
5,2024-03-01,North,Laptop,5,£300.00,£80.00
6,2024-03-18,East,Laptop,4,£260.00,£60.00
7,2024-04-02,,Tablet,2,£120.00,£25.00
7,2024-04-02,,Tablet,2,£120.00,£25.00
"""


def write_csv(folder, name, text, encoding="utf-8"):
    """Write CSV text to a file and return its path."""
    path = os.path.join(folder, name)
    with open(path, "w", encoding=encoding, newline="") as file:
        file.write(text)
    return path


@pytest.fixture
def small_dataset(tmp_path):
    """The SMALL_CSV data loaded exactly as an upload would be."""
    path = write_csv(tmp_path, "small.csv", SMALL_CSV)
    return load_dataset(path, "small.csv")


@pytest.fixture
def client(tmp_path, monkeypatch):
    """A Flask test client that stores uploads in a temporary folder."""
    import app as datalens_app

    monkeypatch.setattr(datalens_app, "UPLOAD_FOLDER", str(tmp_path / "uploads"))
    datalens_app.app.config["TESTING"] = True
    with datalens_app.app.test_client() as test_client:
        yield test_client
