"""Tests for the Flask routes in app.py, including upload validation and security."""

import io
import os

from backend.storage import dataset_path, is_valid_dataset_id
from tests.conftest import SMALL_CSV


def upload(client, content, filename="data.csv"):
    data = {"file": (io.BytesIO(content.encode("utf-8") if isinstance(content, str) else content), filename)}
    return client.post("/api/upload", data=data, content_type="multipart/form-data")


def test_home_page_loads(client):
    response = client.get("/")
    assert response.status_code == 200
    assert b"Understand your data." in response.data


def test_valid_upload_returns_analysis(client):
    response = upload(client, SMALL_CSV, "my sales.csv")
    assert response.status_code == 200
    data = response.get_json()
    assert data["filename"] == "my_sales.csv"
    assert data["summary"]["rows"] == 8
    assert data["observations"]
    assert data["suggestions"]


def test_upload_without_file(client):
    response = client.post("/api/upload", data={}, content_type="multipart/form-data")
    assert response.status_code == 400
    assert "choose a CSV file" in response.get_json()["error"]


def test_upload_wrong_extension(client):
    response = upload(client, "a,b\n1,2", "data.xlsx")
    assert response.status_code == 400
    assert "Only CSV files" in response.get_json()["error"]


def test_upload_empty_file(client):
    response = upload(client, "", "empty.csv")
    assert response.status_code == 400
    assert "empty" in response.get_json()["error"]


def test_upload_too_large(client):
    big_content = b"a,b\n" + b"1,2\n" * (3 * 1024 * 1024)   # about 12 MB
    response = upload(client, big_content, "big.csv")
    assert response.status_code == 413
    assert "too large" in response.get_json()["error"]


def test_failed_upload_is_not_kept(client, tmp_path):
    upload(client, "", "empty.csv")
    folder = tmp_path / "uploads"
    assert not folder.exists() or os.listdir(folder) == []


def test_errors_do_not_reveal_python_details(client):
    response = upload(client, "a,b\n1,2\n3,4,5,6\n", "bad.csv")
    message = response.get_json()["error"]
    assert "Traceback" not in message and "pandas" not in message.lower()


def test_rows_chart_and_ask_after_upload(client):
    upload(client, SMALL_CSV)

    rows = client.get("/api/rows?page=1&page_size=10&search=north&sort=Revenue&direction=desc").get_json()
    assert rows["total_matches"] == 3

    chart = client.get("/api/chart?value=Revenue&group=Region&aggregation=sum&chart_type=bar").get_json()
    assert chart["values"][0] == 550

    answer = client.post("/api/ask", json={"question": "What is the average Revenue?"}).get_json()
    assert "£162.50" in answer["answer"]


def test_invalid_chart_returns_friendly_error(client):
    upload(client, SMALL_CSV)
    response = client.get("/api/chart?value=Revenue&group=Region&aggregation=mean&chart_type=pie")
    assert response.status_code == 400
    assert "Pie charts" in response.get_json()["error"]


def test_api_needs_a_dataset_first(client):
    assert client.get("/api/rows").status_code == 404
    assert client.post("/api/ask", json={"question": "How many rows?"}).status_code == 404


def test_sample_dataset_loads(client):
    response = client.post("/api/sample")
    assert response.status_code == 200
    assert response.get_json()["filename"] == "sales.csv"


def test_reset_deletes_the_upload(client, tmp_path):
    upload(client, SMALL_CSV)
    assert len(os.listdir(tmp_path / "uploads")) == 1
    client.post("/api/reset")
    assert os.listdir(tmp_path / "uploads") == []
    assert client.get("/api/rows").status_code == 404


def test_uploads_are_stored_under_random_names(client, tmp_path):
    upload(client, SMALL_CSV, "../../evil.csv")
    stored = os.listdir(tmp_path / "uploads")
    assert len(stored) == 1
    assert is_valid_dataset_id(stored[0][:-4])


def test_dataset_ids_block_path_traversal():
    assert not is_valid_dataset_id("../../app")
    assert not is_valid_dataset_id("ABC")
    try:
        dataset_path("/tmp", "../../etc/passwd")
        assert False, "should have raised"
    except ValueError:
        pass


def test_uploads_are_not_publicly_reachable(client, tmp_path):
    upload(client, SMALL_CSV)
    stored = os.listdir(tmp_path / "uploads")[0]
    assert client.get(f"/uploads/{stored}").status_code == 404
    assert client.get(f"/static/../uploads/{stored}").status_code == 404
