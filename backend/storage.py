"""
Saving uploaded files safely and finding them again later.

Security notes:
  * Every upload is stored under a random name (a UUID), never the name the
    user chose, so users cannot overwrite files or guess other people's files.
  * Dataset IDs are checked against a strict pattern before they are used to
    build a file path. This prevents "path traversal" tricks such as
    "../../app.py".
  * The uploads folder is outside the public static folder, so files can
    never be downloaded through a URL.
  * Old uploads are deleted automatically after a few hours.
"""

import os
import re
import shutil
import time
import uuid

from werkzeug.utils import secure_filename

from backend.data_loader import load_dataset

# Uploaded files older than this are deleted the next time someone uploads.
MAX_FILE_AGE_SECONDS = 6 * 60 * 60  # 6 hours

# How many parsed datasets to keep in memory so we don't re-read the CSV
# file for every table page, chart or question.
MAX_CACHED_DATASETS = 5

DATASET_ID_PATTERN = re.compile(r"^[0-9a-f]{32}$")

_cache = {}  # {dataset_id: dataset dictionary}


def is_valid_dataset_id(dataset_id):
    """A dataset ID must be exactly 32 lowercase hexadecimal characters."""
    return isinstance(dataset_id, str) and DATASET_ID_PATTERN.match(dataset_id) is not None


def dataset_path(upload_folder, dataset_id):
    """Build the file path for a dataset ID (only after validating the ID)."""
    if not is_valid_dataset_id(dataset_id):
        raise ValueError("Invalid dataset ID")
    return os.path.join(upload_folder, f"{dataset_id}.csv")


def clean_display_name(filename):
    """Make the user's filename safe to show on screen and keep it short."""
    safe_name = secure_filename(filename or "") or "dataset.csv"
    return safe_name[:120]


def save_upload(file_storage, upload_folder):
    """Save an uploaded file under a random name and return its new ID."""
    os.makedirs(upload_folder, exist_ok=True)
    delete_old_uploads(upload_folder)

    dataset_id = uuid.uuid4().hex
    file_storage.save(dataset_path(upload_folder, dataset_id))
    return dataset_id


def save_copy(source_path, upload_folder):
    """Copy an existing file (e.g. the sample dataset) into uploads under a random name."""
    os.makedirs(upload_folder, exist_ok=True)
    delete_old_uploads(upload_folder)

    dataset_id = uuid.uuid4().hex
    shutil.copyfile(source_path, dataset_path(upload_folder, dataset_id))
    return dataset_id


def delete_upload(upload_folder, dataset_id):
    """Remove an uploaded file and forget it from the cache."""
    _cache.pop(dataset_id, None)
    try:
        os.remove(dataset_path(upload_folder, dataset_id))
    except (OSError, ValueError):
        pass


def delete_old_uploads(upload_folder):
    """Delete uploaded CSV files that are older than MAX_FILE_AGE_SECONDS."""
    now = time.time()
    for name in os.listdir(upload_folder):
        path = os.path.join(upload_folder, name)
        if name.endswith(".csv") and os.path.isfile(path):
            if now - os.path.getmtime(path) > MAX_FILE_AGE_SECONDS:
                _cache.pop(name[:-4], None)
                os.remove(path)


def remember_dataset(dataset_id, dataset):
    """Keep a parsed dataset in memory, forgetting the oldest one if full."""
    _cache[dataset_id] = dataset
    while len(_cache) > MAX_CACHED_DATASETS:
        oldest_id = next(iter(_cache))
        _cache.pop(oldest_id)


def get_dataset(upload_folder, dataset_id, filename):
    """
    Return the dataset for an ID, from memory if possible, otherwise by
    reading the stored file again. Returns None if it no longer exists.
    """
    if not is_valid_dataset_id(dataset_id):
        return None
    if dataset_id in _cache:
        return _cache[dataset_id]

    path = dataset_path(upload_folder, dataset_id)
    if not os.path.isfile(path):
        return None

    dataset = load_dataset(path, filename)
    remember_dataset(dataset_id, dataset)
    return dataset
