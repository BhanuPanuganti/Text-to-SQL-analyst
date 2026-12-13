"""Fetch the Olist CSVs from Kaggle and build the database where there is none yet.

The dataset is public, so Kaggle serves it without an account. Its licence is CC BY-NC-SA
4.0: credit Olist, no commercial use. That is also why the data isn't in this repository.
"""

from __future__ import annotations

import logging
import shutil
import tempfile
import zipfile
from pathlib import Path

import httpx

from sql_analyst.db.build import TABLES, BuildError, TableSpec, build_database

DATASET_URL = "https://www.kaggle.com/api/v1/datasets/download/olistbr/brazilian-ecommerce"
log = logging.getLogger(__name__)


class DownloadError(BuildError):
    """The dataset couldn't be fetched, or wasn't what we expected."""


def download_csvs(raw_dir: Path, http: httpx.Client | None = None) -> None:
    """Put the CSVs the database needs into ``raw_dir`` (45 MB zipped)."""
    raw_dir.mkdir(parents=True, exist_ok=True)
    http = http or httpx.Client(follow_redirects=True, timeout=60)
    with tempfile.TemporaryFile() as archive:
        try:
            with http.stream("GET", DATASET_URL) as resp:
                resp.raise_for_status()
                for chunk in resp.iter_bytes():
                    archive.write(chunk)
        except httpx.HTTPError as exc:
            raise DownloadError(f"Couldn't download the Olist data from Kaggle: {exc}") from exc
        try:
            with zipfile.ZipFile(archive) as zf:
                for spec in TABLES:  # only known names, so nothing else lands on disk
                    with zf.open(spec.csv_file) as src, (raw_dir / spec.csv_file).open("wb") as out:
                        shutil.copyfileobj(src, out)
        except (zipfile.BadZipFile, KeyError) as exc:
            raise DownloadError(f"Kaggle didn't return the expected files: {exc}") from exc


def ensure_database(
    db_path: Path, http: httpx.Client | None = None, tables: tuple[TableSpec, ...] = TABLES
) -> bool:
    """Download and build ``db_path`` unless it exists. Returns whether it was built."""
    if db_path.exists():
        return False
    with tempfile.TemporaryDirectory() as tmp:
        download_csvs(Path(tmp), http)
        report = build_database(Path(tmp), db_path, tables)
    for warning in report.warnings:
        log.warning("%s", warning)
    return True
