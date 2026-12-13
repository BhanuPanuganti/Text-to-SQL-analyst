"""Fetching the dataset, with a fake Kaggle (no network)."""

from __future__ import annotations

import io
import re
import sqlite3
import zipfile
from pathlib import Path

import httpx
import pytest

from sql_analyst.config import PROJECT_ROOT
from sql_analyst.db.download import DATASET_URL, DownloadError, download_csvs, ensure_database
from tests.conftest import write_mini_csvs


def kaggle(body: bytes, status: int = 200) -> httpx.Client:
    def reply(request: httpx.Request) -> httpx.Response:
        assert str(request.url) == DATASET_URL
        return httpx.Response(status, content=body)

    return httpx.Client(transport=httpx.MockTransport(reply))


@pytest.fixture
def archive(tmp_path: Path) -> bytes:
    write_mini_csvs(tmp_path / "src")
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as zf:
        for path in (tmp_path / "src").iterdir():
            zf.write(path, path.name)
        zf.writestr("../evil.txt", "not one of ours")
    return buffer.getvalue()


def test_builds_the_database_once(tmp_path: Path, archive: bytes) -> None:
    db = tmp_path / "data" / "olist.db"
    assert ensure_database(db, kaggle(archive))
    conn = sqlite3.connect(db)
    assert conn.execute("SELECT COUNT(*) FROM orders").fetchone() == (3,)
    conn.close()
    assert not ensure_database(db, kaggle(b"", 500))  # already there: no second download


def test_only_known_files_are_written(tmp_path: Path, archive: bytes) -> None:
    download_csvs(tmp_path / "raw", kaggle(archive))
    assert len(list((tmp_path / "raw").iterdir())) == 9
    assert not (tmp_path / "evil.txt").exists()


@pytest.mark.parametrize(("body", "status"), [(b"", 503), (b"<html>login</html>", 200)])
def test_failed_downloads_leave_no_database(tmp_path: Path, body: bytes, status: int) -> None:
    with pytest.raises(DownloadError):
        ensure_database(tmp_path / "olist.db", kaggle(body, status))
    assert not (tmp_path / "olist.db").exists()


def test_requirements_txt_matches_pyproject() -> None:
    """The free host reads requirements.txt, so it must not fall behind."""
    text = (PROJECT_ROOT / "pyproject.toml").read_text("utf-8")
    wanted: set[str] = set()
    for name in ("dependencies", "app"):
        block = re.search(rf"^{name} = \[\n(.*?)^\]", text, re.M | re.S)
        assert block
        wanted |= set(re.findall(r'^\s*"([^"]+)"', block[1], re.M))
    lines = (PROJECT_ROOT / "requirements.txt").read_text("utf-8").splitlines()
    assert {x for x in lines if x and not x.startswith("#")} == wanted
