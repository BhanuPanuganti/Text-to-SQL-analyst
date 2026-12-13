"""SQLite connections.

The agent only ever gets a read-only connection. This is the second line of defense
behind the SQL guard: even if a write statement slipped past the guard, SQLite itself
would refuse it.
"""

from __future__ import annotations

import sqlite3
from pathlib import Path

MAX_VALUE_BYTES = 50_000_000


def connect_readonly(db_path: Path) -> sqlite3.Connection:
    """Open ``db_path`` read-only.

    Two independent locks:
    * ``mode=ro`` in the URI: the file is opened without write access at the OS level.
    * ``PRAGMA query_only=ON``: SQLite rejects any statement that would change the DB
      (including on a temp schema), even if the first lock were bypassed.
    """
    db_path = Path(db_path)
    if not db_path.is_file():
        raise FileNotFoundError(
            f"Database not found: {db_path}. Build it with `python scripts/build_db.py`."
        )
    # as_uri() produces file:///C:/... on Windows and percent-encodes spaces.
    uri = f"{db_path.resolve().as_uri()}?mode=ro"
    conn = sqlite3.connect(uri, uri=True)
    conn.execute("PRAGMA query_only=ON")
    # Cap any single string/blob, so printf('%.*c', 1e9, 'x') can't allocate a gigabyte.
    # Connection.setlimit exists from Python 3.11; on 3.10 the guard's function
    # blocklist (randomblob, zeroblob) is the only protection (docs/decisions/0006).
    if hasattr(conn, "setlimit"):
        conn.setlimit(sqlite3.SQLITE_LIMIT_LENGTH, MAX_VALUE_BYTES)
    return conn
