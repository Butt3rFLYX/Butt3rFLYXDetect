"""Export of the in-memory event history of the current session."""
from __future__ import annotations

import csv
import json
import os
import sqlite3
import tempfile
from pathlib import Path

from core.action_engine import EventRecord

from .event_logger import FIELDS


def export_events(events: list[EventRecord], path: Path | str, fmt: str | None = None) -> Path:
    path = Path(path)
    fmt = (fmt or path.suffix.lstrip(".")).lower()
    if fmt == "db":
        fmt = "sqlite"
    rows = [{k: ev.as_dict().get(k) for k in FIELDS} for ev in events]
    path.parent.mkdir(parents=True, exist_ok=True)
    if fmt == "csv":
        with open(path, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=FIELDS)
            w.writeheader()
            w.writerows(rows)
    elif fmt == "json":
        path.write_text(json.dumps(rows, indent=2, ensure_ascii=False), encoding="utf-8")
    elif fmt == "txt":
        with open(path, "w", encoding="utf-8") as f:
            for ev, r in zip(events, rows):
                conf = f" ({r['confidence'] * 100:.0f}%)" if r["confidence"] is not None else ""
                f.write(f"{r['timestamp']}  {ev.text}{conf}\n")
    elif fmt == "sqlite":
        if _is_event_log_db(path):
            raise ValueError(f"{path.name} is the live event log database; choose another file name.")
        # Build the database in a fresh temporary file next to the target and move it into
        # place, so an existing export at `path` is replaced like the other formats instead
        # of being appended to.
        fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
        os.close(fd)
        tmp = Path(tmp_name)
        try:
            con = sqlite3.connect(str(tmp))
            try:
                con.execute("CREATE TABLE events (" + ", ".join(FIELDS) + ")")
                con.executemany(f"INSERT INTO events VALUES ({', '.join('?' * len(FIELDS))})",
                                [[r[k] for k in FIELDS] for r in rows])
                con.commit()
            finally:
                con.close()
            os.replace(tmp, path)
        except sqlite3.Error as e:
            tmp.unlink(missing_ok=True)
            raise OSError(f"SQLite export failed: {e}") from e
        except OSError:
            tmp.unlink(missing_ok=True)
            raise
    else:
        raise ValueError(f"Unknown export format: {fmt}")
    return path


def _is_event_log_db(path: Path) -> bool:
    """True if `path` is a database written by EventLogger (its events table has a session column).

    Replacing it would discard the logged history and, while logging runs, leave the logger
    writing into a deleted file.
    """
    if not path.is_file():
        return False
    try:
        con = sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)
        try:
            cols = [row[1] for row in con.execute("PRAGMA table_info(events)")]
        finally:
            con.close()
    except sqlite3.Error:
        return False
    return "session" in cols
