"""A tiny JSON document store on SQLite (standard library only).

Every record (map, video, GPS log, simulation, settings) is one row: id + JSON document.
All writes go through one lock, so background workers and API requests can share it safely.
"""
import json
import math
import sqlite3
import threading
from datetime import datetime, timezone

import numpy as np

from .config import DB_PATH

TABLES = ("maps", "videos", "gpslogs", "simulations", "settings")
_lock = threading.RLock()
_conn = None


def now_iso():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def clean(value):
    """Make a value JSON-safe: numpy scalars/arrays -> Python, NaN/inf -> None."""
    if isinstance(value, dict):
        return {str(k): clean(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [clean(v) for v in value]
    if isinstance(value, np.ndarray):
        return clean(value.tolist())
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def connect():
    global _conn
    with _lock:
        if _conn is None:
            DB_PATH.parent.mkdir(parents=True, exist_ok=True)
            _conn = sqlite3.connect(DB_PATH, check_same_thread=False, isolation_level=None)
            _conn.execute("PRAGMA journal_mode=WAL")
            for table in TABLES:
                _conn.execute(f"CREATE TABLE IF NOT EXISTS {table} ("
                              "id TEXT PRIMARY KEY, created_at TEXT NOT NULL, data TEXT NOT NULL)")
        return _conn


def close():
    global _conn
    with _lock:
        if _conn is not None:
            _conn.close()
            _conn = None


def get(table, item_id):
    with _lock:
        row = connect().execute(f"SELECT data FROM {table} WHERE id = ?", (item_id,)).fetchone()
    return json.loads(row[0]) if row else None


def list_all(table):
    """All documents, newest first."""
    with _lock:
        rows = connect().execute(f"SELECT data FROM {table} ORDER BY created_at DESC, rowid DESC").fetchall()
    return [json.loads(r[0]) for r in rows]


def put(table, item_id, data):
    data = clean(data)
    with _lock:
        conn = connect()
        row = conn.execute(f"SELECT created_at FROM {table} WHERE id = ?", (item_id,)).fetchone()
        created = row[0] if row else now_iso()
        conn.execute(f"INSERT OR REPLACE INTO {table} (id, created_at, data) VALUES (?, ?, ?)",
                     (item_id, created, json.dumps(data)))
    return data


def update(table, item_id, **changes):
    """Merge `changes` into a document atomically. Returns the new document (None if missing)."""
    with _lock:
        doc = get(table, item_id)
        if doc is None:
            return None
        doc.update(changes)
        return put(table, item_id, doc)


def update_if(table, item_id, field, expected, **changes):
    """Like update(), but only while doc[field] == expected (a stale background job must not
    overwrite a newer run). Returns the new document or None."""
    with _lock:
        doc = get(table, item_id)
        if doc is None or doc.get(field) != expected:
            return None
        doc.update(changes)
        return put(table, item_id, doc)


def delete(table, item_id):
    with _lock:
        cur = connect().execute(f"DELETE FROM {table} WHERE id = ?", (item_id,))
    return cur.rowcount > 0
