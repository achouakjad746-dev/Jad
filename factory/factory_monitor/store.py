"""SQLite storage for events and station time."""
from __future__ import annotations

import sqlite3
import threading
from pathlib import Path

SCHEMA = """
CREATE TABLE IF NOT EXISTS events (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    ts REAL NOT NULL,
    camera TEXT NOT NULL,
    zone TEXT NOT NULL,
    kind TEXT NOT NULL,          -- exit, restricted, station_empty
    severity TEXT NOT NULL,      -- info, warning, alert
    message TEXT NOT NULL,
    thumb TEXT,
    clip TEXT,
    reviewed INTEGER NOT NULL DEFAULT 0
);
CREATE INDEX IF NOT EXISTS events_ts ON events(ts);
CREATE TABLE IF NOT EXISTS station_minutes (
    minute INTEGER NOT NULL,     -- unix time // 60
    camera TEXT NOT NULL,
    zone TEXT NOT NULL,
    sampled REAL NOT NULL,       -- seconds observed during shift hours
    staffed REAL NOT NULL,       -- seconds with someone at the station
    active REAL NOT NULL,        -- seconds with someone there and movement
    PRIMARY KEY (minute, camera, zone)
);
"""


class Store:
    def __init__(self, path: Path):
        path.parent.mkdir(parents=True, exist_ok=True)
        self._db = sqlite3.connect(path, check_same_thread=False)
        self._db.row_factory = sqlite3.Row
        self._lock = threading.Lock()
        with self._lock:
            self._db.executescript(SCHEMA)

    def add_event(self, ts, camera, zone, kind, severity, message, thumb=None) -> int:
        with self._lock, self._db:
            cur = self._db.execute(
                "INSERT INTO events (ts, camera, zone, kind, severity, message, thumb) "
                "VALUES (?, ?, ?, ?, ?, ?, ?)",
                (ts, camera, zone, kind, severity, message, thumb),
            )
            return int(cur.lastrowid)

    def set_clip(self, event_id: int, clip: str) -> None:
        with self._lock, self._db:
            self._db.execute("UPDATE events SET clip = ? WHERE id = ?", (clip, event_id))

    def mark_reviewed(self, event_id: int) -> None:
        with self._lock, self._db:
            self._db.execute("UPDATE events SET reviewed = 1 WHERE id = ?", (event_id,))

    def add_station_time(self, rows) -> None:
        """rows: iterable of (minute, camera, zone, sampled, staffed, active)."""
        with self._lock, self._db:
            self._db.executemany(
                "INSERT INTO station_minutes VALUES (?, ?, ?, ?, ?, ?) "
                "ON CONFLICT(minute, camera, zone) DO UPDATE SET "
                "sampled = sampled + excluded.sampled, staffed = staffed + excluded.staffed, "
                "active = active + excluded.active",
                list(rows),
            )

    def events(self, since: float, limit: int = 100, severity: str | None = None,
               unreviewed: bool = False) -> list[dict]:
        sql = "SELECT * FROM events WHERE ts >= ?"
        args: list = [since]
        if severity:
            sql += " AND severity = ?"
            args.append(severity)
        if unreviewed:
            sql += " AND reviewed = 0"
        sql += " ORDER BY ts DESC LIMIT ?"
        args.append(limit)
        with self._lock:
            return [dict(r) for r in self._db.execute(sql, args)]

    def event_counts(self, since: float) -> dict:
        with self._lock:
            row = self._db.execute(
                "SELECT "
                " SUM(kind = 'exit') AS exits,"
                " SUM(severity = 'alert') AS alerts,"
                " SUM(severity = 'alert' AND reviewed = 0) AS to_review,"
                " SUM(kind = 'station_empty') AS empty_warnings "
                "FROM events WHERE ts >= ?", (since,)).fetchone()
        return {k: int(row[k] or 0) for k in row.keys()}

    def station_totals(self, since: float) -> dict[tuple[str, str], tuple[float, float, float]]:
        with self._lock:
            rows = self._db.execute(
                "SELECT camera, zone, SUM(sampled), SUM(staffed), SUM(active) "
                "FROM station_minutes WHERE minute >= ? GROUP BY camera, zone",
                (int(since // 60),)).fetchall()
        return {(r[0], r[1]): (r[2], r[3], r[4]) for r in rows}

    def station_minutes(self, since: float) -> list[tuple[int, float, float, float]]:
        """All stations together, per minute: (minute, sampled, staffed, active)."""
        with self._lock:
            return [tuple(r) for r in self._db.execute(
                "SELECT minute, SUM(sampled), SUM(staffed), SUM(active) FROM station_minutes "
                "WHERE minute >= ? GROUP BY minute ORDER BY minute", (int(since // 60),))]

    def purge(self, before: float) -> list[str]:
        """Delete data older than `before`; return the media files to remove."""
        with self._lock, self._db:
            files = [f for r in self._db.execute(
                "SELECT thumb, clip FROM events WHERE ts < ?", (before,)) for f in r if f]
            self._db.execute("DELETE FROM events WHERE ts < ?", (before,))
            self._db.execute("DELETE FROM station_minutes WHERE minute < ?", (int(before // 60),))
        return files
