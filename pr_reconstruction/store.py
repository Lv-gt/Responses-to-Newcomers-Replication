"""Compressed raw responses and independently resumable per-PR results in SQLite."""

import csv
import gzip
import json
import os
import sqlite3
import threading
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path


def now():
    return datetime.now(timezone.utc).isoformat()


def packed(value):
    return gzip.compress(json.dumps(value, ensure_ascii=False).encode("utf-8"), compresslevel=5)


def unpacked(value):
    return json.loads(gzip.decompress(value))


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + ".tmp")
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")
    temp.replace(path)


class Lock:
    def __init__(self, folder):
        self.path = Path(folder) / "run.lock"

    def __enter__(self):
        if self.path.exists():
            try:
                pid = int(self.path.read_text(encoding="ascii"))
                if os.name == "nt":
                    import ctypes
                    from ctypes import wintypes

                    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
                    kernel.OpenProcess.restype = wintypes.HANDLE
                    kernel.GetExitCodeProcess.argtypes = [
                        wintypes.HANDLE,
                        ctypes.POINTER(wintypes.DWORD),
                    ]
                    kernel.CloseHandle.argtypes = [wintypes.HANDLE]
                    handle = kernel.OpenProcess(0x1000, False, pid)
                    if handle:
                        code = wintypes.DWORD()
                        alive = (
                            not kernel.GetExitCodeProcess(handle, ctypes.byref(code))
                            or code.value == 259
                        )
                        kernel.CloseHandle(handle)
                    else:
                        alive = ctypes.get_last_error() == 5
                else:
                    os.kill(pid, 0)
                    alive = True
            except (ValueError, ProcessLookupError):
                alive = False
            except PermissionError:
                alive = True
            if alive:
                raise RuntimeError("Another run owns this output directory")
            self.path.unlink()
        self.fd = os.open(self.path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        os.write(self.fd, str(os.getpid()).encode("ascii"))
        return self

    def __exit__(self, *_):
        os.close(self.fd)
        self.path.unlink(missing_ok=True)


class Store:
    def __init__(self, folder):
        self.folder = Path(folder)
        self.folder.mkdir(parents=True, exist_ok=True)
        self.path, self.local = self.folder / "collection.sqlite3", threading.local()
        db = self.db()
        db.execute("PRAGMA journal_mode=WAL")
        db.executescript("""CREATE TABLE IF NOT EXISTS metadata(key TEXT PRIMARY KEY,value TEXT);
          CREATE TABLE IF NOT EXISTS tasks(id TEXT PRIMARY KEY,cohort TEXT NOT NULL,target TEXT NOT NULL,
              status TEXT NOT NULL DEFAULT 'pending',result BLOB,updated TEXT);
          CREATE INDEX IF NOT EXISTS task_status ON tasks(status,cohort);
          CREATE TABLE IF NOT EXISTS raw_responses(owner TEXT,label TEXT,request TEXT,payload BLOB,
              links TEXT,observed_at TEXT,http_status INTEGER,PRIMARY KEY(owner,label));
          CREATE TABLE IF NOT EXISTS request_failures(owner TEXT,label TEXT,error TEXT,http_status INTEGER,
              permanent INTEGER,observed_at TEXT,PRIMARY KEY(owner,label));""")
        db.commit()

    def db(self):
        if not hasattr(self.local, "db"):
            self.local.db = sqlite3.connect(self.path, timeout=120)
            self.local.db.execute("PRAGMA busy_timeout=120000")
            self.local.db.execute("PRAGMA synchronous=NORMAL")
        return self.local.db

    def import_targets(self, path, roster, expected):
        db = self.db()
        prior = db.execute("SELECT value FROM metadata WHERE key='manifest_complete'").fetchone()
        if prior:
            if json.loads(prior[0]) != expected:
                raise ValueError("Output manifest differs from package; use a separate output directory")
            return
        # One transaction: interruption cannot leave a falsely complete manifest.
        counts, repos, n = Counter(), set(), 0
        with db:
            with gzip.open(path, "rt", encoding="utf-8-sig", newline="") as f:
                for t in csv.DictReader(f):
                    if t["repo_id"] not in roster:
                        raise ValueError("Target outside authoritative 718-repository roster")
                    db.execute(
                        "INSERT OR IGNORE INTO tasks(id,cohort,target) VALUES (?,?,?)",
                        (t["first_pr_id"], t["cohort"], json.dumps(t)),
                    )
                    n += 1
                    counts[t["cohort"]] += 1
                    repos.add(t["repo_id"])
            if dict(counts) != expected["cohorts"] or n != expected["targets"] or len(repos) != 718:
                raise ValueError("Manifest counts or repository coverage mismatch")
            if db.execute("SELECT count(*) FROM tasks").fetchone()[0] != n:
                raise ValueError("Duplicate PR IDs in manifest")
            db.execute(
                "INSERT OR REPLACE INTO metadata VALUES ('manifest_complete',?)", (json.dumps(expected),)
            )

    def target(self, key):
        row = self.db().execute("SELECT target FROM tasks WHERE id=?", (key,)).fetchone()
        return json.loads(row[0])

    def running(self, key):
        with self.db() as db:
            db.execute("UPDATE tasks SET status='running',updated=? WHERE id=?", (now(), key))

    def save(self, key, result):
        with self.db() as db:
            db.execute(
                "UPDATE tasks SET status=?,result=?,updated=? WHERE id=?",
                (result["collection_status"], packed(result), now(), key),
            )

    def reset_running(self):
        with self.db() as db:
            db.execute("UPDATE tasks SET status='pending' WHERE status='running'")

    def retry(self, unavailable=False):
        with self.db() as db:
            db.execute(
                "UPDATE tasks SET status='pending' WHERE status='retryable'"
                + (" OR status='unavailable'" if unavailable else "")
            )

    def counts(self):
        return dict(self.db().execute("SELECT status,count(*) FROM tasks GROUP BY status"))

    def close(self):
        if hasattr(self.local, "db"):
            self.local.db.close()
            del self.local.db


class Capture:
    def __init__(self, api, store, target):
        self.api, self.store, self.t = api, store, target
        self.owner, self.failures = target["first_pr_id"], []

    def request(self, label, url=None, params=None, query=None):
        from transport import RequestFailure

        description = json.dumps(dict(url=url, params=params, query=query), sort_keys=True)
        db = self.store.db()
        cached = db.execute(
            "SELECT request,payload,links FROM raw_responses WHERE owner=? AND label=?",
            (self.owner, label),
        ).fetchone()
        if cached:
            if cached[0] != description:
                raise ValueError("Checkpoint request mismatch: " + label)
            return unpacked(cached[1]), json.loads(cached[2])
        try:
            data, links = self.api.request(url, params, query)
        except RequestFailure as exc:
            failure = dict(
                stage=label, error=str(exc), http_status=exc.http_status, permanent=exc.permanent
            )
            self.failures.append(failure)
            with db:
                db.execute(
                    "INSERT OR REPLACE INTO request_failures VALUES (?,?,?,?,?,?)",
                    (self.owner, label, str(exc), exc.http_status, int(exc.permanent), now()),
                )
            raise
        with db:
            db.execute(
                "INSERT OR REPLACE INTO raw_responses VALUES (?,?,?,?,?,?,?)",
                (self.owner, label, description, packed(data), json.dumps(links), now(), 200),
            )
            db.execute("DELETE FROM request_failures WHERE owner=? AND label=?", (self.owner, label))
        return data, links

    def pages(self, url, label):
        rows = []
        for page in range(1, 10001):
            data, links = self.request(label + "_" + str(page), url, {"per_page": 100, "page": page})
            if not isinstance(data, list):
                raise ValueError("Expected list: " + label)
            rows.extend(data)
            if not links.get("next"):
                return rows
        raise ValueError("Pagination limit: " + label)
