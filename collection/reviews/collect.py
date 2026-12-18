"""Collect PR comments, reviews, inline comments and lifecycle events."""

import argparse
import csv
import gzip
import json
import signal
import sqlite3
import threading
import time
import uuid
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, wait, FIRST_COMPLETED
from contextlib import ExitStack, closing
from datetime import datetime, timedelta, timezone
from pathlib import Path
from urllib.parse import urlparse
import transport as net

CHANNELS = ("conversation", "review", "inline", "lifecycle")
ACTOR = "__typename login ... on User {databaseId} ... on Bot {databaseId} ... on Organization {databaseId} ... on Mannequin {databaseId}"
SCHEMA = """
PRAGMA journal_mode=WAL;
CREATE TABLE IF NOT EXISTS meta(key TEXT PRIMARY KEY,value TEXT);
CREATE TABLE IF NOT EXISTS prs(pr_id TEXT PRIMARY KEY,repo INTEGER,number INTEGER,node TEXT,
 author INTEGER,created TEXT,due TEXT);
CREATE TABLE IF NOT EXISTS tasks(pr_id TEXT,channel TEXT,status TEXT,origin TEXT,
 cursor TEXT,pages INTEGER DEFAULT 0,observed INTEGER DEFAULT 0,total INTEGER,
 generation INTEGER DEFAULT 0,started TEXT,checked TEXT,covered_until TEXT,error TEXT,last_run TEXT,
 PRIMARY KEY(pr_id,channel));
CREATE INDEX IF NOT EXISTS task_queue ON tasks(status,last_run,channel);
CREATE INDEX IF NOT EXISTS pr_due ON prs(due);
CREATE TABLE IF NOT EXISTS evidence(pr_id TEXT,channel TEXT,id TEXT,generation INTEGER,payload TEXT,
 PRIMARY KEY(pr_id,channel,id));
CREATE TABLE IF NOT EXISTS snapshots(pr_id TEXT PRIMARY KEY,checked TEXT,payload TEXT);
CREATE TABLE IF NOT EXISTS repos(repo INTEGER PRIMARY KEY,name TEXT);
"""


def date(s):
    if not s:
        return None
    t = datetime.fromisoformat(s.replace("Z", "+00:00"))
    if t.tzinfo is None:
        raise ValueError("Timestamp requires timezone")
    return t.astimezone(timezone.utc)


def iso(t):
    return t.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def connect(path, readonly=False):
    if readonly:
        db = sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)
    else:
        db = sqlite3.connect(path, timeout=60)
    db.row_factory = sqlite3.Row
    db.set_progress_handler(lambda: int(net.STOP.is_set()), 10000)
    return db


def csv_rows(path):
    opener = gzip.open if str(path).endswith(".gz") else open
    with opener(path, "rt", encoding="utf-8-sig", newline="") as f:
        yield from csv.DictReader(f)


def prepare_chunk(db, bases, now):
    counts = Counter()
    with db:
        for b in bases:
            if db.execute("SELECT 1 FROM prs WHERE pr_id=?", (b["first_pr_id"],)).fetchone():
                counts["existing"] += 1
                continue
            created = date(b["first_pr_created_at"])
            pr = dict(
                pr_id=b["first_pr_id"],
                repo=int(b["repo_id"]),
                number=int(b["pr_number"]),
                node=b["pr_node_id"],
                author=b["author_id"],
                created=iso(created),
                due=iso(created + timedelta(days=90)),
            )
            db.execute("INSERT INTO prs VALUES (:pr_id,:repo,:number,:node,:author,:created,:due)", pr)
            counts["new_prs"] += 1
            for channel in CHANNELS:
                status = "pending" if date(pr["due"]) <= now else "waiting_maturity"
                db.execute(
                    "INSERT INTO tasks(pr_id,channel,status,origin,covered_until) VALUES (?,?,?,?,?)",
                    (pr["pr_id"], channel, status, "live", None),
                )
                counts[status] += 1
    return counts


def query(jobs):
    pieces = []
    for i, j in enumerate(jobs):
        after = ",after:" + json.dumps(j["cursor"]) if j["cursor"] else ""
        page = "pageInfo {hasNextPage endCursor} totalCount"
        if j["channel"] == "conversation":
            field = (
                f"comments(first:100{after}) {{{page} nodes {{id body createdAt author {{{ACTOR}}}}}}}"
            )
        elif j["channel"] == "review":
            field = f"reviews(first:100{after}) {{{page} nodes {{id databaseId body submittedAt state author {{{ACTOR}}}}}}}"
        else:
            field = f"""timelineItems(first:100,itemTypes:[CLOSED_EVENT,REOPENED_EVENT,MERGED_EVENT]{after}) {{
             {page} nodes {{__typename ... on ClosedEvent {{id createdAt}}
             ... on ReopenedEvent {{id createdAt}} ... on MergedEvent {{id createdAt}} }} }}"""
        pieces.append(f"""e{i}:node(id:{json.dumps(j["node"])}) {{... on PullRequest {{
          id databaseId number repository {{databaseId}} author {{{ACTOR}}}
          createdAt updatedAt closedAt mergedAt state {field} }} }}""")
    return "query {" + " ".join(pieces) + " rateLimit {cost remaining resetAt}}"


def extract(body, i, j):
    alias = f"e{i}"
    errs = [e for e in body.get("errors", []) if not e.get("path") or e["path"][0] == alias]
    if errs:
        terminal = all(e.get("type", e.get("extensions", {}).get("code")) == "NOT_FOUND" for e in errs)
        raise net.ApiFailure("; ".join(e.get("message", "GraphQL error") for e in errs), terminal)
    r = (body.get("data") or {}).get(alias)
    if not isinstance(r, dict):
        raise net.ApiFailure("PR unavailable in current access context", True)
    if (
        r.get("id") != j["node"]
        or r.get("databaseId") != int(j["pr_id"])
        or r.get("number") != j["number"]
        or (r.get("repository") or {}).get("databaseId") != j["repo"]
    ):
        raise net.ApiFailure("PR identity mismatch")
    field = {"conversation": "comments", "review": "reviews", "lifecycle": "timelineItems"}[j["channel"]]
    c = r.get(field)
    if (
        not isinstance(c, dict)
        or not isinstance(c.get("nodes"), list)
        or not isinstance(c.get("totalCount"), int)
    ):
        raise net.ApiFailure("Missing connection/totalCount: " + field)
    pi = c.get("pageInfo") or {}
    if not isinstance(pi.get("hasNextPage"), bool) or (pi["hasNextPage"] and not pi.get("endCursor")):
        raise net.ApiFailure("Missing pagination")
    records = []
    for v in c["nodes"]:
        if not isinstance(v, dict) or not v.get("id"):
            raise net.ApiFailure("Malformed connection node")
        if j["channel"] == "lifecycle":
            e = {"ClosedEvent": "closed", "ReopenedEvent": "reopened", "MergedEvent": "merged"}.get(
                v.get("__typename")
            )
            if not e:
                raise net.ApiFailure("Unexpected lifecycle event type")
            v = dict(v, event=e, created_at=v.get("createdAt"))
        elif "author" not in v:
            raise net.ApiFailure("Missing author field (null allowed)")
        when = v.get("submittedAt") if j["channel"] == "review" else v.get("createdAt")
        if not when and not (j["channel"] == "review" and v.get("state") == "PENDING"):
            raise net.ApiFailure("Missing event time")
        if when and date(j["created"]) <= date(when) < date(j["due"]):
            records.append((str(v["id"]), v))
    snapshot = {k: v for k, v in r.items() if k != field}
    return (
        records,
        pi.get("endCursor") if pi["hasNextPage"] else None,
        len(c["nodes"]),
        c["totalCount"],
        snapshot,
    )


def save_page(db, j, records, cursor, observed, total=None, snapshot=None):
    if cursor and cursor == j["cursor"]:
        raise net.ApiFailure("Non-advancing page")
    n = j["observed"] + observed
    comparable = j["channel"] != "lifecycle"
    changed = comparable and total is not None and j["total"] is not None and total != j["total"]
    final = cursor is None
    status = (
        "incomplete"
        if final and (changed or (comparable and total is not None and n != total))
        else "completed"
        if final
        else "running"
    )
    error = f"Count changed/truncated: observed={n}, total={total}" if status == "incomplete" else None
    # If totalCount shifts mid-connection, restart later instead of accepting a mixed snapshot.
    if changed:
        status, error = "incomplete", f"Connection totalCount changed: {j['total']} -> {total}"
    with db:
        db.executemany(
            "INSERT OR REPLACE INTO evidence VALUES (?,?,?,?,?)",
            [
                (j["pr_id"], j["channel"], eid, j["generation"], json.dumps(v, ensure_ascii=False))
                for eid, v in records
            ],
        )
        if snapshot:
            db.execute(
                "INSERT OR REPLACE INTO snapshots VALUES (?,?,?)",
                (j["pr_id"], net.now(), json.dumps(snapshot, ensure_ascii=False)),
            )
        db.execute(
            """UPDATE tasks SET cursor=?,pages=pages+1,observed=?,total=COALESCE(total,?),
          status=?,checked=?,covered_until=?,error=? WHERE pr_id=? AND channel=?""",
            (
                cursor,
                n,
                total,
                status,
                net.now(),
                j["due"] if status == "completed" else None,
                error,
                j["pr_id"],
                j["channel"],
            ),
        )
        if status == "completed":
            db.execute(
                "DELETE FROM evidence WHERE pr_id=? AND channel=? AND generation!=?",
                (j["pr_id"], j["channel"], j["generation"]),
            )


def fail(db, j, exc):
    with db:
        db.execute(
            "UPDATE tasks SET status=?,error=?,checked=? WHERE pr_id=? AND channel=?",
            (
                "unavailable" if exc.terminal else "retryable",
                net.safe_error(exc),
                net.now(),
                j["pr_id"],
                j["channel"],
            ),
        )


def graph_page(db, jobs, client):
    try:
        body = client.graphql(query(jobs))
    except net.ApiFailure as e:
        if len(jobs) > 1:
            mid = len(jobs) // 2
            graph_page(db, jobs[:mid], client)
            graph_page(db, jobs[mid:], client)
        else:
            fail(db, jobs[0], e)
        return
    for i, j in enumerate(jobs):
        try:
            save_page(db, j, *extract(body, i, j))
        except net.ApiFailure as e:
            fail(db, j, e)


REPO_LOCK = threading.Lock()


def inline_page(db, j, client):
    try:
        if j["cursor"]:
            url = j["cursor"]
        else:
            r = db.execute("SELECT name FROM repos WHERE repo=?", (j["repo"],)).fetchone()
            if not r:
                with REPO_LOCK:
                    r = db.execute("SELECT name FROM repos WHERE repo=?", (j["repo"],)).fetchone()
                    if not r:
                        v, _ = client.get(f"/repositories/{j['repo']}")
                        if v.get("id") != j["repo"] or not v.get("full_name"):
                            raise net.ApiFailure("Repository identity mismatch")
                        with db:
                            db.execute(
                                "INSERT OR REPLACE INTO repos VALUES (?,?)", (j["repo"], v["full_name"])
                            )
                        r = (v["full_name"],)
            url = f"/repos/{r[0]}/pulls/{j['number']}/comments?per_page=100"
        data, links = client.get(url)
        if not isinstance(data, list):
            raise net.ApiFailure("Expected review-comment array")
        nxt = links.get("next", {}).get("url")
        if nxt and urlparse(nxt).netloc != "api.github.com":
            raise net.ApiFailure("Unexpected pagination host")
        records = []
        for v in data:
            if not isinstance(v, dict) or not v.get("id") or not v.get("created_at") or "user" not in v:
                raise net.ApiFailure("Malformed inline comment")
            if date(j["created"]) <= date(v["created_at"]) < date(j["due"]):
                records.append((str(v["id"]), dict(v, author=v.get("user"))))
        save_page(db, j, records, nxt, len(data))
    except net.ApiFailure as e:
        fail(db, j, e)


def claim(db, runid, batch, now, retry_unavailable=False):
    statuses = ["pending", "running", "retryable", "incomplete"]
    if retry_unavailable:
        statuses.append("unavailable")
    sql = (
        """SELECT t.*,p.repo,p.number,p.node,p.author,p.created,p.due FROM tasks t
      JOIN prs p ON p.pr_id=t.pr_id WHERE t.status IN ("""
        + ",".join("?" for _ in statuses)
        + """)
      AND p.due<=? AND (t.last_run IS NULL OR t.last_run!=?)"""
    )
    db.execute("BEGIN IMMEDIATE")
    try:
        first = db.execute(
            sql + " ORDER BY t.channel,t.pr_id LIMIT 1", (*statuses, now, runid)
        ).fetchone()
        jobs = (
            []
            if first is None
            else db.execute(
                sql + " AND t.channel=? ORDER BY t.pr_id LIMIT ?",
                (*statuses, now, runid, first["channel"], 1 if first["channel"] == "inline" else batch),
            ).fetchall()
        )
        for j in jobs:
            # Interrupted/retryable connections keep their cursor and generation.
            if not j["started"] or j["status"] == "incomplete":
                db.execute(
                    """UPDATE tasks SET generation=generation+1,cursor=NULL,pages=0,observed=0,total=NULL,
                 started=?,covered_until=NULL WHERE pr_id=? AND channel=?""",
                    (net.now(), j["pr_id"], j["channel"]),
                )
            db.execute(
                "UPDATE tasks SET status='running',last_run=?,error=NULL WHERE pr_id=? AND channel=?",
                (runid, j["pr_id"], j["channel"]),
            )
        db.commit()
        return [
            dict(
                db.execute(
                    """SELECT t.*,p.repo,p.number,p.node,p.author,p.created,p.due
          FROM tasks t JOIN prs p ON p.pr_id=t.pr_id WHERE t.pr_id=? AND t.channel=?""",
                    (j["pr_id"], j["channel"]),
                ).fetchone()
            )
            for j in jobs
        ]
    except BaseException:
        db.rollback()
        raise


def run_queue(args, clients, runid, deadline):
    mutex = threading.Lock()
    counts = Counter()
    now = iso(datetime.now(timezone.utc))

    def worker(client):
        with closing(connect(args.out / "reviews.sqlite3")) as db:
            while not net.STOP.is_set() and time.monotonic() < deadline:
                with mutex:
                    jobs = claim(db, runid, args.batch, now, args.retry_unavailable)
                if not jobs:
                    return
                while jobs and not net.STOP.is_set() and time.monotonic() < deadline:
                    if jobs[0]["channel"] == "inline":
                        inline_page(db, jobs[0], client)
                    else:
                        graph_page(db, jobs, client)
                    pending = []
                    for j in jobs:
                        row = db.execute(
                            "SELECT * FROM tasks WHERE pr_id=? AND channel=?", (j["pr_id"], j["channel"])
                        ).fetchone()
                        if row["status"] == "running":
                            pending.append({**j, **dict(row)})
                        else:
                            with mutex:
                                counts[row["status"]] += 1
                    jobs = pending

    pool = ThreadPoolExecutor(max_workers=len(clients))
    pending = {pool.submit(worker, c) for c in clients}
    started = time.monotonic()
    try:
        while pending:
            done, pending = wait(pending, timeout=20, return_when=FIRST_COMPLETED)
            for f in done:
                f.result()
            if time.monotonic() >= deadline:
                net.STOP.set()
            net.log(
                f"Current batch channels: {dict(counts)}; API calls={sum(c.requests for c in clients):,}; elapsed={time.monotonic() - started:.0f}s"
            )
    except BaseException:
        net.STOP.set()
        raise
    finally:
        pool.shutdown(wait=True, cancel_futures=True)


def summary(db, out):
    net.log("Summarizing local task counts...")
    counts = {}
    for c, s, n in db.execute("SELECT channel,status,COUNT(*) FROM tasks GROUP BY channel,status"):
        counts.setdefault(c, {})[s] = n
    earliest = db.execute(
        "SELECT MIN(due),MAX(due) FROM prs JOIN tasks USING(pr_id) WHERE status='waiting_maturity'"
    ).fetchone()
    result = dict(
        generated_at=net.now(),
        initialized_prs=db.execute("SELECT COUNT(*) FROM prs").fetchone()[0],
        channels=counts,
        waiting_due_min=earliest[0],
        waiting_due_max=earliest[1],
        policy="90-day collection horizon.",
    )
    (out / "summary.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    net.log("summary.json ready; exporting failure and maturity lists...")
    for name, sql in [
        (
            "failures.csv",
            "SELECT t.pr_id,p.repo,p.number,t.channel,t.status,t.pages,t.observed,t.total,t.error FROM tasks t JOIN prs p USING(pr_id) WHERE t.status IN ('retryable','unavailable','incomplete')",
        ),
        (
            "waiting_maturity.csv",
            "SELECT p.* FROM prs p JOIN (SELECT DISTINCT pr_id FROM tasks WHERE status='waiting_maturity') t USING(pr_id)",
        ),
    ]:
        net.log("Writing " + name)
        cur = db.execute(sql)
        with (out / name).open("w", encoding="utf-8-sig", newline="") as f:
            w = csv.writer(f)
            w.writerow([c[0] for c in cur.description])
            w.writerows(cur)
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("command", choices=["run", "status"], nargs="?", default="run")
    p.add_argument(
        "--groups",
        type=Path,
        default=Path(__file__).resolve().parents[2] / "pr_reconstruction/targets.csv.gz",
    )
    p.add_argument("--tokens-file", type=Path, default=Path(r"inputs/github_tokens.txt"))
    p.add_argument("--out", type=Path, default=Path(r"inputs/reviews"))
    p.add_argument("--workers", type=int, default=13)
    p.add_argument("--batch", type=int, default=5)
    p.add_argument("--chunk", type=int, default=500)
    p.add_argument("--hours", type=float, default=float("inf"))
    p.add_argument("--retry-unavailable", action="store_true")
    a = p.parse_args()
    if not 1 <= a.workers <= 13 or not 1 <= a.batch <= 10 or a.chunk < 1 or a.hours <= 0:
        p.error("Invalid positive limits/workers/batch")
    a.out.mkdir(parents=True, exist_ok=True)
    net.STOP.clear()

    def stop_requested(*_):
        net.STOP.set()
        print(
            "Stop requested; interrupting SQLite work and waiting for in-flight HTTP requests (up to request timeout).",
            flush=True,
        )

    signal.signal(signal.SIGINT, stop_requested)
    if hasattr(signal, "SIGTERM"):
        signal.signal(signal.SIGTERM, lambda *_: net.STOP.set())
    with net.RunLock(a.out / "run.lock"), ExitStack() as stack:
        net.LOG_FILE = stack.enter_context((a.out / "run.log").open("a", encoding="utf-8"))
        db = stack.enter_context(closing(connect(a.out / "reviews.sqlite3")))
        db.executescript(SCHEMA)
        if a.command == "status":
            net.log(json.dumps(summary(db, a.out), ensure_ascii=False))
            return
        with db:
            db.execute(
                "UPDATE tasks SET status='pending' WHERE status='waiting_maturity' AND pr_id IN (SELECT pr_id FROM prs WHERE due<=?)",
                (iso(datetime.now(timezone.utc)),),
            )
        clients = []
        deadline = time.monotonic() + a.hours * 3600
        runid = uuid.uuid4().hex
        chunk = []

        def process(bases):
            nonlocal clients
            prepare_chunk(db, bases, datetime.now(timezone.utc))
            eligible = db.execute(
                "SELECT 1 FROM tasks WHERE status IN ('pending','running','retryable','incomplete') AND (last_run IS NULL OR last_run!=?) LIMIT 1",
                (runid,),
            ).fetchone()
            if not eligible and not a.retry_unavailable:
                return
            if not clients:
                clients = net.tokens(a.tokens_file, a.workers)
                for client in clients:
                    stack.callback(client.session.close)
            run_queue(a, clients, runid, deadline)

        try:
            for b in csv_rows(a.groups):
                if net.STOP.is_set() or time.monotonic() >= deadline:
                    break
                chunk.append(b)
                if len(chunk) >= a.chunk:
                    process(chunk)
                    chunk = []
            if chunk and not net.STOP.is_set() and time.monotonic() < deadline:
                process(chunk)
            # Two bounded extra passes handle transient errors without blocking other PRs.
            if clients:
                for retry in range(2):
                    if net.STOP.is_set() or time.monotonic() >= deadline:
                        break
                    if not db.execute(
                        "SELECT 1 FROM tasks WHERE status IN ('retryable','incomplete','pending','running') LIMIT 1"
                    ).fetchone():
                        break
                    net.log(f"Bounded retry pass {retry + 1}/2; completed channels skipped.")
                    if net.STOP.wait(min(60, max(0, deadline - time.monotonic()))):
                        break
                    run_queue(a, clients, uuid.uuid4().hex, deadline)
        finally:
            if not net.STOP.is_set():
                net.log(json.dumps(summary(db, a.out), ensure_ascii=False))
            else:
                net.log("Stopped; committed pages retained. Skipping exports.")
        net.log("This run ended. waiting_maturity needs a later run; failures are not empty evidence.")


if __name__ == "__main__":
    try:
        main()
    except InterruptedError:
        print("Stopped. Committed pages retained; rerun the same command to resume.", flush=True)
        raise SystemExit(130)
    except sqlite3.OperationalError:
        if not net.STOP.is_set():
            raise
        print("Stopped SQLite work; committed pages retained.", flush=True)
        raise SystemExit(130)
