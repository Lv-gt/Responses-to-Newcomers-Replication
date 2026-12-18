"""Historical newcomer pairs via one chronological PR pass per repository."""

import argparse
import csv
import gzip
import json
import queue
import re
import signal
import sqlite3
from concurrent.futures import ThreadPoolExecutor, wait
from contextlib import closing
from datetime import datetime
from pathlib import Path
import transport as net

ROOT = Path(__file__).resolve().parent
START = "2023-01-01T00:00:00Z"
END = "2024-08-01T00:00:00Z"
BOT = re.compile(r"(?:\[bot\]$|(?:^|[-_])(?:bot|robot)(?:[-_]|$))", re.I)
SCHEMA = """
CREATE TABLE IF NOT EXISTS meta(key TEXT PRIMARY KEY,value TEXT);
CREATE TABLE IF NOT EXISTS repos(repo_id INTEGER PRIMARY KEY,name TEXT,node TEXT,
 status TEXT DEFAULT 'pending',cursor TEXT,last_created TEXT,pages INTEGER DEFAULT 0,
 scanned INTEGER DEFAULT 0,missing_author INTEGER DEFAULT 0,error TEXT);
CREATE TABLE IF NOT EXISTS users(author_id INTEGER PRIMARY KEY,login TEXT,kind TEXT,bot INTEGER);
CREATE TABLE IF NOT EXISTS first_seen(repo_id INTEGER,author_id INTEGER,pr_id INTEGER,
 pr_number INTEGER,pr_node_id TEXT,created_at TEXT,PRIMARY KEY(repo_id,author_id));
CREATE TABLE IF NOT EXISTS window_prs(pr_id INTEGER PRIMARY KEY,repo_id INTEGER,pr_number INTEGER,
 pr_node_id TEXT,created_at TEXT,author_id INTEGER,author_login TEXT,author_type TEXT);
CREATE INDEX IF NOT EXISTS window_pairs ON window_prs(repo_id,author_id,created_at,pr_id);
CREATE VIEW IF NOT EXISTS pair_decisions AS
 SELECT f.repo_id,f.author_id,CAST(f.repo_id AS TEXT)||':'||f.author_id AS pair_key,
 r.name AS repository,f.pr_id AS first_pr_id,f.pr_number AS first_pr_number,
 f.pr_node_id AS first_pr_node_id,f.created_at AS first_pr_created_at,
 u.login AS author_login,u.kind AS author_type,
 CASE WHEN r.status!='completed' THEN 'unresolved_repository'
 WHEN u.bot=1 THEN 'excluded_bot' WHEN u.kind!='User' THEN 'unresolved_identity'
 ELSE 'supported_newcomer' END AS screen_status
 FROM first_seen f JOIN repos r USING(repo_id) JOIN users u USING(author_id)
 WHERE f.created_at>='2023-01-01T00:00:00Z' AND f.created_at<'2024-08-01T00:00:00Z';
"""


def connect(path, readonly=False):
    db = (
        sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True, timeout=30)
        if readonly
        else sqlite3.connect(path, timeout=30)
    )
    db.row_factory = sqlite3.Row
    db.set_progress_handler(lambda: int(net.STOP.is_set()), 10000)
    return db


def prepare(db, source):
    import csv

    with source.open(encoding="utf-8-sig") as fh:
        repos = [dict(x, repo_id=int(x["repo_id"])) for x in csv.DictReader(fh)]
    ids = sorted(r["repo_id"] for r in repos)
    if len(ids) != 718 or len(set(ids)) != 718:
        raise ValueError("Expected 718 unique repositories")
    settings = json.dumps(dict(start=START, end=END, ids=ids))
    settings_row = db.execute("SELECT value FROM meta WHERE key='settings'").fetchone()
    if settings_row and settings_row[0] != settings:
        raise ValueError("Different study inputs: use a different output directory")
    with db:
        db.execute("INSERT OR IGNORE INTO meta VALUES ('settings',?)", (settings,))
        db.executemany(
            "INSERT OR IGNORE INTO repos(repo_id,name) VALUES (?,?)",
            [(r["repo_id"], r["repository"]) for r in repos],
        )


def query(node, cursor):
    return """query { node(id:%s) { ... on Repository { databaseId nameWithOwner
      pullRequests(first:100,after:%s,orderBy:{field:CREATED_AT,direction:ASC}) {
       pageInfo { hasNextPage endCursor }
       nodes { id databaseId number createdAt
         author { login __typename ... on User {databaseId} ... on Bot {databaseId} } }
      } } } rateLimit { remaining resetAt } }""" % (json.dumps(node), json.dumps(cursor))


def save_page(db, repo, body):
    if body.get("errors"):
        raise net.ApiFailure(json.dumps(body["errors"])[:700])
    r = (body.get("data") or {}).get("node")
    if not isinstance(r, dict):
        raise net.ApiFailure("Repository node inaccessible", True)
    if r.get("databaseId") != repo["repo_id"]:
        raise net.ApiFailure("Repository identity mismatch")
    conn = r.get("pullRequests")
    if not isinstance(conn, dict) or not isinstance(conn.get("nodes"), list):
        raise net.ApiFailure("Missing PR connection")
    pi = conn.get("pageInfo") or {}
    more = pi.get("hasNextPage")
    cursor = pi.get("endCursor")
    if not isinstance(more, bool) or (more and (not cursor or cursor == repo["cursor"])):
        raise net.ApiFailure("Invalid/nonadvancing pagination")
    if more and not conn["nodes"]:
        raise net.ApiFailure("Empty non-final page")
    last = repo["last_created"]
    parsed = []
    boundary = False
    for p in conn["nodes"]:
        if not isinstance(p, dict) or not all(
            p.get(k) for k in ("id", "databaseId", "number", "createdAt")
        ):
            raise net.ApiFailure("Malformed PR identity/time")
        created = p["createdAt"]
        datetime.fromisoformat(created.replace("Z", "+00:00"))
        if last and created < last:
            raise net.ApiFailure("Creation order inversion; refusing false newcomer conclusions")
        last = created
        if created >= END:
            boundary = True
            continue
        if "author" not in p:
            raise net.ApiFailure("Author field missing")
        author = p["author"] or {}
        aid = author.get("databaseId")
        parsed.append((p, author, aid))
    completed = boundary or not more
    with db:
        for p, u, aid in parsed:
            if aid:
                login = u.get("login") or ""
                kind = u.get("__typename") or "Unknown"
                bot = int(kind == "Bot" or bool(BOT.search(login)))
                db.execute(
                    """INSERT INTO users VALUES (?,?,?,?) ON CONFLICT(author_id) DO UPDATE SET
                 login=excluded.login,kind=excluded.kind,bot=MAX(users.bot,excluded.bot)""",
                    (aid, login, kind, bot),
                )
                db.execute(
                    """INSERT INTO first_seen VALUES (?,?,?,?,?,?) ON CONFLICT(repo_id,author_id)
                 DO UPDATE SET pr_id=excluded.pr_id,pr_number=excluded.pr_number,pr_node_id=excluded.pr_node_id,created_at=excluded.created_at
                 WHERE excluded.created_at<first_seen.created_at OR
                  (excluded.created_at=first_seen.created_at AND excluded.pr_id<first_seen.pr_id)""",
                    (repo["repo_id"], aid, p["databaseId"], p["number"], p["id"], p["createdAt"]),
                )
            if p["createdAt"] >= START:
                db.execute(
                    "INSERT OR IGNORE INTO window_prs VALUES (?,?,?,?,?,?,?,?)",
                    (
                        p["databaseId"],
                        repo["repo_id"],
                        p["number"],
                        p["id"],
                        p["createdAt"],
                        aid,
                        u.get("login"),
                        u.get("__typename"),
                    ),
                )
        db.execute(
            """UPDATE repos SET name=?,status=?,cursor=?,last_created=?,pages=pages+1,
          scanned=scanned+?,missing_author=missing_author+?,error=NULL WHERE repo_id=?""",
            (
                r["nameWithOwner"],
                "completed" if completed else "running",
                cursor,
                last,
                len(conn["nodes"]),
                sum(not aid for p, u, aid in parsed),
                repo["repo_id"],
            ),
        )
    return completed


def collect_repo(db, repo, client):
    identity, _ = client.get("/repositories/" + str(repo["repo_id"]))
    if identity.get("id") != repo["repo_id"] or not identity.get("node_id"):
        raise net.ApiFailure("REST repository identity mismatch")
    with db:
        db.execute(
            "UPDATE repos SET node=?,name=?,status='running',error=NULL WHERE repo_id=?",
            (identity["node_id"], identity["full_name"], repo["repo_id"]),
        )
    count = 0
    while not net.STOP.is_set():
        repo = dict(db.execute("SELECT * FROM repos WHERE repo_id=?", (repo["repo_id"],)).fetchone())
        if save_page(db, repo, client.graphql(query(repo["node"], repo["cursor"]))):
            net.log(f"Repository {repo['repo_id']} completed; pages={repo['pages'] + 1}")
            return
        count += 1
        if count % 25 == 0:
            net.log(
                f"Repository {repo['repo_id']}: pages={repo['pages'] + 1}; latest PR date={dict(db.execute('SELECT * FROM repos WHERE repo_id=?', (repo['repo_id'],)).fetchone())['last_created']}"
            )


def status(db, out, export=False):
    result = dict(
        window_start=START,
        window_end_exclusive=END,
        repositories=dict(db.execute("SELECT status,COUNT(*) FROM repos GROUP BY status")),
        pages=db.execute("SELECT SUM(pages) FROM repos").fetchone()[0],
        window_prs=db.execute("SELECT COUNT(*) FROM window_prs").fetchone()[0],
        window_pairs=db.execute(
            "SELECT COUNT(*) FROM (SELECT repo_id,author_id FROM window_prs WHERE author_id IS NOT NULL GROUP BY repo_id,author_id)"
        ).fetchone()[0],
        historical_window_pairs=db.execute(
            """SELECT COUNT(*) FROM first_seen f WHERE f.created_at<?
         AND EXISTS(SELECT 1 FROM window_prs p WHERE p.repo_id=f.repo_id AND p.author_id=f.author_id)""",
            (START,),
        ).fetchone()[0],
        pair_decisions=dict(
            db.execute("SELECT screen_status,COUNT(*) FROM pair_decisions GROUP BY screen_status")
        ),
        window_prs_missing_author=db.execute(
            "SELECT COUNT(*) FROM window_prs WHERE author_id IS NULL"
        ).fetchone()[0],
    )
    result["all_repositories_complete"] = result["repositories"].get("completed", 0) == 718
    result["observed_identified_candidate_classification_complete"] = result[
        "all_repositories_complete"
    ] and not result["pair_decisions"].get("unresolved_identity", 0)
    result["interpretation"] = (
        "Observed accessible PR history only; null authors and deleted history cannot prove absence."
    )
    (out / "summary.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    with (out / "repository_progress.csv").open("w", encoding="utf-8-sig", newline="") as f:
        cur = db.execute("SELECT * FROM repos")
        w = csv.writer(f)
        w.writerow([c[0] for c in cur.description])
        w.writerows(cur)
    if export:
        if not result["all_repositories_complete"]:
            net.log("Partial run: no formal cohort export. See summary and repository_progress.")
            return result
        queries = {
            "new_human_pairs.jsonl.gz": "SELECT * FROM pair_decisions WHERE screen_status='supported_newcomer'",
            "pair_decisions.jsonl.gz": "SELECT * FROM pair_decisions",
            "new_human_window_prs.jsonl.gz": "SELECT p.* FROM window_prs p JOIN pair_decisions d USING(repo_id,author_id) WHERE d.screen_status='supported_newcomer'",
            "prs_missing_author.jsonl.gz": "SELECT * FROM window_prs WHERE author_id IS NULL",
        }
        for name, sql in queries.items():
            net.log("Exporting " + name)
            tmp = out / (name + ".partial")
            with gzip.open(tmp, "wt", encoding="utf-8") as f:
                for r in db.execute(sql):
                    f.write(json.dumps(dict(r), ensure_ascii=False) + "\n")
            tmp.replace(out / name)
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("command", choices=["run", "status", "export"], nargs="?", default="run")
    p.add_argument(
        "--repositories",
        type=Path,
        default=Path(__file__).resolve().parents[2] / "data/repositories.csv",
    )
    p.add_argument("--out", type=Path, default=Path(r"inputs/newcomers"))
    p.add_argument("--tokens-file", type=Path, default=Path(r"inputs/github_tokens.txt"))
    p.add_argument("--workers", type=int, default=13)
    p.add_argument("--recent", action="store_true")
    a = p.parse_args()
    global START, END, SCHEMA
    if a.recent:
        SCHEMA = SCHEMA.replace(START, "2025-01-01T00:00:00Z").replace(END, "2026-08-01T00:00:00Z")
        START, END = "2025-01-01T00:00:00Z", "2026-08-01T00:00:00Z"
        if a.out.name == "newcomers":
            a.out = a.out.parent / "recent_newcomers"
    if not 1 <= a.workers <= 13:
        p.error("workers must be 1..13")
    net.STOP.clear()

    def stop(*_):
        net.STOP.set()
        net.log("Stop requested; committed pages retained. Waiting for in-flight request timeout.")

    signal.signal(signal.SIGINT, stop)
    a.out.mkdir(parents=True, exist_ok=True)
    path = a.out / "newcomers.sqlite3"
    with net.RunLock(a.out / "run.lock"), closing(connect(path)) as db:
        db.execute("PRAGMA journal_mode=WAL")
        db.executescript(SCHEMA)
        if a.command in ["status", "export"]:
            net.log(json.dumps(status(db, a.out, a.command == "export"), ensure_ascii=False))
            return
        prepare(db, a.repositories)
        jobs = [
            dict(r) for r in db.execute("SELECT * FROM repos WHERE status!='completed' ORDER BY repo_id")
        ]
        if not jobs:
            net.log(json.dumps(status(db, a.out, True), ensure_ascii=False))
            return
        clients = net.tokens(a.tokens_file, min(a.workers, len(jobs)))
        q = queue.Queue()
        for j in jobs:
            q.put(j)

        def worker(client):
            with closing(connect(path)) as local:
                while not net.STOP.is_set():
                    try:
                        r = q.get_nowait()
                    except queue.Empty:
                        return
                    try:
                        collect_repo(local, r, client)
                    except net.ApiFailure as exc:
                        with local:
                            local.execute(
                                "UPDATE repos SET status=?,error=? WHERE repo_id=?",
                                (
                                    "unavailable" if exc.terminal else "retryable",
                                    net.safe_error(exc),
                                    r["repo_id"],
                                ),
                            )
                        net.log(f"Repository {r['repo_id']}: {net.safe_error(exc)}")
                    finally:
                        q.task_done()

        net.log(f"{a.command}: repositories selected={len(jobs)}; workers={len(clients)}")
        try:
            with ThreadPoolExecutor(max_workers=len(clients)) as pool:
                futures = {pool.submit(worker, c) for c in clients}
                while futures:
                    done, futures = wait(futures, timeout=20)
                    for f in done:
                        try:
                            f.result()
                        except BaseException:
                            net.STOP.set()
                            raise
                    if not net.STOP.is_set():
                        counts = dict(db.execute("SELECT status,COUNT(*) FROM repos GROUP BY status"))
                        net.log(
                            f"Repositories: {counts}; API calls={sum(c.requests for c in clients):,}"
                        )
        finally:
            for c in clients:
                c.session.close()
        if not net.STOP.is_set():
            net.log(json.dumps(status(db, a.out, True), ensure_ascii=False))


if __name__ == "__main__":
    try:
        main()
    except (InterruptedError, sqlite3.OperationalError):
        if not net.STOP.is_set():
            raise
        print("Stopped. Rerun the same command to resume saved pages.", flush=True)
