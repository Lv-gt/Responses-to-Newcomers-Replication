"""Collect lifecycle events and same-repository follow-up PRs for the 115-day window."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing, contextmanager
from datetime import datetime, timezone
import gzip
import http.client
import json
from pathlib import Path
import queue
import sqlite3
import threading
import time
from urllib.error import HTTPError
from urllib.request import Request, urlopen

HERE = Path(__file__).resolve().parent
OUT = HERE.parent / "followup_workspace"
TOKEN_PATH = Path(r"inputs/github_tokens.txt")
API = "https://api.github.com/graphql"
ACTOR = "login ... on User { databaseId } ... on Bot { databaseId }"
PR_META = "id fullDatabaseId number createdAt mergedAt"
PR_STATE = PR_META + " closedAt repository { databaseId } author { " + ACTOR + " }"
PAGE_STATE = 30


def now():
    return datetime.now(timezone.utc).isoformat()


def ts(value):
    return int(datetime.fromisoformat(value.replace("Z", "+00:00")).timestamp()) if value else None


def log(msg):
    print(f"[{now()}] {msg}", flush=True)


def lit(value):
    return json.dumps(value, ensure_ascii=True)


def kind(error):
    return str(error.get("type") or (error.get("extensions") or {}).get("type") or "").upper()


class RemoteError(Exception):
    pass


class APIClient:
    def __init__(self, tokens):
        self.tokens = tokens
        self.slots = queue.PriorityQueue()
        for i in range(len(tokens)):
            self.slots.put((0.0, i))
        self.lock = threading.Lock()
        self.active = len(tokens)
        self.global_ready = 0.0
        self.calls = 0

    def request(self, query):
        for attempt in range(6):
            while True:
                with self.lock:
                    if not self.active:
                        raise SystemExit(
                            "No GitHub token remained authorized. Replace the token file and resume."
                        )
                try:
                    ready, index = self.slots.get(timeout=2)
                except queue.Empty:
                    continue
                delay = max(ready, self.global_ready) - time.time()
                if delay <= 0:
                    break
                self.slots.put((ready, index))
                time.sleep(min(delay, 2))
            release = time.time() + 0.35
            keep = True
            headers = {
                "Authorization": "Bearer " + self.tokens[index],
                "Content-Type": "application/json",
                "User-Agent": "newcomer-pr-outcomes115",
                "Accept": "application/vnd.github+json",
            }
            req = Request(API, data=lit({"query": query}).encode(), headers=headers, method="POST")
            try:
                with self.lock:
                    self.calls += 1
                try:
                    with urlopen(req, timeout=45) as response:
                        data = json.loads(response.read())
                        response_headers = response.headers
                    code = 200
                except HTTPError as exc:
                    code, response_headers = exc.code, exc.headers
                    try:
                        data = json.loads(exc.read())
                    except (ValueError, OSError):
                        data = {}
                    finally:
                        exc.close()
                if code == 401:
                    with self.lock:
                        self.active -= 1
                    keep = False
                    continue
                exhausted = response_headers.get("X-RateLimit-Remaining") == "0"
                if exhausted:
                    release = max(
                        release, float(response_headers.get("X-RateLimit-Reset") or time.time() + 60) + 2
                    )
                errors = data.get("errors") or []
                messages = " ".join(
                    [str(data.get("message", "")), *(str(e.get("message", "")) for e in errors)]
                ).lower()
                retry_after = response_headers.get("Retry-After")
                if (
                    code == 429
                    or "rate limit" in messages
                    or any(kind(e) == "RATE_LIMITED" for e in errors)
                    or retry_after
                ):
                    if not exhausted or "secondary" in messages or retry_after:
                        with self.lock:
                            wait = (
                                float(retry_after)
                                if retry_after and retry_after.isdigit()
                                else 60 * 2 ** min(attempt, 2)
                            )
                            self.global_ready = max(self.global_ready, time.time() + wait)
                    continue
                if code >= 500 or code in (403, 408):
                    time.sleep(min(2**attempt, 16))
                    continue
                if code != 200:
                    raise RemoteError(f"GraphQL endpoint HTTP {code}")
                if any(
                    (e.get("extensions") or {}).get("code")
                    in ("undefinedField", "argumentNotAccepted", "variableMismatch")
                    for e in errors
                ):
                    raise SystemExit("GraphQL schema error: " + str(errors[0].get("message", ""))[:240])
                return data
            except (OSError, ValueError, http.client.HTTPException):
                time.sleep(min(2**attempt, 16))
            finally:
                if keep:
                    self.slots.put((release, index))
        raise RemoteError("network/rate-limit attempts exhausted")


def alias_data(response, alias):
    data = response.get("data") or {}
    errors = [e for e in response.get("errors") or [] if not e.get("path") or e["path"][0] == alias]
    if errors and not all(
        kind(e) == "NOT_FOUND" and e.get("path") and e["path"][1:] in ([], ["pullRequest"])
        for e in errors
    ):
        raise RemoteError(str(errors[0].get("message", "GraphQL error"))[:230])
    if alias not in data and not errors:
        raise RemoteError("requested alias missing from response")
    return data.get(alias)


def state_query(jobs):
    selections = []
    for i, p in enumerate(jobs):
        after = f",after:{lit(p['cursor'])}" if p["cursor"] else ""
        events = " ".join(
            f"... on {e} {{ id createdAt actor {{ {ACTOR} }} }}"
            for e in ("ClosedEvent", "ReopenedEvent", "MergedEvent")
        )
        field = (
            PR_STATE
            + f""" timelineItems(first:{PAGE_STATE}{after},itemTypes:[CLOSED_EVENT,REOPENED_EVENT,MERGED_EVENT]) {{
          pageInfo {{hasNextPage endCursor}} nodes {{__typename {events}}} }}"""
        )
        if p["route"] == "node" and p["node"]:
            selections.append(f"p{i}:node(id:{lit(p['node'])}) {{... on PullRequest {{{field}}}}}")
        else:
            owner, repo = p["repository"].split("/", 1)
            selections.append(
                f"p{i}:repository(owner:{lit(owner)},name:{lit(repo)}) {{pullRequest(number:{p['number']}) {{{field}}}}}"
            )
    return "query State115 {" + "\n".join(selections) + "}"


def repo_query(jobs):
    selections = []
    for i, r in enumerate(jobs):
        after = f",after:{lit(r['cursor'])}" if r["cursor"] else ""
        field = f"""databaseId pullRequests(first:100{after},orderBy:{{field:CREATED_AT,direction:DESC}}) {{
          pageInfo {{hasNextPage endCursor}} nodes {{ {PR_META} author {{ {ACTOR} }} }} }}"""
        if r["node"] and r["detail"] != "lookup_by_name":
            selections.append(f"p{i}:node(id:{lit(r['node'])}) {{... on Repository {{{field}}}}}")
        else:
            owner, repo = r["repository"].split("/", 1)
            selections.append(f"p{i}:repository(owner:{lit(owner)},name:{lit(repo)}) {{{field}}}")
    return "query Followup115 {" + "\n".join(selections) + "}"


def metadata_query(jobs):
    selections = []
    for i, p in enumerate(jobs):
        owner, repo = p["repository"].split("/", 1)
        selections.append(
            f"p{i}:repository(owner:{lit(owner)},name:{lit(repo)}) {{databaseId pullRequest(number:{p['followup_pr_number']}) {{ {PR_META} author {{ {ACTOR} }} }}}}"
        )
    return "query FollowupMerge115 {" + "\n".join(selections) + "}"


def connection_page(value, key, previous):
    conn = value.get(key) or {}
    nodes, info = conn.get("nodes"), conn.get("pageInfo") or {}
    if (
        not isinstance(nodes, list)
        or type(info.get("hasNextPage")) is not bool
        or any(not isinstance(n, dict) for n in nodes)
    ):
        raise RemoteError("incomplete " + key + " response")
    more = info["hasNextPage"]
    cursor = info.get("endCursor")
    if more and (not cursor or cursor == previous or not nodes):
        raise RemoteError(key + " pagination did not advance")
    return nodes, more, cursor


def save_state(db, p, value):
    pid = p["pr_id"]
    direct = p["route"] == "node" and p["node"]
    value = value if direct else (value or {}).get("pullRequest")
    if value is None:
        if direct:
            with db:
                db.execute(
                    "UPDATE state_jobs SET route='number',cursor=NULL,pages=0 WHERE pr_id=?", (pid,)
                )
                db.execute("DELETE FROM pr_state_events WHERE pr_id=? AND source='github'", (pid,))
        else:
            with db:
                db.execute(
                    "UPDATE state_jobs SET status='unavailable',detail='PR not found by node/name',checked=? WHERE pr_id=?",
                    (now(), pid),
                )
        return
    if (
        str(value.get("fullDatabaseId")) != pid
        or value.get("number") != p["number"]
        or (value.get("repository") or {}).get("databaseId") != p["repo"]
        or ts(value.get("createdAt")) != p["created"]
    ):
        raise RemoteError("PR identity mismatch")
    nodes, more, cursor = connection_page(value, "timelineItems", p["cursor"])
    records = []
    for i, e in enumerate(nodes):
        event = e.get("__typename", "").removesuffix("Event").lower()
        at = ts(e.get("createdAt"))
        if event not in ("closed", "reopened", "merged") or not e.get("id") or at is None:
            raise RemoteError("unrecognized Timeline event")
        if not p["created"] <= at <= p["end115"]:
            continue
        actor = e.get("actor") or {}
        aid, login = actor.get("databaseId"), actor.get("login")
        records.append((pid, "github", e["id"], event, at, p["pages"] * PAGE_STATE + i, aid, login))
    with db:
        db.executemany("INSERT OR REPLACE INTO pr_state_events VALUES (?,?,?,?,?,?,?,?)", records)
        db.execute(
            """UPDATE state_jobs SET status=?,cursor=?,pages=pages+1,merged_at=?,closed_at=?,author_login=?,checked=?,detail=NULL WHERE pr_id=?""",
            (
                "pending" if more else "complete",
                cursor if more else None,
                ts(value.get("mergedAt")),
                ts(value.get("closedAt")),
                (value.get("author") or {}).get("login"),
                now(),
                pid,
            ),
        )


def save_repo(db, r, value):
    repo = r["repo"]
    if value is None:
        if r["node"] and r["detail"] != "lookup_by_name":
            with db:
                db.execute(
                    "UPDATE repo_jobs SET detail='lookup_by_name',cursor=NULL,last_seen=NULL,pages=0,unknown_authors=0 WHERE repo=?",
                    (repo,),
                )
        else:
            with db:
                db.execute(
                    "UPDATE repo_jobs SET status='unavailable',detail='Repository lookup failed',checked=? WHERE repo=?",
                    (now(), repo),
                )
        return
    if value.get("databaseId") != repo:
        raise RemoteError("repository identity mismatch")
    nodes, more, cursor = connection_page(value, "pullRequests", r["cursor"])
    unknown = 0
    last = r["last_seen"]
    rows = []
    for p in nodes:
        at = ts(p.get("createdAt"))
        if (
            at is None
            or (last is not None and at > last)
            or not p.get("fullDatabaseId")
            or not p.get("number")
        ):
            raise RemoteError("invalid PR inventory or creation ordering")
        last = at
        author = (p.get("author") or {}).get("databaseId")
        if not r["low"] <= at <= r["high"]:
            continue
        if author is None:
            unknown += 1
            continue
        for (focal,) in db.execute(
            """SELECT t.pr_id FROM targets t
                WHERE t.repo=? AND t.author=? AND t.created<? AND t.end115>=?
                AND t.number!=?""",
            (repo, str(author), at, at, p["number"]),
        ):
            if "mergedAt" not in p:
                raise RemoteError("missing follow-up mergedAt field")
            rows.append(
                (
                    focal,
                    repo,
                    str(author),
                    p["number"],
                    str(p["fullDatabaseId"]),
                    p["id"],
                    at,
                    ts(p["mergedAt"]),
                    "complete",
                    "github",
                )
            )
    done = not more or (last is not None and last < r["low"])
    with db:
        db.executemany(
            """INSERT INTO followup_prs VALUES (?,?,?,?,?,?,?,?,?,?)
          ON CONFLICT(first_pr_id,followup_pr_number) DO UPDATE SET followup_pr_id=excluded.followup_pr_id,node=excluded.node,
          followup_created_at=excluded.followup_created_at,followup_merged_at=excluded.followup_merged_at,metadata_status='complete' """,
            rows,
        )
        db.execute(
            """UPDATE repo_jobs SET cursor=?,last_seen=?,pages=pages+1,status=?,unknown_authors=unknown_authors+?,checked=? WHERE repo=?""",
            (None if done else cursor, last, "complete" if done else "pending", unknown, now(), repo),
        )


def save_metadata(db, p, value):
    if value is None or value.get("pullRequest") is None:
        with db:
            db.execute(
                "UPDATE followup_prs SET metadata_status='unavailable' WHERE repo=? AND followup_pr_number=? AND metadata_status='pending'",
                (p["repo"], p["followup_pr_number"]),
            )
        return
    q = value["pullRequest"]
    author = (q.get("author") or {}).get("databaseId")
    if (
        value.get("databaseId") != p["repo"]
        or q.get("number") != p["followup_pr_number"]
        or ts(q.get("createdAt")) != p["followup_created_at"]
        or not q.get("fullDatabaseId")
        or not q.get("id")
        or (p["followup_pr_id"] and str(q["fullDatabaseId"]) != p["followup_pr_id"])
        or (author is not None and str(author) != p["author"])
        or "mergedAt" not in q
    ):
        raise RemoteError("follow-up PR identity mismatch")
    with db:
        db.execute(
            """UPDATE followup_prs SET metadata_status='complete',followup_merged_at=?,followup_pr_id=?,node=?
                      WHERE repo=? AND followup_pr_number=? AND metadata_status='pending' """,
            (ts(q["mergedAt"]), str(q["fullDatabaseId"]), q["id"], p["repo"], p["followup_pr_number"]),
        )


def process(db, client, mode, workers):
    if mode == "state":
        query = """SELECT t.*,s.route,s.cursor,s.pages FROM state_jobs s JOIN targets t USING(pr_id)
                 WHERE s.status='pending' ORDER BY s.pages,t.pr_id LIMIT ?"""
        make, save, batch = state_query, save_state, 20
        retry_sql = "UPDATE state_jobs SET status='retryable',detail=? WHERE pr_id=?"
    elif mode == "repo":
        query = "SELECT * FROM repo_jobs WHERE status='pending' ORDER BY pages,repo LIMIT ?"
        make, save, batch = repo_query, save_repo, 1
        retry_sql = "UPDATE repo_jobs SET status='retryable' WHERE repo=?"
    else:
        query = """SELECT p.*,coalesce(r.repository,t.repository) AS repository FROM followup_prs p JOIN targets t ON t.pr_id=p.first_pr_id
                 LEFT JOIN repo_jobs r ON r.repo=p.repo
                 WHERE p.metadata_status='pending' GROUP BY p.repo,p.followup_pr_number ORDER BY p.repo,p.followup_pr_number LIMIT ?"""
        make, save, batch = metadata_query, save_metadata, 25
        retry_sql = "UPDATE followup_prs SET metadata_status='retryable' WHERE repo=? AND followup_pr_number=? AND metadata_status='pending'"

    def send(group):
        try:
            result = client.request(make(group))
            global_errors = [e for e in result.get("errors") or [] if not e.get("path")]
            if global_errors and len(group) > 1:
                half = len(group) // 2
                return send(group[:half]) + send(group[half:])
            return [(p, result, f"p{i}") for i, p in enumerate(group)]
        except RemoteError as exc:
            return [(p, exc, None) for p in group]

    waves = 0
    with ThreadPoolExecutor(max_workers=workers) as pool:
        while rows := list(db.execute(query, (min(workers * batch, 120),))):
            errors = []
            groups = [rows[i : i + batch] for i in range(0, len(rows), batch)]
            for responses in pool.map(send, groups):
                for p, result, alias in responses:
                    try:
                        if alias is None:
                            raise result
                        save(db, p, alias_data(result, alias))
                        key = (
                            p["pr_id"]
                            if mode == "state"
                            else str(p["repo"])
                            if mode == "repo"
                            else f"{p['repo']}:{p['followup_pr_number']}"
                        )
                        with db:
                            db.execute(
                                "DELETE FROM request_errors WHERE channel=? AND key=?", (mode, key)
                            )
                    except (RemoteError, ValueError, KeyError, TypeError) as exc:
                        errors.append((p, str(exc)))
            waves += 1
            if errors:
                # Continue the ordinary queue; repeat isolated failures in a separate pass.
                with db:
                    for p, msg in errors:
                        if mode == "state":
                            key = p["pr_id"]
                            args = (msg, key)
                        elif mode == "repo":
                            key = str(p["repo"])
                            args = (p["repo"],)
                        else:
                            key = f"{p['repo']}:{p['followup_pr_number']}"
                            args = (p["repo"], p["followup_pr_number"])
                        db.execute(retry_sql, args)
                        db.execute(
                            "INSERT OR REPLACE INTO request_errors VALUES(?,?,?,?)",
                            (mode, key, now(), msg),
                        )
                log(
                    f"{mode}: {len(errors)} retryable tasks in this wave; first error: {errors[0][1][:180]}"
                )
            if waves % 20 == 0:
                log(f"{mode}: waves={waves}, API calls={client.calls}")


@contextmanager
def locked(path):
    import msvcrt

    with path.open("a+b") as f:
        if f.tell() == 0:
            f.write(b"x")
            f.flush()
        f.seek(0)
        try:
            msvcrt.locking(f.fileno(), msvcrt.LK_NBLCK, 1)
        except OSError:
            raise SystemExit("Another collector is using this output directory.") from None
        try:
            yield
        finally:
            f.seek(0)
            msvcrt.locking(f.fileno(), msvcrt.LK_UNLCK, 1)


def summarize(db, output):
    status = {
        "prs": db.execute("SELECT count(*) FROM targets").fetchone()[0],
        "state": dict(db.execute("SELECT status,count(*) FROM state_jobs GROUP BY status")),
        "followup_pr_coverage": dict(
            db.execute(
                "SELECT followup_status,count(*) FROM collection_coverage GROUP BY followup_status"
            )
        ),
        "followup_repo_jobs": dict(db.execute("SELECT status,count(*) FROM repo_jobs GROUP BY status")),
        "followup_rows": dict(
            db.execute("SELECT metadata_status,count(*) FROM followup_prs GROUP BY metadata_status")
        ),
        "unknown_author_inventory_rows": db.execute(
            "SELECT sum(unknown_authors) FROM repo_jobs"
        ).fetchone()[0],
    }
    status["pending"] = any(
        status[k].get("pending", 0) + status[k].get("retryable", 0) > 0
        for k in ("state", "followup_repo_jobs", "followup_rows")
    )
    destination = output / "summary.json"
    tmp = output / "summary.tmp"
    tmp.write_text(json.dumps(status, ensure_ascii=False, indent=2) + "\n", encoding="utf8")
    tmp.replace(destination)
    print(json.dumps(status, ensure_ascii=False, indent=2), flush=True)
    return status


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["prepare", "run", "progress"])
    parser.add_argument("--tokens", type=Path, default=TOKEN_PATH)
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    dbpath = args.out / "outcomes115.sqlite3"
    if args.action == "progress":
        with closing(
            sqlite3.connect(dbpath.resolve().as_uri() + "?mode=ro", uri=True, timeout=30)
        ) as db:
            for table, field in [
                ("state_jobs", "status"),
                ("repo_jobs", "status"),
                ("followup_prs", "metadata_status"),
            ]:
                print(table, dict(db.execute(f"SELECT {field},count(*) FROM {table} GROUP BY {field}")))
        return
    args.out.mkdir(parents=True, exist_ok=True)
    with locked(args.out / "collect.lock"):
        if not dbpath.exists():
            temporary = dbpath.with_suffix(".tmp")
            with closing(sqlite3.connect(temporary)) as connection:
                connection.executescript((HERE / "schema.sql").read_text(encoding="utf8"))
                with (
                    connection,
                    gzip.open(
                        HERE.parents[1] / "data/first_prs.jsonl.gz", "rt", encoding="utf8"
                    ) as rows,
                ):
                    for line in rows:
                        r = json.loads(line)
                        t = int(r["created_epoch"])
                        connection.execute(
                            "INSERT INTO targets VALUES(?,?,?,?,?,?,?,?,?,?)",
                            (
                                r["pr_id"],
                                r["repo_id"],
                                r["repository"],
                                None,
                                r["pr_number"],
                                r["author_id"],
                                r["cohort"],
                                t,
                                t + 115 * 86400,
                                "study",
                            ),
                        )
                with connection:
                    connection.execute(
                        "INSERT INTO state_jobs(pr_id,route) SELECT pr_id,'name' FROM targets"
                    )
                    connection.execute(
                        "INSERT INTO repo_jobs(repo,repository,low,high) SELECT repo,repository,min(created),max(end115) FROM targets GROUP BY repo"
                    )
            temporary.replace(dbpath)
        with closing(sqlite3.connect(dbpath, timeout=30)) as db:
            db.row_factory = sqlite3.Row
            db.executescript("""
              CREATE INDEX IF NOT EXISTS state_pending ON state_jobs(status,pages,pr_id);
              CREATE INDEX IF NOT EXISTS followup_by_repo_number ON followup_prs(repo,followup_pr_number);
              CREATE TABLE IF NOT EXISTS request_errors(channel TEXT,key TEXT,checked TEXT,message TEXT,PRIMARY KEY(channel,key));
            """)
            if args.action == "prepare":
                summarize(db, args.out)
                return
            if time.time() < db.execute("SELECT max(end115) FROM targets").fetchone()[0]:
                raise SystemExit("The 115-day target window has not matured on this machine clock.")
            tokens = list(
                dict.fromkeys(
                    x.strip()
                    for x in args.tokens.read_text(encoding="utf-8-sig").splitlines()
                    if x.strip() and not x.strip().startswith("#")
                )
            )
            if not tokens or args.workers < 1:
                raise SystemExit("Token file missing usable tokens, or workers invalid.")
            client = APIClient(tokens)
            for mode, table, field in [
                ("state", "state_jobs", "status"),
                ("repo", "repo_jobs", "status"),
                ("metadata", "followup_prs", "metadata_status"),
            ]:
                for pass_number in range(2):
                    with db:
                        resumed = db.execute(
                            f"UPDATE {table} SET {field}='pending' WHERE {field}='retryable'"
                        ).rowcount
                    if pass_number and not resumed:
                        break
                    process(db, client, mode, min(len(tokens), args.workers, 8))
            status = summarize(db, args.out)
            if args.action == "run" and status["pending"]:
                raise SystemExit(
                    "Some tasks remain pending after retries. Run the same command to resume."
                )


if __name__ == "__main__":
    main()
