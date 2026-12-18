"""Portable 718-repository creation-snapshot collector; no third-party dependencies."""

import argparse
import gzip
import json
import queue
import signal
import sys
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import snapshot
import transport
from store import Capture, Lock, Store, now, unpacked, write_json
from transport import API, STOP, log

HERE = Path(__file__).resolve().parent
DEFAULT_OUT = HERE.parent / "creation_snapshot"
DEFAULT_TOKENS = HERE / "github_tokens.txt"
DEFAULT_WORKERS = 13
FILE_POLICY = "as_returned_entries_no_filename_uniqueness_check"


def availability(row):
    return dict(
        pr=row.get("pr_request_status") == "success",
        title=row.get("title_status") == "available",
        body=row.get("body_status") in ("available", "empty"),
        body_empty=row.get("body_status") == "empty",
        head=row.get("head_status") == "recovered",
        commits=row.get("commit_set_status") == "complete",
        diff=row.get("diff_status") == "complete",
        changed_files=row.get("diff_status") in ("complete", "files_capped"),
        linked_issues=row.get("linked_issues_status") == "complete",
    )


def export(store):
    groups = {
        g: dict(
            processed=0,
            available=Counter(),
            head_status=Counter(),
            body_status=Counter(),
            diff_status=Counter(),
            collection_status=Counter(),
            all_core=0,
        )
        for g in ("historical", "recent", "all")
    }
    ncommits = request_failed = recovery_missing = processing_errors = 0
    file_policies = Counter()
    paths = [
        "snapshots.jsonl.gz",
        "commit_metadata.jsonl.gz",
        "recovery_gaps.jsonl.gz",
        "request_failures.jsonl.gz",
        "processing_errors.jsonl.gz",
    ]
    files = [
        gzip.open(store.folder / (name + ".tmp"), "wt", encoding="utf-8", newline="\n") for name in paths
    ]
    try:
        for (blob,) in store.db().execute(
            "SELECT result FROM tasks WHERE result IS NOT NULL ORDER BY rowid"
        ):
            row = unpacked(blob)
            fields = availability(row)
            file_policies[row.get("comparison_file_policy", "unspecified")] += 1
            for group in (row["cohort"], "all"):
                stat = groups[group]
                stat["processed"] += 1
                stat["available"].update(k for k, yes in fields.items() if yes)
                for key in ("head_status", "body_status", "diff_status", "collection_status"):
                    stat[key][row.get(key, "not_collected")] += 1
                stat["all_core"] += all(fields[k] for k in ("title", "body", "head", "commits", "diff"))
            normalized = {
                k: v
                for k, v in row.items()
                if k not in ("head_graph_metadata", "current_commit_metadata")
            }
            files[0].write(json.dumps(normalized, ensure_ascii=False) + "\n")
            for commit in row.get("snapshot_commits") or []:
                ncommits += 1
                record = dict(
                    pr_id=row["pr_id"],
                    repo_id=row["repo_id"],
                    cohort=row["cohort"],
                    pr_created_at=row["created_at"],
                    head_sha=row["head_sha"],
                    **commit,
                )
                files[1].write(json.dumps(record, ensure_ascii=False) + "\n")
            missing = [k for k, value in fields.items() if k != "body_empty" and not value]
            if missing:
                recovery_missing += 1
                files[2].write(
                    json.dumps(
                        dict(
                            pr_id=row["pr_id"],
                            url=row["url"],
                            cohort=row["cohort"],
                            missing=missing,
                            head_status=row["head_status"],
                            body_status=row.get("body_status"),
                            diff_status=row["diff_status"],
                        ),
                        ensure_ascii=False,
                    )
                    + "\n"
                )
            for error in row.get("errors", []):
                if error["kind"] == "request_failed":
                    request_failed += 1
                    files[3].write(
                        json.dumps(
                            dict(pr_id=row["pr_id"], cohort=row["cohort"], **error), ensure_ascii=False
                        )
                        + "\n"
                    )
                elif error["kind"] == "processing_unresolved":
                    processing_errors += 1
                    files[4].write(
                        json.dumps(
                            dict(pr_id=row["pr_id"], cohort=row["cohort"], **error), ensure_ascii=False
                        )
                        + "\n"
                    )
            if groups["all"]["processed"] % 10000 == 0:
                log(f"Exported {groups['all']['processed']:,} PRs locally")
    finally:
        for file in files:
            file.close()
    for name in paths:
        (store.folder / (name + ".tmp")).replace(store.folder / name)
    counts = store.counts()
    summary = dict(
        generated_at=now(),
        expected_targets=sum(counts.values()),
        tasks=counts,
        processed_targets=groups["all"]["processed"],
        groups=groups,
        snapshot_commit_records=ncommits,
        active_request_failures=request_failed,
        prs_with_recovery_gaps=recovery_missing,
        active_processing_errors=processing_errors,
        comparison_file_policy_counts=dict(file_policies),
        all_targets_processed=not any(counts.get(s, 0) for s in ("pending", "running")),
        all_requests_successful=not any(
            counts.get(s, 0) for s in ("retryable", "unavailable", "processing_unresolved")
        ),
        body_policy="Earliest historical version; successful null means empty string; explicit deletion is separate",
        code_policy="Creation-time cutoff, all parents, first subsequent force-push beforeCommit when present",
        no_review=True,
        no_ci=True,
        no_gharchive=True,
        no_individual_commit_files=True,
    )
    write_json(store.folder / "summary.json", summary)
    log(json.dumps(summary, ensure_ascii=True))
    return summary


def load_tokens(path):
    tokens = list(
        dict.fromkeys(
            v.strip()
            for v in path.read_text(encoding="utf-8-sig").splitlines()
            if v.strip() and not v.lstrip().startswith("#")
        )
    )
    if not tokens:
        raise ValueError("Token file has no usable entries")
    return tokens


def run(args, store):
    store.reset_running()
    if args.mode == "retry":
        store.retry(args.include_unavailable)
        if args.include_processing:
            with store.db() as db:
                db.execute("UPDATE tasks SET status='pending' WHERE status='processing_unresolved'")
    jobs = queue.Queue()
    for (key,) in store.db().execute("SELECT id FROM tasks WHERE status='pending' ORDER BY rowid"):
        jobs.put(key)
    if jobs.empty():
        log("No queued targets; exporting saved results only.")
        return export(store)
    tokens = load_tokens(args.tokens)
    api = API(tokens)
    workers = min(args.workers, len(tokens))
    selected = jobs.qsize()
    reused = store.db().execute("SELECT count(*) FROM tasks WHERE result IS NOT NULL").fetchone()[0]
    log(
        f"{args.mode}: selected={selected:,}; tokens={len(tokens)}; workers={workers}; saved results={reused:,}"
    )

    def worker():
        try:
            while not STOP.is_set():
                try:
                    key = jobs.get_nowait()
                except queue.Empty:
                    return
                store.running(key)
                target = store.target(key)
                cap = Capture(api, store, target)
                try:
                    result = snapshot.run(cap, target)
                except InterruptedError:
                    with store.db() as db:
                        db.execute("UPDATE tasks SET status='pending' WHERE id=?", (key,))
                    return
                except Exception as exc:
                    result = dict(
                        pr_id=key,
                        repo_id=target["repo_id"],
                        cohort=target["cohort"],
                        created_at=target["first_pr_created_at"],
                        url="https://github.com/"
                        + target["repository"]
                        + "/pull/"
                        + target["pr_number"],
                        collection_status="processing_unresolved",
                        head_status="not_recovered",
                        body_status="unavailable",
                        commit_set_status="not_recovered",
                        diff_status="not_attempted",
                        errors=[
                            dict(
                                channel="worker",
                                kind="processing_unresolved",
                                error=type(exc).__name__ + ": " + str(exc)[:250],
                                permanent=False,
                            )
                        ],
                    )
                result.update(observed_at=now(), comparison_file_policy=FILE_POLICY)
                store.save(key, result)
                if api.active == 0:
                    STOP.set()
        finally:
            store.close()

    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(worker) for _ in range(workers)]
        last = time.monotonic()
        while not all(f.done() for f in futures):
            if any(f.done() and f.exception() for f in futures):
                STOP.set()
            time.sleep(0.25)
            if time.monotonic() - last >= 20:
                log(f"Tasks={store.counts()}; API calls={api.calls:,}; active tokens={api.active}")
                last = time.monotonic()
        for future in futures:
            future.result()
    log(f"Invocation ended; API calls={api.calls:,}; exporting independently available fields.")
    return export(store)


def main():
    if sys.version_info < (3, 10):
        raise RuntimeError("Python 3.10 or later required")
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=["run", "retry", "status", "export"])
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--tokens", type=Path, default=DEFAULT_TOKENS)
    parser.add_argument("--workers", type=int, default=DEFAULT_WORKERS)
    parser.add_argument("--include-unavailable", action="store_true")
    parser.add_argument("--include-processing", action="store_true")
    args = parser.parse_args()
    if not 1 <= args.workers <= 13:
        parser.error("workers must be between 1 and 13")
    STOP.clear()
    signal.signal(signal.SIGINT, lambda *_: STOP.set())
    store = Store(args.out)
    logfile = (args.out / "run.log").open("a", encoding="utf-8")
    transport.LOG_FILE = logfile
    try:
        if args.mode == "status":
            log(json.dumps(dict(tasks=store.counts(), output=str(args.out)), ensure_ascii=True))
            return
        with Lock(args.out):
            import csv

            expected = dict(targets=266584, cohorts=dict(historical=117950, recent=148634))
            with (HERE.parent / "data/repositories.csv").open(encoding="utf8") as f:
                roster = {r["repo_id"] for r in csv.DictReader(f)}
            if len(roster) != 718:
                raise ValueError("Roster is not the fixed 718 repositories")
            store.import_targets(HERE / "targets.csv.gz", roster, expected)
            if args.mode == "export":
                export(store)
            else:
                run(args, store)
    finally:
        store.close()
        transport.LOG_FILE = None
        logfile.close()


if __name__ == "__main__":
    main()
