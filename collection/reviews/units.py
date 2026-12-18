"""Build one response per issue comment or submitted review, within a single first PR."""

import base64
import gzip
import json
import re
import sqlite3
import sys
from contextlib import closing
from datetime import datetime
from pathlib import Path


def review_number(value, rid):
    if value is None:
        return None
    value = str(value)
    if value.isdigit():
        return value
    try:
        data = base64.urlsafe_b64decode(value.removeprefix("PRR_") + "===")
        if data[:2] == b"\x93\x00":
            pos = 2
            values = []
            for _ in range(2):
                tag = data[pos]
                pos += 1
                if tag < 128:
                    values.append(tag)
                else:
                    width = {204: 1, 205: 2, 206: 4, 207: 8}[tag]
                    values.append(int.from_bytes(data[pos : pos + width], "big"))
                    pos += width
            if pos == len(data) and str(values[0]) == str(rid):
                return str(values[1])
        m = re.fullmatch(rb"\d+:PullRequestReview(\d+)", data)
        if m:
            return m[1].decode()
    except (ValueError, KeyError, IndexError):
        pass
    return None


def timestamp(value):
    return datetime.fromisoformat(value.replace("Z", "+00:00")).timestamp()


def response_units(pr, records, spam=(), parent_ids=None):
    """records are (channel, payload) pairs for this PR. spam contains confirmed (channel, ID) pairs."""
    pid = str(pr["pr_id"])
    start = pr["created_epoch"]
    stop = start + 31 * 86400
    if pr.get("decision_epoch") is not None:
        stop = min(stop, pr["decision_epoch"])
    actions, reviews, comments, seen = [], {}, [], set()
    for channel, item in records:
        if channel not in ("conversation", "issue_comment", "review", "inline"):
            continue
        if channel == "conversation":
            channel = "issue_comment"
        actor = item.get("user") or item.get("author") or {}
        actor_id = actor.get("databaseId", actor.get("id"))
        if actor_id is not None and str(actor_id) == str(pr["author_id"]):
            continue
        eid = str(item["id"])
        node = item.get("node_id") or (eid if not eid.isdigit() else None)
        if item.get("minimizedReason") == "SPAM" or any(
            (channel, str(k)) in spam for k in (eid, node, item.get("databaseId")) if k is not None
        ):
            continue
        if channel == "inline":
            comments.append(item)
            continue
        if channel == "review":
            when = item.get("submittedAt") or item.get("submitted_at")
            if item.get("state") == "PENDING":
                continue
        else:
            when = item.get("createdAt") or item.get("created_at")
        if not when or not start <= timestamp(when) < stop:
            continue
        key = (channel, node or eid)
        if key in seen:
            continue
        seen.add(key)
        row = dict(
            pr_id=pid,
            repo_id=pr["repo_id"],
            repository=pr["repository"],
            cohort=pr["cohort"],
            kind=channel,
            event_id=eid,
            node_id=node,
            time=when,
            actor_id=actor_id,
            actor_type=actor.get("__typename") or actor.get("type"),
            login=actor.get("login"),
            state=item.get("state"),
            body=item.get("body"),
            inline=[],
            unit_id=f"{pid}/{channel}/{eid}",
        )
        actions.append(row)
        if channel == "review":
            number = item.get("databaseId") or review_number(node or eid, pr["repo_id"])
            for k in (eid, node, number):
                if k is not None:
                    reviews[str(k)] = row

    # in_reply_to_id identifies a comment, never a review.
    for c in comments:
        cid = str(c["id"])
        parent = (
            c.get("pull_request_review_id")
            or c.get("review_id")
            or c.get("review_node_id")
            or (c.get("pullRequestReview") or {}).get("id")
            or (parent_ids or {}).get(cid)
        )
        review = reviews.get(str(parent))
        if review is None or ("inline", cid) in seen:
            continue
        seen.add(("inline", cid))
        review["inline"].append(
            dict(
                id=cid,
                node_id=c.get("node_id"),
                time=c.get("created_at") or c.get("createdAt"),
                body=c.get("body"),
                path=c.get("path"),
                in_reply_to_id=c.get("in_reply_to_id"),
            )
        )
    actions.sort(key=lambda x: (timestamp(x["time"]), x["kind"], x["event_id"]))
    for rank, row in enumerate(actions[:20], 1):
        row["rank"] = rank
        row["inline"].sort(key=lambda c: (c["time"] or "", c["id"]))
        row["inline_total"] = len(row["inline"])
        # The ten-comment coding limit is applied in response_coding/prepare.py.
        yield row


def from_database(db, pr):
    pid = str(pr["pr_id"])
    channels = {
        row[0]
        for row in db.execute("SELECT channel FROM tasks WHERE pr_id=? AND status='completed'", (pid,))
    }
    if not {"conversation", "review", "inline"} <= channels:
        raise ValueError(f"Incomplete response collection for PR {pid}")
    records = db.execute("SELECT channel,payload FROM evidence WHERE pr_id=?", (pid,))
    yield from response_units(pr, ((channel, json.loads(payload)) for channel, payload in records))


if __name__ == "__main__":
    source = Path(sys.argv[1]).resolve().as_uri() + "?mode=ro"
    with (
        closing(sqlite3.connect(source, uri=True)) as db,
        gzip.open(Path(__file__).resolve().parents[2] / "data/first_prs.jsonl.gz") as prs,
    ):
        for pr in map(json.loads, prs):
            for row in from_database(db, pr):
                print(json.dumps(row))
