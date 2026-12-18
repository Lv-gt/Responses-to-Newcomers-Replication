"""Read one JSON object per line on stdin and emit the status and tool names."""

import json, re, sys
from detector_core.registry import Registry
from detector_core.matching import EvidenceScanner

HAN = r"\u3400-\u4dbf\u4e00-\u9fff\U00020000-\U0002fa1f"
WORDS = re.compile("[" + HAN + "]|[^\\W_" + HAN + "]+", re.UNICODE)


def quantities(snapshot):
    body_ok = snapshot.get("body_status") in ("available", "empty") and isinstance(
        snapshot.get("body"), str
    )
    body = snapshot.get("body") if body_ok else None
    commits = snapshot.get("snapshot_commits")
    commit_ok = snapshot.get("commit_set_status") == "complete" and isinstance(commits, list)
    if commit_ok:
        commit_ok = (
            len(commits) == snapshot.get("snapshot_commit_count")
            and len({c.get("sha") for c in commits}) == len(commits)
            and all(c.get("sha") and isinstance(c.get("message"), str) for c in commits)
        )
    diff_ok = snapshot.get("diff_status") == "complete"
    adds, dels, files = (snapshot.get(k) for k in ("additions", "deletions", "changed_files"))
    diff_ok = diff_ok and all(isinstance(x, (int, float)) and x >= 0 for x in (adds, dels, files))
    return dict(
        churn=adds + dels if diff_ok else None,
        changed_files=files if diff_ok else None,
        snapshot_commit_count=len(commits) if commit_ok else None,
        body_nonspace_chars=sum(not c.isspace() for c in body) if body_ok else None,
        body_all_chars=len(body) if body_ok else None,
        body_word_count=len(WORDS.findall(body)) if body_ok else None,
        body_observable=body_ok,
        commits_observable=commit_ok,
        declared_commit_count=snapshot.get("snapshot_commit_count"),
    )


def detector_payload(s, t, q):
    pr_author = s.get("pr_author") or {}
    commits = []
    for c in s.get("snapshot_commits") or []:
        git = c.get("author") or {}
        account = c.get("github_author") or {}
        commits.append(
            dict(
                sha=c.get("sha"),
                message=c.get("message"),
                author_name=git.get("name"),
                author_email=git.get("email"),
                author_user_login=account.get("login"),
                author_user_database_id=account.get("id"),
                committed_date=(c.get("committer") or {}).get("date"),
            )
        )
    return dict(
        pr_id=t["first_pr_id"],
        repo_id=t["repo_id"],
        pr_number=t["pr_number"],
        author_id=t["author_id"],
        body=s.get("body") if q["body_observable"] else None,
        body_observable=q["body_observable"],
        commits_observable=q["commits_observable"],
        commits=commits,
        pr_author_login=pr_author.get("login"),
        observed_at=s.get("observed_at"),
        body_source=s.get("body_source"),
        head_status=s.get("head_status"),
        commit_set_status=s.get("commit_set_status"),
        body_status=s.get("body_status"),
    )


def scan_record(r, registry):
    evidence = []
    scanner = EvidenceScanner(registry, evidence.append)
    scanner.begin(dict(pr_id=r["pr_id"], target_author_id=r["author_id"]))
    scanner.identity(
        {"login": r.get("pr_author_login")}, "pr", r["pr_id"], "login", "email", "name", r["author_id"]
    )
    scanner.text(r.get("body"), "pr", r["pr_id"], "body_markdown", r["author_id"])
    for c in r["commits"]:
        scanner.identity(
            c,
            "commit",
            c["sha"],
            "author_user_login",
            "author_email",
            "author_name",
            c.get("author_user_database_id"),
            c.get("committed_date"),
        )
        scanner.text(
            c.get("message"),
            "commit",
            c["sha"],
            "message",
            c.get("author_user_database_id"),
            c.get("committed_date"),
        )
    result = scanner.summary()
    complete = r["body_observable"] and r["commits_observable"]
    if result["status"] != "agent_trace_detected" and not complete:
        result["status"] = "unavailable"
    result.update(
        pr_id=r["pr_id"],
        repo_id=r["repo_id"],
        pr_number=r["pr_number"],
        target_author_id=r["author_id"],
        body_observable=r["body_observable"],
        commits_observable=r["commits_observable"],
        input_complete_for_enabled_channels=complete,
        unavailable_reason=""
        if result["status"] != "unavailable"
        else "+".join(
            label
            for label, ok in [
                ("body_unavailable", r["body_observable"]),
                ("initial_commits_unavailable", r["commits_observable"]),
            ]
            if not ok
        ),
        detection_scope="creation_body_initial_commits_author_identity; no current labels/branches",
    )
    return result, evidence


def merge_branch(result, branch, registry):
    emitted = []
    scan = EvidenceScanner(registry, emitted.append)
    scan.begin(dict(pr_id=result["pr_id"], target_author_id=result["target_author_id"]))
    if isinstance(branch, str) and branch:
        scan.metadata(branch, "branches", result["pr_id"], "head_ref_name")
    branch_result = scan.summary()
    updated = dict(result)
    for key in ("tools", "categories", "metadata_tools"):
        updated[key] = sorted(set(result.get(key, [])) | set(branch_result.get(key, [])))
    updated["metadata_agent_trace"] = (
        result.get("metadata_agent_trace", False) or branch_result["metadata_agent_trace"]
    )
    updated["evidence_count"] = result["evidence_count"] + len(emitted)
    branch_ok = isinstance(branch, str) and bool(branch)
    complete = bool(result["body_observable"] and result["commits_observable"] and branch_ok)
    updated.update(
        branch_name=branch,
        branch_observable=branch_ok,
        input_complete_for_enabled_channels=complete,
        branch_source="payload.head.ref (current PR metadata)",
        branch_history_independently_reconstructed=False,
        detection_scope="creation_body_initial_commits_author_identity_plus_PR_associated_branch; labels disabled",
    )
    if updated["tools"]:
        updated["status"] = "agent_trace_detected"
    else:
        updated["status"] = "no_trace_detected" if complete else "unavailable"
    updated["unavailable_reason"] = (
        ""
        if updated["status"] != "unavailable"
        else "+".join(
            label
            for label, ok in [
                ("body_unavailable", result["body_observable"]),
                ("initial_commits_unavailable", result["commits_observable"]),
                ("branch_unavailable", branch_ok),
            ]
            if not ok
        )
    )
    return updated, emitted


def detect(record, registry):
    snap = record["snapshot"]
    row = detector_payload(snap, record, quantities(snap))
    result, _ = scan_record(row, registry)
    result, _ = merge_branch(result, record.get("head_ref_name"), registry)
    return {k: result[k] for k in ("pr_id", "status", "tools")}


if __name__ == "__main__":
    registry = Registry()
    for line in sys.stdin:
        print(json.dumps(detect(json.loads(line), registry)))
