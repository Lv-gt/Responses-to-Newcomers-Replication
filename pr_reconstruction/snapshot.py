"""Creation snapshots. Empty source values are data, not failed requests."""

import json
from collections import deque
from datetime import datetime

from transport import RequestFailure


def dt(value):
    return datetime.fromisoformat(value.replace("Z", "+00:00"))


def metadata(obj):
    git = obj.get("commit", obj)
    return dict(
        sha=obj["sha"],
        message=git["message"],
        author=git["author"],
        committer=git["committer"],
        parents=[v["sha"] for v in obj.get("parents", [])],
        tree=git.get("tree"),
        github_author=obj.get("author") if "commit" in obj else None,
        github_committer=obj.get("committer") if "commit" in obj else None,
        verification=git.get("verification"),
        url=obj.get("url"),
        html_url=obj.get("html_url"),
    )


def ancestors(sha, graph):
    todo, seen = [sha], set()
    while todo:
        node = todo.pop()
        if node not in seen:
            seen.add(node)
            if node in graph:
                todo.extend(graph[node]["parents"])
    return seen


def maximal(shas, graph):
    ids, remove = set(shas), set()
    for sha in ids:
        remove.update((ancestors(sha, graph) - {sha}) & ids)
    return sorted(ids - remove)


def external_boundary(sha, graph):
    included = ancestors(sha, graph) & graph.keys()
    return sorted({v for node in included for v in graph[node]["parents"] if v not in included})


def history(cap, pr, kind):
    rows, cursor = [], None
    for page in range(1, 1001):
        after = ",after:" + json.dumps(cursor) if cursor else ""
        if kind == "timeline":
            conn = (
                "timelineItems(first:100%s,itemTypes:[HEAD_REF_FORCE_PUSHED_EVENT,RENAMED_TITLE_EVENT,"
                "BASE_REF_CHANGED_EVENT,READY_FOR_REVIEW_EVENT,CONVERT_TO_DRAFT_EVENT])"
                "{pageInfo{hasNextPage endCursor} nodes{__typename "
                "... on HeadRefForcePushedEvent{id createdAt beforeCommit{oid} afterCommit{oid}} "
                "... on RenamedTitleEvent{id createdAt previousTitle currentTitle} "
                "... on BaseRefChangedEvent{id createdAt previousRefName currentRefName} "
                "... on ReadyForReviewEvent{id createdAt} "
                "... on ConvertToDraftEvent{id createdAt}}}"
            ) % after
            name = "timelineItems"
        else:
            conn = (
                "userContentEdits(first:100%s){totalCount pageInfo{hasNextPage endCursor} "
                "nodes{id createdAt editedAt deletedAt diff}}"
            ) % after
            name = "userContentEdits"
        query = "{node(id:%s){... on PullRequest{title body createdAt lastEditedAt isDraft %s}}}" % (
            json.dumps(pr["node_id"]),
            conn,
        )
        data, _ = cap.request(kind + "_" + str(page), query=query)
        node = (data.get("data") or {}).get("node")
        if not node:
            raise ValueError("PR history node unavailable")
        connection = node[name]
        rows.extend(connection["nodes"])
        if not connection["pageInfo"]["hasNextPage"]:
            if len({v["id"] for v in rows}) != len(rows):
                raise ValueError("Duplicate history IDs")
            if kind != "timeline" and connection["totalCount"] != len(rows):
                raise ValueError("History total changed during pagination")
            return node, rows
        nxt = connection["pageInfo"]["endCursor"]
        if not nxt or nxt == cursor:
            raise ValueError("History cursor stalled")
        cursor = nxt
    raise ValueError("History pagination limit")


def body_from_history(node, edits):
    if not edits:
        if node.get("lastEditedAt") is not None:
            return dict(body_status="history_unavailable", body=None)
        if "body" not in node:
            return dict(body_status="body_field_unavailable", body=None)
        value = node["body"]
        return dict(
            body_status="empty" if value is None or value == "" else "available",
            body="" if value is None else value,
            body_source="current_no_edits",
            body_source_was_null=value is None,
        )
    if any(not (v.get("editedAt") or v.get("createdAt")) for v in edits):
        return dict(body_status="history_time_unavailable", body=None)
    ordered = sorted(edits, key=lambda v: dt(v.get("editedAt") or v["createdAt"]))
    first = ordered[0]
    if first.get("deletedAt"):
        return dict(body_status="historical_version_deleted", body=None, body_version_id=first["id"])
    if "diff" not in first:
        return dict(body_status="body_field_unavailable", body=None)
    value = first["diff"]
    return dict(
        body_status="empty" if value is None or value == "" else "available",
        body="" if value is None else value,
        body_source="earliest_history_version",
        body_source_was_null=value is None,
        body_version_id=first["id"],
        body_version_at=first.get("editedAt") or first.get("createdAt"),
    )


def failure(result, channel, exc):
    is_request = isinstance(exc, RequestFailure)
    result[channel + "_request_status"] = "failed" if is_request else "success_processing_unresolved"
    result.setdefault("errors", []).append(
        dict(
            channel=channel,
            kind="request_failed" if is_request else "processing_unresolved",
            error=str(exc) if is_request else type(exc).__name__ + ": " + str(exc)[:250],
            http_status=getattr(exc, "http_status", None),
            permanent=getattr(exc, "permanent", False),
        )
    )


def initial_texts(cap, pr, result):
    timeline = None
    try:
        node, timeline = history(cap, pr, "timeline")
        result["timeline_request_status"] = "success"
        renames = sorted(
            (v for v in timeline if v["__typename"] == "RenamedTitleEvent"), key=lambda v: v["createdAt"]
        )
        valid = not renames or (
            renames[-1]["currentTitle"] == node["title"]
            and all(a["currentTitle"] == b["previousTitle"] for a, b in zip(renames, renames[1:]))
        )
        if valid:
            result.update(
                title_status="available",
                title=renames[0]["previousTitle"] if renames else node["title"],
                title_source="rename_history" if renames else "current_no_renames",
            )
        else:
            result.update(title_status="rename_history_unresolved", title=None)
        transitions = sorted(
            (v for v in timeline if v["__typename"] in ("ReadyForReviewEvent", "ConvertToDraftEvent")),
            key=lambda v: v["createdAt"],
        )
        result.update(
            initial_draft=transitions[0]["__typename"] == "ReadyForReviewEvent"
            if transitions
            else node["isDraft"],
            first_ready_at=next(
                (v["createdAt"] for v in transitions if v["__typename"] == "ReadyForReviewEvent"), None
            ),
        )
    except Exception as exc:
        if isinstance(exc, InterruptedError):
            raise
        failure(result, "timeline", exc)
        result["title_status"] = "unavailable"
    try:
        node, edits = history(cap, pr, "body")
        result["body_request_status"] = "success"
        result.update(body_from_history(node, edits))
    except Exception as exc:
        if isinstance(exc, InterruptedError):
            raise
        failure(result, "body", exc)
        result.update(body_status="unavailable", body=None)
    return timeline


def resolve_head(cap, pr, timeline, current, complete, result):
    t0 = dt(pr["created_at"])
    pushes = [v for v in timeline if v["__typename"] == "HeadRefForcePushedEvent"]
    after = sorted((v for v in pushes if dt(v["createdAt"]) > t0), key=lambda v: v["createdAt"])
    result.update(force_push_count=len(pushes), force_push_after_creation=len(after))
    if any(dt(v["createdAt"]) == t0 for v in pushes):
        result["head_status"] = "force_push_same_second_ambiguous"
        return [], dict(current)
    tip = (after[0].get("beforeCommit") or {}).get("oid") if after else pr["head"]["sha"]
    result.update(
        tip=tip,
        head_method="first_force_push_before_all_parents" if after else "current_pr_commits_all_parents",
    )
    graph = dict(current)
    if not tip:
        result["head_status"] = "first_force_push_before_null"
        return [], graph
    if not after and complete:
        candidates = maximal(
            [sha for sha, c in current.items() if dt(c["committer"]["date"]) <= t0], graph
        )
        if not candidates:
            result["head_status"] = "no_creation_time_pr_commit"
        return candidates, graph
    todo, seen, frontier = deque([tip]), set(), []
    while todo:
        sha = todo.popleft()
        if sha in seen:
            continue
        if len(seen) >= 256:
            result["head_status"] = "bounded_graph_limit"
            return [], graph
        seen.add(sha)
        if sha not in graph:
            obj, _ = cap.request("git_commit_" + sha, pr["base"]["repo"]["url"] + "/git/commits/" + sha)
            graph[sha] = metadata(obj)
        if dt(graph[sha]["committer"]["date"]) <= t0:
            frontier.append(sha)
        else:
            todo.extend(graph[sha]["parents"])
    candidates = maximal(frontier, graph)
    if not candidates:
        result["head_status"] = "no_creation_time_ancestor"
    return candidates, graph


def select_base(cap, pr, head, current, complete, timeline):
    if complete and head in current:
        boundary = external_boundary(head, current)
        if len(boundary) == 1:
            return boundary[0], "unique_external_parent_of_head_pr_ancestors"
    changes = [v for v in timeline if v["__typename"] == "BaseRefChangedEvent"]
    if pr.get("merged") and pr.get("merge_commit_sha") and not changes:
        obj, _ = cap.request(
            "merge_commit_metadata", pr["base"]["repo"]["url"] + "/git/commits/" + pr["merge_commit_sha"]
        )
        parents = obj.get("parents", [])
        if len(parents) == 2 and parents[1]["sha"] == pr["head"]["sha"]:
            return parents[0]["sha"], "verified_normal_merge_target_parent"
    return pr["base"]["sha"], "pr_detail_base_sha"


def compare(cap, pr, base, head):
    commits, first = [], None
    for page in range(1, 1001):
        data, links = cap.request(
            "compare_" + head + "_" + str(page),
            pr["base"]["repo"]["url"] + "/compare/" + base + "..." + head,
            {"per_page": 100, "page": page},
        )
        first = data if first is None else first
        if data["total_commits"] != first["total_commits"]:
            raise ValueError("Compare total changed")
        commits.extend(data.get("commits", []))
        if not links.get("next"):
            break
    else:
        raise ValueError("Compare pagination limit")
    if len(commits) != len({c["sha"] for c in commits}) or len(commits) != first["total_commits"]:
        raise ValueError("Compare commit pagination incomplete")
    return dict(
        total_commits=first["total_commits"],
        merge_base=first["merge_base_commit"]["sha"],
        commits=commits,
        files=first.get("files"),
    )


def diff_fields(comp):
    files = comp["files"]
    if not isinstance(files, list):
        return dict(diff_status="files_unavailable", changed_files=None, additions=None, deletions=None)
    if len(files) >= 300:
        return dict(
            diff_status="files_capped",
            changed_files=300,
            changed_files_capped=True,
            additions=None,
            deletions=None,
            observed_file_additions=sum(f["additions"] for f in files),
            observed_file_deletions=sum(f["deletions"] for f in files),
        )
    return dict(
        diff_status="complete",
        changed_files=len(files),
        changed_files_capped=False,
        additions=sum(f["additions"] for f in files),
        deletions=sum(f["deletions"] for f in files),
    )


def linked_issues(cap, pr, result):
    cursor, issues, capped = None, [], False
    for page in range(1, 1001):
        after = ",after:" + json.dumps(cursor) if cursor else ""
        query = (
            "{node(id:%s){... on PullRequest{closingIssuesReferences(first:100%s)"
            "{pageInfo{hasNextPage endCursor} nodes{id number url title "
            "labels(first:100){pageInfo{hasNextPage} nodes{name}}}}}}}"
        ) % (json.dumps(pr["node_id"]), after)
        data, _ = cap.request("linked_issues_" + str(page), query=query)
        conn = data["data"]["node"]["closingIssuesReferences"]
        issues.extend(conn["nodes"])
        capped |= any(v["labels"]["pageInfo"]["hasNextPage"] for v in conn["nodes"])
        if not conn["pageInfo"]["hasNextPage"]:
            break
        nxt = conn["pageInfo"]["endCursor"]
        if not nxt or nxt == cursor:
            raise ValueError("Issue cursor stalled")
        cursor = nxt
    else:
        raise ValueError("Issue pagination limit")
    found = any(
        v["name"].casefold().replace("-", " ") == "good first issue"
        for issue in issues
        for v in issue["labels"]["nodes"]
    )
    result.update(
        linked_issues_request_status="success",
        linked_issues_status="partial_labels" if capped else "complete",
        linked_issues=issues,
        gfi_current_linked_issue=True if found else (None if capped else False),
    )


def run(cap, target):
    result = dict(
        pr_id=target["first_pr_id"],
        repo_id=target["repo_id"],
        cohort=target["cohort"],
        repository=target["repository"],
        created_at=target["first_pr_created_at"],
        url="https://github.com/" + target["repository"] + "/pull/" + target["pr_number"],
        head_status="not_recovered",
        commit_set_status="not_recovered",
        diff_status="not_attempted",
        snapshot_commits=None,
        head_sha=None,
        title=None,
        body=None,
        changed_files=None,
        additions=None,
        deletions=None,
        time_anchor="PR creation",
        collection_status="complete",
        errors=[],
    )
    try:
        pr, _ = cap.request(
            "current", "/repositories/" + target["repo_id"] + "/pulls/" + target["pr_number"]
        )
        if str(pr["id"]) != target["first_pr_id"] or pr["created_at"] != target["first_pr_created_at"]:
            raise ValueError("PR identity/time mismatch")
        result.update(
            pr_request_status="success",
            pr_author=pr.get("user"),
            current_head=pr["head"]["sha"],
            current_title=pr["title"],
            current_body=pr.get("body"),
            current_labels=pr.get("labels"),
            state=pr["state"],
            merged=pr.get("merged"),
            current_metrics={k: pr[k] for k in ("additions", "deletions", "changed_files")},
        )
    except Exception as exc:
        if isinstance(exc, InterruptedError):
            raise
        failure(result, "pr", exc)
        return finalize(result)
    timeline = initial_texts(cap, pr, result)
    current, complete = {}, False
    try:
        raw = cap.pages(pr["url"] + "/commits", "current_pr_commits")
        current = {v["sha"]: metadata(v) for v in raw}
        complete = len(raw) == len(current) == pr["commits"]
        result.update(
            current_commits_request_status="success",
            current_commit_list_status="complete" if complete else "partial",
            current_commits_expected=pr["commits"],
            current_commit_metadata=list(current.values()),
        )
    except Exception as exc:
        if isinstance(exc, InterruptedError):
            raise
        failure(result, "current_commits", exc)
    graph = dict(current)
    try:
        if timeline is not None:
            candidates, graph = resolve_head(cap, pr, timeline, current, complete, result)
            result["candidate_heads"] = candidates
            if len(candidates) == 1:
                result.update(
                    head_status="recovered", head_sha=candidates[0], head_metadata=graph[candidates[0]]
                )
            checks = []
            for sha in candidates:
                base, method = select_base(cap, pr, sha, current, complete, timeline)
                comp = compare(cap, pr, base, sha)
                checks.append((sha, base, method, comp))
            result["candidate_checks"] = [
                dict(
                    head_sha=h,
                    base_sha=b,
                    base_method=m,
                    merge_base_sha=c["merge_base"],
                    total_commits=c["total_commits"],
                )
                for h, b, m, c in checks
            ]
            usable = [
                v
                for v in checks
                if v[3]["total_commits"] > 0
                and v[3]["merge_base"] != v[0]
                and v[0] in {c["sha"] for c in v[3]["commits"]}
            ]
            if len(usable) == 1:
                sha, base, method, comp = usable[0]
                commits = [metadata(v) for v in comp["commits"]]
                result.update(
                    head_status="recovered",
                    head_sha=sha,
                    head_metadata=graph[sha],
                    base_sha=base,
                    base_method=method,
                    merge_base_sha=comp["merge_base"],
                    snapshot_commits=commits,
                    snapshot_commit_count=len(commits),
                    commit_set_status="complete",
                    comparison_request_status="success",
                )
                result.update(diff_fields(comp))
                result["files"] = [
                    {
                        k: f.get(k)
                        for k in (
                            "filename",
                            "previous_filename",
                            "status",
                            "additions",
                            "deletions",
                            "changes",
                        )
                    }
                    for f in comp["files"] or []
                ]
                if result["diff_status"] == "complete" and sha == pr["head"]["sha"]:
                    result["same_head_current_metrics_match"] = all(
                        result[k] == pr[k] for k in ("changed_files", "additions", "deletions")
                    )
            elif len(usable) > 1:
                result.update(
                    head_status="multiple_creation_candidates",
                    head_sha=None,
                    diff_status="not_attempted_ambiguous_head",
                )
            elif candidates:
                result.update(
                    head_status="candidate_has_no_pr_commits",
                    head_sha=None,
                    comparison_request_status="success",
                    diff_status="not_recovered",
                )
    except Exception as exc:
        if isinstance(exc, InterruptedError):
            raise
        failure(result, "code", exc)
        result["diff_status"] = (
            "request_failed" if isinstance(exc, RequestFailure) else "processing_unresolved"
        )
    result["head_graph_metadata"] = list(graph.values())
    try:
        linked_issues(cap, pr, result)
    except Exception as exc:
        if isinstance(exc, InterruptedError):
            raise
        failure(result, "linked_issues", exc)
    return finalize(result)


def finalize(result):
    errors = result.get("errors", [])
    if any(v["kind"] == "request_failed" and not v["permanent"] for v in errors):
        result["collection_status"] = "retryable"
    elif any(v["kind"] == "request_failed" for v in errors):
        result["collection_status"] = "unavailable"
    elif errors:
        result["collection_status"] = "processing_unresolved"
    else:
        result["collection_status"] = "complete"
    return result
