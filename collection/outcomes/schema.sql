CREATE TABLE targets (
    pr_id TEXT PRIMARY KEY, repo INTEGER NOT NULL, repository TEXT NOT NULL,
    node TEXT, number INTEGER NOT NULL, author TEXT NOT NULL, cohort TEXT NOT NULL,
    created INTEGER NOT NULL, end115 INTEGER NOT NULL, batch TEXT NOT NULL
);
CREATE INDEX target_pair ON targets(repo, author, created);
CREATE TABLE state_jobs (
    pr_id TEXT PRIMARY KEY, status TEXT NOT NULL DEFAULT 'pending', cursor TEXT,
    route TEXT NOT NULL DEFAULT 'node', pages INTEGER NOT NULL DEFAULT 0,
    merged_at INTEGER, closed_at INTEGER, author_login TEXT, checked TEXT, detail TEXT
);
CREATE TABLE pr_state_events (
    pr_id TEXT NOT NULL, source TEXT NOT NULL, event_id TEXT NOT NULL,
    event_type TEXT NOT NULL, event_at INTEGER NOT NULL, event_order INTEGER NOT NULL, actor_id TEXT, actor_login TEXT,
    PRIMARY KEY(pr_id, source, event_id)
);
CREATE TABLE repo_jobs (
    repo INTEGER PRIMARY KEY, repository TEXT NOT NULL, node TEXT, low INTEGER NOT NULL,
    high INTEGER NOT NULL, status TEXT NOT NULL DEFAULT 'pending', cursor TEXT,
    last_seen INTEGER, pages INTEGER NOT NULL DEFAULT 0, unknown_authors INTEGER NOT NULL DEFAULT 0,
    checked TEXT, detail TEXT
);
CREATE TABLE followup_prs (
    first_pr_id TEXT NOT NULL, repo INTEGER NOT NULL, author TEXT NOT NULL,
    followup_pr_number INTEGER NOT NULL, followup_pr_id TEXT, node TEXT,
    followup_created_at INTEGER NOT NULL, followup_merged_at INTEGER,
    metadata_status TEXT NOT NULL DEFAULT 'pending', source TEXT NOT NULL,
    PRIMARY KEY(first_pr_id, followup_pr_number)
);
CREATE INDEX followup_metadata ON followup_prs(metadata_status, repo, followup_pr_number);
CREATE VIEW usable_state_events AS
SELECT e.* FROM pr_state_events e JOIN state_jobs j USING(pr_id)
WHERE e.source='github' AND j.status='complete';
CREATE VIEW collection_coverage AS
SELECT t.pr_id, t.end115, s.status AS state_status, s.checked AS state_checked,
       CASE WHEN s.status='complete' THEN t.end115 END AS state_covered_through,
       CASE WHEN r.status='complete' THEN 'github_complete'
            ELSE coalesce(r.status,'pending') END AS followup_status,
       CASE WHEN r.status='complete' THEN t.end115 END AS followup_covered_through,
       r.checked AS followup_checked
FROM targets t JOIN state_jobs s USING(pr_id) LEFT JOIN repo_jobs r USING(repo);
