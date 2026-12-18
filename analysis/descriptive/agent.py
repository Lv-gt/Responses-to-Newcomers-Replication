import json
from tables_common import within_fit, load, OUT

d = load().set_index("pr_id")
r = d[d.recent.eq(1)]


def change(f):
    return next(within_fit(f, "H", ["recent"], [("repo_id",)]))


out = dict(all_repos=change(d), excluding_identified_agent=change(d[~(d.agent.eq(1) & d.recent.eq(1))]))
k = r[r.agent.notna() & r.H].copy()
k["tech"] = k["H_T"]
k["social"] = k["H_S"]
k["process"] = k["H_P"]
out = {"reach": out}

controls = ["agent", "log_account_age_days", "log_prior_prs", "log_prior_merged_prs", "NoPrior"]
known = r.dropna(subset=controls)
technical = known[known["any_T"]]
for col, f in [("tech", k), ("social", k), ("process", k),
               ("G_T", known[known["G"]]), ("auto_only_T", technical)]:
    row = {}
    for agentflag, g in f.groupby("agent"):
        row[str(int(agentflag))] = {
            "eligible": len(g),
            "positive": int(g[col].sum()),
            "pct": 100 * g[col].mean(),
        }
    row["adjusted"] = next(
        within_fit(
            f,
            col,
            ["agent", "log_account_age_days", "log_prior_prs", "log_prior_merged_prs", "NoPrior"],
            [("repo_id", "quarter")],
            raw_group="agent",
        )
    )
    out[col] = row
    print(
        col,
        row["1"],
        row["0"],
        [round(100 * row["adjusted"][z], 4) for z in ["coefficient", "CI95_low", "CI95_high"]],
        row["adjusted"].get("p"),
    )
(OUT / "agent.json").write_text(json.dumps(out, indent=2, default=float), "utf8")
