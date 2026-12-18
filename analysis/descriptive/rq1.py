from collections import Counter, defaultdict


from statistics import median

from scipy.stats import spearmanr

from tables_common import *

import sys

sys.path.insert(0, str(OUT.parents[1] / "responder_classification"))

import classify as actors
import commands

REPO_METRICS = ("H", "B", *(f"config_{i}" for i in range(1, 6)), "H_24h", "state_merged")


def coverage(report, df):
    rows = [dict(**key, newcomers=len(g), **proportions(g, EXPOSURE_KEYS)) for key, g in periods(df)]
    report.table("1.1", rows)
    configs = []
    for row, g in periods(df):
        for kind, kinds in [("config5", range(1, 6)), ("config8", range(8))]:
            for cat in kinds:
                n = int(g[kind].eq(cat).sum())
                configs.append(
                    dict(
                        **row,
                        scheme=kind,
                        configuration=cat,
                        newcomers=len(g),
                        n=n,
                        percent=pct(n, len(g)),
                        only_U=int(g["only_U"].sum()) if kind == "config5" and cat == 1 else None,
                    )
                )
    report.table("1.2", configs)
    config_change = []
    for i in range(1, 6):
        p = {
            r["period"]: r["percent"]
            for r in configs
            if r["level"] == "cohort" and r["scheme"] == "config5" and (r["configuration"] == i)
        }
        config_change.append(
            dict(
                config5=i,
                historical=p["historical"],
                recent=p["recent"],
                change_pp=p["recent"] - p["historical"],
            )
        )
    report.table("1.2a", config_change)


def unit_accounts():
    humans_by_repo = defaultdict(Counter)
    humans_by_group = defaultdict(set)
    human_pairs = Counter()
    bot = defaultdict(lambda: dict(repo=set(), quarter=set(), first=[], units=0, t=0, bits=Counter()))
    g_pairs = defaultdict(list)
    handoff = {}
    command_by_pr = {}
    for p in units(("pr_id", "repo_id", "cohort", "quarter", "created_epoch", "units")):
        pid, c, q, rid = (p["pr_id"], p["cohort"], p["quarter"], p["repo_id"])
        kept = [u for u in p["units"]]
        hs = [u for u in kept if u["source"] == "H"]
        if kept:
            seconds = kept[0]["seconds"]
            later = next((u["seconds"] for u in hs if u["seconds"] > seconds), None)
            handoff[pid] = (later - seconds) / 3600 if later is not None else None
        hits = Counter((u["actor"] for u in hs if u["actor"]))
        humans_by_repo[c, rid].update(hits)
        for key in ((c,), (q,), (rid, q)):
            humans_by_group[key].update(hits)
            human_pairs[key] += len(hits)
        by_bot = defaultdict(list)
        for u in kept:
            if u["source"] in ("G", "B") and u["actor"]:
                by_bot[u["source"], u["actor"]].append(u)
        g_index = [u for u in kept if u["source"] == "G"]
        if g_index:
            first_g = g_index[0]["seconds"]
            command_by_pr[pid] = any(
                (u["seconds"] < first_g and explicit_ai_review(u["human_body"]) for u in hs)
            )
        for (s, actor), rows in by_bot.items():
            dest = bot[s, actor]
            dest["repo"].add(rid)
            dest["quarter"].add(q)
            dest["first"].append(rows[0]["seconds"] / 3600)
            dest["units"] += len(rows)
            dest["t"] += sum((bool(u["bits"] & 7) for u in rows))
            for j, label in enumerate(LABELS):
                dest["bits"][label] += sum((bool(u["bits"] & 1 << j) for u in rows))
            if s == "G":
                g_pairs[actor].append((pid, rid, q, rows[0]["seconds"]))
    return (humans_by_repo, humans_by_group, human_pairs, bot, g_pairs, handoff, command_by_pr)


def explicit_ai_review(body):
    match = commands.MENTION_TRIGGER.match(body or "")
    return bool(
        match
        and match[2].lower() == "review"
        and (actors.normalize_login(match[1]) in actors.GENAI_LOGINS)
    )


def actor_volume(report, df, repo_accounts, accounts, pairs):
    rows = []
    for key, g in periods(df):
        period = (key["period"],)
        unique = len(accounts[period])
        item = dict(
            **key,
            newcomers=len(g),
            human_responded=int(g["H"].sum()),
            human_accounts=unique,
            newcomers_per_human_account=pairs[period] / unique if unique else None,
        )
        for s in ("H", "G", "B"):
            item[s + "_units"] = int(g[s + "_n"].sum())
            item[s + "_units_per_newcomer"] = float(g[s + "_n"].mean())
        rows.append(item)
    report.table("1.3", rows)
    results = []
    for key, g in groups(df, ("cohort",)):
        c = key["cohort"]
        repo_rows = []
        for rid, repo in g.groupby("repo_id"):
            account = repo_accounts[c, rid]
            n = len(account)
            n_events = sum(account.values())
            first = account.most_common(3)
            n_pairs = pairs[c, rid] if (c, rid) in pairs else None
            n_pairs = int(repo["H_distinct"].sum()) if n_pairs is None else n_pairs
            repo_rows.append(
                (
                    n,
                    n_pairs / n if n else None,
                    pct(first[0][1], n_events) if n_events else None,
                    pct(sum((v for _, v in first)), n_events),
                )
            )
        a_values = [[r[i] for r in repo_rows if r[i] is not None] for i in range(4)]
        results.append(
            dict(
                **key,
                repositories=len(repo_rows),
                repositories_with_humans=len(a_values[1]),
                median_accounts=median(a_values[0]),
                median_newcomers_per_account=median(a_values[1]),
                median_top1_share_pct=median(a_values[2]),
                median_top3_share_pct=median(a_values[3]),
            )
        )
    report.table("1.3a", results)
    report.table(
        "1.4",
        [
            dict(
                **key,
                newcomers=len(g),
                H_lower_n=int(g["H"].sum()),
                H_lower_pct=pct(g["H"].sum(), len(g)),
                H_upper_n=int((g["H"] | g["U"]).sum()),
                H_upper_pct=pct((g["H"] | g["U"]).sum(), len(g)),
            )
            for key, g in groups(df, ("cohort",))
        ],
    )


def state_and_latency(report, df, handoff):
    state = []
    actor = []
    first = []
    crossing = []
    for key, g in groups(df, ("cohort",)):
        merged = g[g["state_merged"]]
        none = merged[~merged["H_first_hours"].lt(merged["terminal31_hours"])]
        g_before_merge = int(none["G_first_hours"].lt(none["terminal31_hours"]).sum())
        state.append(
            dict(
                **key,
                merged=len(merged),
                no_H=len(none),
                no_H_pct=pct(len(none), len(merged)),
                no_H_with_G=g_before_merge,
                G_within_no_H_pct=pct(g_before_merge, len(none)),
                human_touched=int((g["H"] | g["nonauthor_human_terminal"]).sum()),
                denominator=len(g),
                human_touched_pct=pct((g["H"] | g["nonauthor_human_terminal"]).sum(), len(g)),
            )
        )
        for outcome, field in (("merged", "merged_actor_class"), ("closed", "closed_actor_class")):
            sub = merged if outcome == "merged" else g[g["state31"].str.startswith("closed_by")]
            for typ in (*SUBJECTS, "missing"):
                count = int(sub[field].eq(typ).sum() if typ != "missing" else sub[field].isna().sum())
                actor.append(
                    dict(
                        **key,
                        terminal=outcome,
                        actor=typ,
                        n=count,
                        denominator=len(sub),
                        percent=pct(count, len(sub)),
                    )
                )
    report.table("1.5a", state)
    report.table("1.5b", actor)
    report.table("1.5c", [dict(status="跳过", missing="冻结回应单元没有 author_association")])
    first_content = []
    for key, g in periods(df):
        n_answer = int(g["answered"].sum())
        for s in SUBJECTS:
            sub = g[g["first_source"] == s]
            first.append(
                dict(
                    **key,
                    first_source=s,
                    n=len(sub),
                    all_newcomers=len(g),
                    answered=n_answer,
                    pct_all=pct(len(sub), len(g)),
                    pct_answered=pct(len(sub), n_answer),
                )
            )
            bits = sub["first_label_bits"].fillna(0).astype(int)
            for label, mask in [("T", 7), ("P", 8), ("S", 16), ("no_label", 0)]:
                n = int((bits.eq(0) if mask == 0 else (bits & mask).ne(0)).sum())
                first_content.append(
                    dict(
                        **key,
                        first_source=s,
                        label=label,
                        n=n,
                        denominator=len(sub),
                        percent=pct(n, len(sub)),
                    )
                )
    report.table("1.6", first)
    report.table("1.6a", first_content)
    timeline = []
    quantiles = []
    np.geomspace(1 / 3600, 744, 60)
    for key, g in groups(df, ("cohort",)):
        for endpoint in ENDPOINTS:
            v = np.sort(g[endpoint + "_latency"].dropna().to_numpy())
            for hours, title in TIME_LIMITS:
                n = int(np.searchsorted(v, hours, side="left"))
                timeline.append(
                    dict(
                        **key,
                        event=endpoint,
                        window=title,
                        hours=hours,
                        n=n,
                        denominator=len(g),
                        percent=pct(n, len(g)),
                    )
                )
            qs = np.quantile(v, [0.1, 0.25, 0.5, 0.75, 0.9])
            quantiles.append(
                dict(
                    **key,
                    event=endpoint,
                    denominator=len(v),
                    **dict(zip(("p10", "p25", "median", "p75", "p90"), qs)),
                )
            )
    report.table("1.7a", timeline)
    report.table("1.7b", quantiles)
    relays = []
    for key, g in groups(df[df["first_source"].isin(["H", "G", "B"])], ("cohort", "first_source")):
        delays = [handoff[p] for p in g["pr_id"] if handoff[p] is not None]
        relays.append(
            dict(
                **key,
                denominator=len(g),
                later_H_n=len(delays),
                later_H_pct=pct(len(delays), len(g)),
                delay_median_hours=median(delays) if delays else None,
                **proportions(g, [f"state_{s}" for s in STATES]),
            )
        )
    report.table("1.8", relays)
    for key, g in groups(df, ("cohort",)):
        for b in ("all", 0, 1):
            sub = g if b == "all" else g[g["B"] == bool(b)]
            cells = {
                f"h{h}g{g_}": int(((sub["H"] == h) & (sub["G"] == g_)).sum())
                for h in (0, 1)
                for g_ in (0, 1)
            }
            crossing.append(
                dict(
                    **key,
                    B=b,
                    denominator=len(sub),
                    **cells,
                    H_given_G1_pct=pct(cells["h1g1"], cells["h0g1"] + cells["h1g1"]),
                    H_given_G0_pct=pct(cells["h1g0"], cells["h0g0"] + cells["h1g0"]),
                )
            )
    report.table("1.9", crossing)


def repository_tables(report, df):
    repos = df.groupby(["repo_id", "cohort"], sort=True).agg(
        n=("pr_id", "size"), G=("G", "mean"), **{m: (m, "mean") for m in REPO_METRICS}
    )
    counts = repos["n"].unstack()
    eligible = counts.index[(counts >= 30).all(axis=1)]
    excluded = counts.drop(index=eligible)
    report.table(
        "1.11a",
        [
            dict(
                scope=scope,
                repositories=len(sub),
                historical_newcomers=int(sub["historical"].sum()),
                recent_newcomers=int(sub["recent"].sum()),
            )
            for scope, sub in [("included", counts.loc[eligible]), ("excluded", excluded)]
        ],
    )
    annual = repos.loc[eligible]
    recent = annual.xs("recent", level="cohort")
    historical = annual.xs("historical", level="cohort")
    labels = np.select(
        [recent["G"].eq(0), recent["G"].le(0.1), recent["G"].le(0.5)],
        ["0", "(0,10%]", "(10%,50%]"],
        default=">50%",
    )
    categories = []
    for label in ("0", "(0,10%]", "(10%,50%]", ">50%"):
        h, r = (historical.loc[labels == label], recent.loc[labels == label])
        for metric in REPO_METRICS:
            for method in ("pooled", "repository_mean"):
                hist = (
                    float(np.average(h[metric], weights=h["n"]))
                    if method == "pooled" and len(h)
                    else h[metric].mean()
                )
                rec = (
                    float(np.average(r[metric], weights=r["n"]))
                    if method == "pooled" and len(r)
                    else r[metric].mean()
                )
                categories.append(
                    dict(
                        group=label,
                        method=method,
                        metric=metric,
                        repositories=len(r),
                        historical_newcomers=int(h["n"].sum()),
                        recent_newcomers=int(r["n"].sum()),
                        increase_pct=pct(r["n"].sum() - h["n"].sum(), h["n"].sum()),
                        historical_pct=100 * hist,
                        recent_pct=100 * rec,
                        difference_pp=100 * (rec - hist),
                    )
                )
    report.table("1.11", categories)
    growth = (recent["n"] / historical["n"] - 1).sort_index().sort_values(kind="stable")
    hdiff = recent["H"] - historical["H"]
    load = []
    for i, part in enumerate(np.array_split(growth.index.to_numpy(), 3), 1):
        h, r = (historical.loc[part], recent.loc[part])
        p0 = np.average(h["H"], weights=h["n"])
        p1 = np.average(r["H"], weights=r["n"])
        load.append(
            dict(
                tertile=i,
                repositories=len(part),
                growth_min_pct=100 * growth.loc[part].min(),
                growth_max_pct=100 * growth.loc[part].max(),
                historical_pct=100 * p0,
                recent_pct=100 * p1,
                change_pp=100 * (p1 - p0),
                repository_mean_change_pp=100 * hdiff.loc[part].mean(),
            )
        )
    report.table("1.12a", load)
    report.table(
        "1.12b",
        [
            dict(
                x=label, y="H 覆盖率变化", n=len(hdiff), rho=float(stat.statistic), p=float(stat.pvalue)
            )
            for label, x in [
                ("新人数对数增幅", np.log(recent["n"] / historical["n"])),
                ("近期 G 覆盖率", recent["G"]),
            ]
            for stat in [spearmanr(x, hdiff)]
        ],
    )
    return hdiff


def profiles_and_models(report, df, models):
    recent = df[df["recent"] == 1]
    models.m2(
        "1.10",
        recent,
        ["H", "H_24h", "H_7d", "H_2plus", "model_state_merged", "model_state_open"],
        ["G", "G_1h"],
    )
    models.m2("1.10", recent[recent["H"]], ["log_H_time"], ["G", "G_1h"], "H=1")
    report.table("1.10", models.for_table("1.10"))
    bands = {
        "NoPrior": df["NoPrior"].astype(int).astype(str),
        "prior_merged": pd.cut(
            df["prior_merged_prs"], [-0.1, 0, 9, np.inf], labels=["0", "1–9", "≥10"]
        ).astype("string"),
        "account_age": pd.cut(
            df["account_age_days"],
            [-0.1, 365, 1825, np.inf],
            labels=["<1年", "1–5年", ">5年"],
            right=False,
        ).astype("string"),
        "agent": df["agent"].map({0: "0", 1: "1"}).fillna("unknown"),
    }
    bands["account_age"] = bands["account_age"].mask(df["account_age_days"] == 1825, "1–5年")
    descriptions = []
    for field, series in bands.items():
        data = (
            df.assign(stratum=series.fillna("unknown"))
            if field != "agent"
            else recent.assign(stratum=series)
        )
        for key, g in groups(data, ("cohort", "stratum")):
            descriptions.append(
                dict(
                    variable=field,
                    **key,
                    denominator=len(g),
                    **proportions(g, ["H", "G", "H_T", "H_24h", *(f"config_{i}" for i in range(1, 6))]),
                )
            )
    report.table("1.13a", descriptions)
    base = ["NoPrior", "log_prior_prs", "log_prior_merged_prs", "log_account_age_days"]
    inter = [k + "_x_recent" for k in base]
    data = df.assign(**{key: df[k] * df["recent"] for key, k in zip(inter, base)})
    contrasts = {}
    for k, v in zip(base, inter):
        contrasts[k + "_historical"] = {k: 1}
        contrasts[k + "_recent"] = {k: 1, v: 1}
        contrasts[k + "_interaction"] = {v: 1}
    models.record(
        "1.13b",
        "OLS_interaction",
        "cohorts",
        data,
        "H",
        base + inter,
        [("repo_id", "cohort"), ("quarter",)],
        contrasts=contrasts,
    )
    report.table("1.13b", models.for_table("1.13b"))
    models.m2(
        "1.14",
        recent,
        ["H", "G", "config_3", "H_T", "H_T3", "H_S", "G_T", "B_P", "H_24h", "model_state_merged"],
        ["agent"],
    )
    report.table("1.14", models.for_table("1.14"))


def bot_repositories(report, df, bot):
    top = []
    for s in ("G", "B"):
        names = sorted((k for k in bot if k[0] == s), key=lambda k: (-len(bot[k]["first"]), k[1]))[:20]
        for rank, key in enumerate(names, 1):
            meta = bot[key]
            max_labels = sorted(meta["bits"], key=lambda k: (-meta["bits"][k], k))
            top.append(
                dict(
                    source=s,
                    rank=rank,
                    account=key[1],
                    repos=len(meta["repo"]),
                    newcomers=len(meta["first"]),
                    units=meta["units"],
                    first_quarter=min(meta["quarter"]),
                    median_first_hours=median(meta["first"]),
                    T_units=meta["t"],
                    T_pct=pct(meta["t"], meta["units"]),
                    highest_label=max_labels[0] if s == "B" else None,
                    highest_label_pct=pct(meta["bits"][max_labels[0]], meta["units"])
                    if s == "B"
                    else None,
                )
            )
    report.table("1.15a", top)
    by_repo = (
        df[df["recent"] == 1]
        .groupby(["repo_id", "repository"])
        .agg(newcomers=("pr_id", "size"), G_n=("G", "sum"))
        .reset_index()
    )
    by_repo["G_pct"] = 100 * by_repo["G_n"] / by_repo["newcomers"]
    repo_rows = by_repo.to_dict("records")
    report.table("1.15b", repo_rows)
    totals = int(by_repo["G_n"].sum())
    quant = by_repo["G_pct"].quantile([0, 0.1, 0.25, 0.5, 0.75, 0.9, 1])
    report.table(
        "1.15c",
        [
            dict(
                repositories=len(by_repo),
                with_G=int(by_repo["G_n"].gt(0).sum()),
                G_newcomers=totals,
                top10_n=int(by_repo["G_n"].nlargest(10).sum()),
                top10_pct=pct(by_repo["G_n"].nlargest(10).sum(), totals),
                top50_n=int(by_repo["G_n"].nlargest(50).sum()),
                top50_pct=pct(by_repo["G_n"].nlargest(50).sum(), totals),
                **{f"coverage_q{q}": v for q, v in quant.items()},
            )
        ],
    )
    return [r["account"] for r in top if r["source"] == "G"]


def bot_activation(report, df, g_pairs, top, commands_by_pr):
    totals = df.groupby(["repo_id", "quarter"]).size()
    account_groups = defaultdict(set)
    from_accounts = []
    for account in top:
        first = g_pairs[account]
        per = Counter(((repo, q) for _, repo, q, _ in first))
        for pid, repo, q, _ in first:
            key = (repo, q)
            if totals[key] < 10:
                continue
            f = per[key] / totals[key]
            band = "<20%" if f < 0.2 else "20%–<80%" if f < 0.8 else "≥80%"
            account_groups[account, band].add(pid)
        eligible = sum((len(v) for (name, _), v in account_groups.items() if name == account))
        for band in ("<20%", "20%–<80%", "≥80%"):
            n = len(account_groups[account, band])
            from_accounts.append(
                dict(
                    account=account,
                    band=band,
                    all_responded=len(first),
                    n=n,
                    denominator=eligible,
                    excluded_small_repo_quarter=len(first) - eligible,
                    percent=pct(n, eligible),
                )
            )
    report.table("1.16a", from_accounts)
    invokes = defaultdict(set)
    for pid, called in commands_by_pr.items():
        invokes[str(called)].add(pid)
    report.table(
        "1.16c",
        [
            dict(
                invoked=k,
                n=len(v),
                denominator=len(commands_by_pr),
                percent=pct(len(v), len(commands_by_pr)),
            )
            for k, v in sorted(invokes.items())
        ],
    )
    indexed = df.set_index("pr_id")
    profiles = []
    for grouping, items in [
        ("coverage", account_groups),
        ("invocation", {("all", k): v for k, v in invokes.items()}),
    ]:
        if not items:
            continue
        for (account, category), ids in sorted(items.items()):
            sub = indexed.loc[list(ids)]
            known = sub["agent"].notna().sum()
            agents = int(sub["agent"].eq(1).sum())
            profiles.append(
                dict(
                    grouping=grouping,
                    account=account,
                    category=category,
                    n=len(sub),
                    agent1_n=agents,
                    known_agent=int(known),
                    agent1_pct_known=pct(agents, known),
                    **proportions(sub, ["H", *(f"state_{s}" for s in STATES)]),
                )
            )
    report.table("1.16d", profiles)


def finish_tables(report, df, models, hdiff, human_accounts):
    outcomes = []
    for key, g in groups(df, ("cohort", "config5")):
        terminal = g["terminal31_hours"].dropna()
        outcomes.append(
            dict(
                **key,
                newcomers=len(g),
                terminal_count=len(terminal),
                terminal_median_hours=terminal.median(),
                **proportions(g, [f"state_{s}" for s in STATES]),
            )
        )
    report.table("1.17", outcomes)
    models.m1(
        "1.18",
        df,
        [
            "answered",
            "H",
            "G",
            "B",
            *(f"config_{i}" for i in range(1, 6)),
            *(f"model_state_{s}" for s in STATES if s != "unknown"),
            "state_unknown",
            *(s + "_24h" for s in ENDPOINTS),
        ],
    )
    report.table("1.18", models.for_table("1.18"))
    report.table(
        "1.18a",
        [
            dict(
                repositories=len(hdiff),
                q25_pp=100 * hdiff.quantile(0.25),
                median_pp=100 * hdiff.median(),
                q75_pp=100 * hdiff.quantile(0.75),
                declining_n=int(hdiff.lt(0).sum()),
                declining_pct=pct(hdiff.lt(0).sum(), len(hdiff)),
            )
        ],
    )
    df = df.assign(agent1=df["agent"].eq(1))
    grouped = df.groupby(["repo_id", "repository", "cohort", "quarter"], sort=True)
    sums = grouped[
        ["H", "G", "B", *(f"config_{i}" for i in range(1, 6)), "H_n", "H_24h", "state_merged", "agent1"]
    ].sum()
    sums["newcomers"] = grouped.size()
    result = sums.reset_index()
    result["human_accounts"] = [
        len(human_accounts[r, q]) if (r, q) in human_accounts else 0
        for r, q in zip(result["repo_id"], result["quarter"])
    ]
    write_csv("repo_quarter_panel.csv", result.to_dict("records"))


def main():
    frame = load()
    report = Report()
    models = Models()
    coverage(report, frame)
    repo_accounts, accounts, pairs, bot, g_pairs, handoff, summons = unit_accounts()
    actor_volume(report, frame, repo_accounts, accounts, pairs)
    state_and_latency(report, frame, handoff)
    hdiff = repository_tables(report, frame)
    profiles_and_models(report, frame, models)
    top = bot_repositories(report, frame, bot)
    bot_activation(report, frame, g_pairs, top, summons)
    finish_tables(report, frame, models, hdiff, accounts)
    write_csv("models_rq1.csv", models.rows)


if __name__ == "__main__":
    main()
