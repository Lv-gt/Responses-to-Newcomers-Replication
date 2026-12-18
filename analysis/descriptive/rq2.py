from collections import Counter, defaultdict

import re



from tables_common import *

from rq1 import commands, explicit_ai_review

CONTENTS = ("T", "T1", "T2", "T3", "P", "S")

H_CONTENT = ("H_T12", "H_T3", "H_T", "H_P", "H_S", "H_none")


def content_profiles(df, axes):
    out = []
    for key, g in groups(df, axes):
        for s in ("H", "G", "B"):
            exposed = g[g[s]]
            kinds = exposed[[f"{s}_{t}" for t in ("T", "P", "S")]].sum(axis=1)
            out.append(
                dict(
                    **key,
                    actor=s,
                    group_newcomers=len(g),
                    denominator=len(exposed),
                    **proportions(exposed, [f"{s}_{t}" for t in SUPPORTS]),
                    **{
                        f"support_types_{i}_{suffix}": int(kinds.eq(i).sum())
                        if suffix == "n"
                        else pct(kinds.eq(i).sum(), len(exposed))
                        for i in range(4)
                        for suffix in ("n", "pct")
                    },
                )
            )
    return out


def labels_by_source(df, axis, labels):
    rows = []
    for key, g in groups(df, axis):
        for label in labels:
            sources = [g[f"{src}_{label}"].to_numpy(dtype=np.int8) for src in ("H", "G", "B")]
            code = 4 * sources[0] + 2 * sources[1] + sources[2]
            n = np.bincount(code, minlength=8)
            supported = int(len(g) - n[0])
            names = {4: "only_H", 2: "only_G", 1: "only_B", 6: "H_G", 5: "H_B", 3: "G_B", 7: "H_G_B"}
            combinations = {names[k]: int(n[k]) for k in names}
            combinations.update(
                H_only=int(n[4]), automated_only=int(n[1:4].sum()), both=int(n[5:].sum())
            )
            for source, count in combinations.items():
                rows.append(
                    dict(
                        **key,
                        label=label,
                        source=source,
                        n=count,
                        all_newcomers=len(g),
                        supported=supported,
                        supported_pct=pct(supported, len(g)),
                        pct_all=pct(count, len(g)),
                        pct_supported=pct(count, supported),
                    )
                )
    return rows


def ladder_rows(df, axes):
    return [
        dict(
            **key,
            ladder=i,
            n=int(g["ladder"].eq(i).sum()),
            denominator=len(g),
            percent=pct(g["ladder"].eq(i).sum(), len(g)),
        )
        for key, g in groups(df, axes)
        for i in range(5)
    ]


def counters():
    return dict(rows=0, scores=Counter(), combined=0, zeros=Counter())


def units_content(report, df):
    detail = defaultdict(counters)
    reviews = Counter()
    reviewers = Counter()
    structures = defaultdict(counters)
    inline_counts = Counter()
    human_commands = Counter()
    summons_prs = defaultdict(set)
    genai_top = [r["account"] for r in csv_rows(OUT / "table_1_15a.csv") if r["source"] == "G"]
    expressions = {}
    for login in genai_top:
        for term in {login, login.replace("-", " ")}:
            expressions.setdefault(term.casefold(), login)
    for login, brand in (
        ("coderabbitai", "CodeRabbit"),
        ("greptile-apps", "Greptile"),
        ("sourcery-ai", "Sourcery"),
        ("qodo-code-review", "Qodo"),
        ("gemini-code-assist", "Gemini"),
        ("bito-code-review", "Bito"),
        ("cubic-dev-ai", "Cubic Dev AI"),
        ("pr-agent", "PR Agent"),
    ):
        if login in genai_top:
            expressions.setdefault(brand.casefold(), login)
    pattern = re.compile(
        "(?<![\\w-])(?:"
        + "|".join(map(re.escape, sorted(expressions, key=lambda v: (-len(v), v))))
        + ")(?![\\w-])",
        re.I,
    )
    matches = Counter()
    mention_prs = defaultdict(set)
    mention_n = 0
    for row in units():
        c, q, pid = (row["cohort"], row["quarter"], row["pr_id"])
        chosen = [u for u in row["units"]]
        have_g = any((u["source"] == "G" for u in chosen))
        review_set = set()
        found_g = False
        for u in chosen:
            s = u["source"]
            one = detail[c, s]
            one["rows"] += 1
            one["combined"] += u["body_chars"] + u["inline_chars"]
            bits = u["bits"]
            for j, label in enumerate(LABELS):
                one["scores"][label] += bool(bits & 1 << j)
            if bits == 0:
                one["zeros"]["rule_zero" if u["rule_zero"] else "luna_zero"] += 1
            if u["review"]:
                reviews[c, s, u["state"]] += 1
                review_set.add((s, u["state"]))
                review_set.add((s, "any_review"))
            if s == "G" and c == "recent":
                first = not found_g
                found_g = True
                kind = (
                    "ordinary_comment"
                    if not u["review"]
                    else "review_with_body"
                    if u["body_chars"]
                    else "review_inline_only"
                    if u["inline_lengths"]
                    else "empty_review"
                )
                target = structures[first, kind]
                target["rows"] += 1
                if u["review"]:
                    inline_counts[first] += len(u["inline_lengths"])
                for j, label in enumerate(LABELS):
                    target["scores"][label] += bool(bits & 1 << j)
            if s == "H":
                plain = u["human_body"] or ""
                cmd = commands.command_name(plain)
                ai = explicit_ai_review(plain)
                for key in (("cohort", c), ("quarter", q)):
                    human_commands[key, "units"] += 1
                    human_commands[key, "commands"] += bool(cmd)
                    human_commands[key, "explicit_ai_review"] += ai
                    if ai:
                        summons_prs[key].add(pid)
                matched = pattern.search(plain)
                if matched:
                    matches[have_g] += 1
                    mention_prs[have_g].add(pid)
                    mention_n += 1
        for s, state in review_set:
            reviewers[c, s, state] += 1
    unit_rows = []
    reviews_rows = []
    for c in COHORTS:
        g = df[df["cohort"] == c]
        all_chars = sum((detail[c, s]["combined"] for s in SUBJECTS))
        for s in SUBJECTS:
            obj = detail[c, s]
            subt = g[g[s]]
            n = obj["rows"]
            zero = obj["zeros"]["rule_zero"] + obj["zeros"]["luna_zero"]
            row = dict(
                cohort=c,
                actor=s,
                units=n,
                responded_newcomers=len(subt),
                mean_units_per_responded=sure_float(subt[f"{s}_n"].mean()),
                median_units_per_responded=sure_float(subt[f"{s}_n"].median()),
                chars_body_and_retained_inline=obj["combined"],
                all_chars=all_chars,
                chars_pct=pct(obj["combined"], all_chars),
                no_label_n=zero,
                no_label_pct=pct(zero, n),
                **{
                    f"{k}_{tail}": obj["zeros"][k] if tail == "n" else pct(obj["zeros"][k], n)
                    for k in ("rule_zero", "luna_zero")
                    for tail in ("n", "pct")
                },
            )
            row.update({k + "_pct": pct(obj["scores"][k], n) for k in LABELS})
            unit_rows.append(row)
            if s != "U":
                for state in ("APPROVED", "CHANGES_REQUESTED", "COMMENTED", "any_review"):
                    total = (
                        sum((v for (cc, ss, st), v in reviews.items() if cc == c and ss == s))
                        if state == "any_review"
                        else reviews[c, s, state]
                    )
                    count = reviewers[c, s, state]
                    reviews_rows.append(
                        dict(
                            cohort=c,
                            actor=s,
                            review_state=state,
                            units=total,
                            newcomers_with_review=count,
                            all_newcomers=len(g),
                            pct_newcomers=pct(count, len(g)),
                        )
                    )
    report.table("2.2", unit_rows)
    report.table("2.3", reviews_rows)
    structs = []
    for first in (False, True):
        for kind in ("ordinary_comment", "review_with_body", "review_inline_only", "empty_review"):
            obj = structures[first, kind]
            n = obj["rows"]
            structs.append(
                dict(
                    first_G=first,
                    kind=kind,
                    count=n,
                    measure="parent_unit",
                    **{k + "_pct": pct(obj["scores"][k], n) for k in LABELS},
                )
            )
        structs.append(
            dict(
                first_G=first,
                kind="linked_inline_part",
                measure="text_component",
                count=inline_counts[first],
                **{k + "_pct": None for k in LABELS},
            )
        )
    report.table("2.4", structs)
    commands_rows = []
    for key in sorted({g for g, _ in human_commands}):
        n = human_commands[key, "units"]
        commands_rows.append(
            dict(
                level=key[0],
                period=key[1],
                human_units=n,
                commands=human_commands[key, "commands"],
                command_pct=pct(human_commands[key, "commands"], n),
                explicit_ai_reviews=human_commands[key, "explicit_ai_review"],
                explicit_ai_newcomers=len(summons_prs[key]),
            )
        )
    report.table("2.5", commands_rows)
    wordlist = [dict(term=k, reference_account=v) for k, v in sorted(expressions.items())]
    report.table("2.13a", wordlist)
    rows = []
    for flag, g in df.groupby("G"):
        n = int(g["H_n"].sum())
        with_h = int(g["H"].sum())
        rows.append(
            dict(
                G=int(flag),
                matched_units=matches[flag],
                human_units=n,
                human_unit_match_pct=pct(matches[flag], n),
                matched_newcomers=len(mention_prs[flag]),
                newcomers=len(g),
                newcomers_with_H=with_h,
                matched_newcomer_pct=pct(len(mention_prs[flag]), len(g)),
            )
        )
    report.table("2.13", rows)


def decomposition(report, df, models):
    result = []
    historical = df[df["cohort"] == "historical"]
    recent = df[df["cohort"] == "recent"]
    for source, labels in (
        ("H", ("T", "T1", "T2", "T12", "T3", "P", "S", "none")),
        ("B", ("T", "P", "S", "none")),
    ):
        hcover = historical[source].mean()
        rcover = recent[source].mean()
        for label in labels:
            y = f"{source}_{label}"
            h = historical[y].mean()
            r = recent[y].mean()
            h_cond = h / hcover
            r_cond = r / rcover
            effect = (rcover - hcover) * (h_cond + r_cond) / 2
            change = (r_cond - h_cond) * (hcover + rcover) / 2
            result.append(
                dict(
                    source=source,
                    label=label,
                    historical_n=int(historical[y].sum()),
                    recent_n=int(recent[y].sum()),
                    historical_denominator=len(historical),
                    recent_denominator=len(recent),
                    historical_responded=int(historical[source].sum()),
                    recent_responded=int(recent[source].sum()),
                    historical_pct=100 * h,
                    recent_pct=100 * r,
                    historical_given_response_pct=100 * h_cond,
                    recent_given_response_pct=100 * r_cond,
                    change_pp=100 * (r - h),
                    coverage_pp=100 * effect,
                    content_pp=100 * change,
                )
            )
            models.m1("2.9a", df, [y], f"{source}:all")
            models.m1("2.9a", df[df[source]], [y], f"{source}:responded")
    report.table("2.9", result)
    report.table("2.9a", models.for_table("2.9a"))


def human_depth(report, df, models):
    h = df[df["H"]]
    rows = []
    for key, g in groups(h, ("cohort",)):
        hn = int(g["H_T"].sum())
        t3 = int(g["H_T3"].sum())
        rows.append(
            dict(
                **key,
                denominator=len(g),
                human_units_mean=g["H_n"].mean(),
                human_units_median=g["H_n"].median(),
                human_accounts_mean=g["H_distinct"].mean(),
                two_plus_n=int(g["H_2plus"].sum()),
                two_plus_pct=pct(g["H_2plus"].sum(), len(g)),
                span_hours_median=g["human_span_hours"].median(),
                T3_n=t3,
                received_H_T=hn,
                T3_among_T_pct=pct(t3, hn),
            )
        )
    report.table("2.10", rows)
    recent = h[h["recent"] == 1]
    group_rows = []
    for split in ("G", "G_T"):
        for key, g in groups(recent, (split,)):
            group_rows.append(
                dict(
                    grouping=split,
                    level=int(key[split]),
                    denominator=len(g),
                    human_units_mean=g["H_n"].mean(),
                    H_first_hours_median=g["H_first_hours"].median(),
                    **proportions(g, H_CONTENT),
                )
            )
    report.table("2.11", group_rows)
    models.m2("2.11a", recent, [*H_CONTENT, "H_n", "H_first_hours"], ["G", "G_1h"], "H=1")
    report.table("2.11a", models.for_table("2.11a"))
    both = recent[recent["G"]]
    delays = both["H_first_hours"] - both["G_first_hours"]
    n = int(delays.gt(0).sum())
    report.table(
        "2.11b",
        [
            dict(
                H_and_G=len(both),
                G_before_H=n,
                percentage=pct(n, len(both)),
                time_ties=int(delays.eq(0).sum()),
                median_H_minus_G_hours=delays.median(),
                median_gap_when_G_first_hours=delays[delays > 0].median(),
            )
        ],
    )


def main():
    df = load()
    report = Report()
    models = Models()
    report.table("2.1", content_profiles(df, ("cohort",)))
    units_content(report, df)
    rows = labels_by_source(df, ("cohort",), CONTENTS)
    report.table("2.6", rows)
    report.table("2.6a", labels_by_source(df, ("quarter",), ("T",)))
    outcomes = []
    for key, g in groups(df, ("cohort",)):
        fields = {
            "no_any_support": ~g["any_support"],
            "no_human_support": ~(g["H_T"] | g["H_P"] | g["H_S"]),
            "no_technical": ~g["any_T"],
            "automated_only_technical": g["auto_only_T"],
        }
        outcomes.append(
            dict(
                **key,
                denominator=len(g),
                **{
                    k + suffix: int(v.sum()) if suffix == "_n" else pct(v.sum(), len(g))
                    for k, v in fields.items()
                    for suffix in ("_n", "_pct")
                },
            )
        )
    report.table("2.7", outcomes)
    hist_and_recent = ladder_rows(df, ("cohort",)) + ladder_rows(df, ("quarter",))
    recent = df[df["recent"] == 1].copy()
    recent["agent_group"] = recent["agent"].map({0: "0", 1: "1"}).fillna("unknown")
    report.table(
        "2.8",
        hist_and_recent
        + ladder_rows(recent, ("G",))
        + ladder_rows(recent[recent["agent"].notna()], ("agent_group",)),
    )
    decomposition(report, df, models)
    human_depth(report, df, models)
    report.table("2.12a", content_profiles(recent, ("agent_group",)))
    report.table("2.12b", labels_by_source(recent, ("agent_group",), ("T",)))
    report.table("2.12c", ladder_rows(recent, ("agent_group",)))
    models.m1("2.14", df, ["any_T", "auto_only_T", "B_T", "B_P", "B_S", "G_T"])
    report.table("2.14", models.for_table("2.14"))
    write_csv("models_rq2.csv", models.rows)


if __name__ == "__main__":
    main()
