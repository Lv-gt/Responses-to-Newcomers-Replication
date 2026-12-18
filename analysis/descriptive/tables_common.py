from pathlib import Path

import csv
import pyarrow.parquet as pq

OUT = Path(__file__).resolve().parent
COHORTS = ("historical", "recent")
SUBJECTS = ("H", "G", "B", "U")
LABELS = ("T1", "T2", "T3", "P", "S")
SUPPORTS = (*LABELS, "T12", "T", "none")

import pandas as pd
import numpy as np
from scipy.sparse import coo_array
from scipy.sparse.csgraph import connected_components
from scipy.stats import t
from threadpoolctl import threadpool_limits


STATES = ("merged", "closed_by_author", "closed_by_others", "open", "unknown")
ENDPOINTS = ("any", "H_or_G", "H", "G", "B", "any_T", "H_T")
TIME_LIMITS = (
    (5 / 60, "5m"),
    (1, "1h"),
    (6, "6h"),
    (24, "24h"),
    (72, "72h"),
    (168, "7d"),
    (336, "14d"),
    (744, "31d"),
)
EXPOSURE_KEYS = (*SUBJECTS, "answered", "H_or_G", "G_or_B")


def pct(n, d):
    return 100 * n / d if d else None


def sure_float(v):
    return float(v) if v is not None and np.isfinite(v) else None


def write_csv(name, rows):
    rows = list(rows)
    if not rows:
        raise ValueError(f"Empty export: {name}")
    with (OUT / name).open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, list(dict.fromkeys(k for r in rows for k in r)))
        writer.writeheader()
        writer.writerows(rows)


def csv_rows(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


class Report:
    def table(self, number, rows):
        write_csv("table_" + number.replace(".", "_") + ".csv", rows)


def groups(df, keys):
    for item, group in df.groupby(list(keys), sort=True, dropna=False, observed=True):
        key = item if isinstance(item, tuple) else (item,)
        yield dict(zip(keys, key)), group


def periods(df):
    for field in ("cohort", "quarter"):
        for key, g in groups(df, (field,)):
            yield dict(level=field, period=key[field]), g


def describe(group, fields):
    return {field: g for field in fields for g in (int(group[field].sum()),)}


def proportions(group, fields):
    counts = describe(group, fields)
    result = {}
    for key, n in counts.items():
        result[key + "_n"] = n
        result[key + "_pct"] = pct(n, len(group))
    return result


def load():
    file = OUT / "newcomer_level.parquet"
    names = [name for name in pq.ParquetFile(file).schema_arrow.names if name != "units"]
    frame = pq.read_table(file, columns=names).to_pandas()
    frame["H_or_G"] = frame["H"] | frame["G"]
    frame["G_or_B"] = frame["G"] | frame["B"]
    frame["any_T"] = frame[["H_T", "G_T", "B_T"]].any(axis=1)
    frame["any_support"] = frame[["H_T", "G_T", "B_T", "H_P", "G_P", "B_P", "H_S", "G_S", "B_S"]].any(
        axis=1
    )
    frame["auto_only_T"] = (frame["G_T"] | frame["B_T"]) & ~frame["H_T"]
    for k, series in {
        "any": frame["first_seconds"] / 3600,
        "H_or_G": frame[["H_first_hours", "G_first_hours"]].min(axis=1),
        "any_T": frame[["H_first_T_hours", "G_first_T_hours", "B_first_T_hours"]].min(axis=1),
        "H_T": frame["H_first_T_hours"],
        **{s: frame[f"{s}_first_hours"] for s in ("H", "G", "B")},
    }.items():
        frame[k + "_latency"] = series
        frame[k + "_24h"] = series.lt(24)
    frame["H_7d"] = frame["H_first_hours"].lt(168)
    frame["H_2plus"] = frame["H_n"] >= 2
    frame["log_H_time"] = np.log1p(frame["H_first_hours"])
    for i in range(1, 6):
        frame[f"config_{i}"] = frame["config5"] == i
    known_state = frame["state31"] != "unknown"
    for s in STATES:
        frame[f"state_{s}"] = frame["state31"] == s
        if s != "unknown":
            frame[f"model_state_{s}"] = frame[f"state_{s}"].astype(float).where(known_state)
    frame["recent"] = (frame["cohort"] == "recent").astype(int)
    frame["agent_unknown"] = frame["agent"].isna()
    frame["agent_zeroed"] = frame["agent"].fillna(0)
    for field in ("account_age_days", "prior_prs", "prior_merged_prs"):
        frame["log_" + field] = np.log1p(frame[field].where(frame[field] >= 0))
    return frame


def units(columns=("pr_id", "repo_id", "cohort", "quarter", "units")):
    p = pq.ParquetFile(OUT / "newcomer_level.parquet")
    for batch in p.iter_batches(batch_size=8000, columns=columns):
        yield from batch.to_pylist()


def encoded_frame(columns):
    frame = pd.DataFrame.from_records(columns)
    return frame


def stat_row(title, group, numerators):
    return dict(metric=title, n=len(group), **proportions(group, numerators))


def center(matrix, code):
    sizes = np.bincount(code)
    return matrix - np.column_stack([np.bincount(code, weights=x) / sizes for x in matrix.T])[code]


@threadpool_limits.wrap(limits=1, user_api="blas")
def within_fit(df, y, x, fe, contrasts=None, raw_group=None):
    fields = [y, *x]
    valid = df[fields].notna().all(axis=1)
    selected = df.loc[valid]
    n = len(selected)
    if not n or not x:
        raise ValueError(f"Empty model: {y}")
    codes = [
        selected.groupby(list(g), sort=False, observed=True).ngroup().to_numpy(dtype=np.int64)
        if len(g) > 1
        else pd.factorize(selected[g[0]], sort=False)[0]
        for g in fe
    ]
    values = selected[fields].to_numpy(dtype=np.float64)
    raw_mean = float(values[:, 0].mean())
    raw_diff = None
    if raw_group is not None:
        d = selected[raw_group].to_numpy()
        if (d == 0).any() and (d == 1).any():
            raw_diff = float(values[d == 1, 0].mean() - values[d == 0, 0].mean())
    if len(codes) == 1:
        within = center(values, codes[0])
        fe_rank = int(codes[0].max()) + 1
    else:
        within = values.copy()
        for _ in range(10000):
            after = within
            for code in codes:
                after = center(after, code)
            if np.max(np.abs(after - within)) < 1e-11:
                within = after
                break
            within = after
        else:
            raise ValueError(f"Fixed-effect projection did not converge: {y}")
        left, right = codes
        nl, nr = int(left.max()) + 1, int(right.max()) + 1
        graph = coo_array(
            (np.ones(n, dtype=np.uint8), (left, right + nl)), shape=(nl + nr, nl + nr)
        ).tocsr()
        fe_rank = nl + nr - int(connected_components(graph, directed=False, return_labels=False))
    yv, xv = within[:, 0], within[:, 1:]
    # Term order and exact FE collinearity, evaluated within groups.
    keep = []
    for j in range(len(x)):
        if np.linalg.matrix_rank(xv[:, keep + [j]]) > len(keep):
            keep.append(j)
    if len(keep) != len(x):
        xv = xv[:, keep]
    beta = np.linalg.lstsq(xv, yv, rcond=None)[0] if keep else np.zeros(0)
    repo, unique = pd.factorize(selected["repo_id"], sort=False)
    g = len(unique)
    cluster_cov = None
    if keep and g > 1 and (n - fe_rank - len(keep)) > 0:
        resid = yv - xv @ beta
        score = np.column_stack([np.bincount(repo, weights=resid * col) for col in xv.T])
        bread = np.linalg.pinv(xv.T @ xv, hermitian=True, rcond=1e-12)
        cluster_cov = (
            (g / (g - 1)) * ((n - 1) / (n - fe_rank - len(keep))) * (bread @ (score.T @ score) @ bread)
        )
    named = [x[j] for j in keep]
    for key, terms in (contrasts or {x[0]: {x[0]: 1}}).items():
        stats = dict(
            outcome=y,
            term=key,
            n=n,
            requested_n=len(df),
            repos=g,
            outcome_mean=raw_mean,
            raw_difference=raw_diff,
            coefficient=None,
            standard_error=None,
            CI95_low=None,
            CI95_high=None,
            p=None,
            FE_rank=fe_rank,
            model_status="aliased" if any(k not in named for k in terms) else "ok",
        )
        if stats["model_status"] == "ok":
            vec = np.array([terms.get(k, 0) for k in named], dtype=float)
            coeff = float(vec @ beta)
            stats["coefficient"] = coeff
            if cluster_cov is not None:
                variance = float(vec @ cluster_cov @ vec)
                if variance > 0:
                    se = variance**0.5
                    width = t.ppf(0.975, g - 1) * se
                    stats.update(
                        standard_error=se,
                        CI95_low=coeff - width,
                        CI95_high=coeff + width,
                        p=2 * t.sf(abs(coeff / se), g - 1),
                    )
                else:
                    stats["model_status"] = "zero_variance"
        yield stats


class Models:
    def __init__(self):
        self.rows = []

    def record(self, number, spec, label, df, y, x, fe, **options):
        for result in within_fit(df, y, x, fe, **options):
            self.rows.append(dict(table=number, specification=spec, contrast=label, **result))

    def m1(self, number, df, outcomes, label="all"):
        for y in outcomes:
            self.record(number, "M1", label, df, y, ["recent"], [("repo_id",)])

    def m2(self, number, df, outcomes, treatments, label="all"):
        for d in treatments:
            sample = df[df["agent"].notna()] if d == "agent" else df
            x = [d, "log_account_age_days", "log_prior_prs", "log_prior_merged_prs", "NoPrior"]
            if d != "agent":
                x += ["agent_zeroed", "agent_unknown", "B"]
            for y in outcomes:
                self.record(
                    number, "M2", f"{label}:{d}", sample, y, x, [("repo_id", "quarter")], raw_group=d
                )

    def for_table(self, number):
        return [row for row in self.rows if row["table"] == number]
