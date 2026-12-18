from pathlib import Path
from datetime import datetime
import gzip
import csv
import json
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
BANDS = (*range(15), *range(21, 85, 7))


def records(name):
    directory = ROOT / "data"
    if name == "responses":
        paths = [directory / f"responses_{part:02d}.jsonl.gz" for part in range(1, 8)]
    else:
        paths = [directory / f"{name}.jsonl.gz"]
    for path in paths:
        with gzip.open(path, "rb") as stream:
            yield from map(json.loads, stream)


def covariates(index):
    n = len(index)
    base = {k: np.zeros(n, np.int64) for k in ("repo", "dev", "quarter", "recent")}
    base["has_returns"] = np.zeros(n, bool)
    base["common"] = np.ones(n, bool)
    controls = {k: np.zeros(n, float) for k in ("Agent", "agent_unknown")}
    raw = {k: np.full(n, np.nan) for k in ("age", "prior_prs", "prior_merged_prs")}
    start = np.zeros(n, np.int64)
    for row in records("first_prs"):
        i = index[row["pr_id"]]
        start[i] = row["created_epoch"]
        base["repo"][i] = row["repo_id"]
        base["dev"][i] = row["author_id"]
        base["recent"][i] = row["cohort"] == "recent"
        base["quarter"][i] = int(row["quarter"].replace("Q", ""))
        base["has_returns"][i] = row["Y_all"] > 0
        controls["Agent"][i] = row["agent"] == 1
        controls["agent_unknown"][i] = row["agent"] is None
        for name, values in raw.items():
            value = row["account_age_days" if name == "age" else name]
            if value is not None and value >= 0:
                values[i] = value
    for name, values in raw.items():
        if name == "prior_prs":
            controls["NoPrior"] = (values == 0).astype(float)
        missing = np.isnan(values)
        # Account age uses the imputation median from the source cohort.
        values[missing] = 2301.76599537037 if name == "age" else np.median(values[~missing])
        controls["log1p_" + name] = np.log1p(values)
        controls[name + "_missing"] = missing.astype(float)
    return start, {"control_" + k: v for k, v in controls.items()}, base


def exposures(index, created):
    onsets = np.full((len(index), 27), 85, np.uint8)
    codes = {}
    for x in records("response_codes"):
        codes[x["unit_id"]] = sum(int(x[k]) << j for j, k in enumerate(("T1", "T2", "T3", "P", "S")))
    for row in records("responses"):
        i = index[row["pr_id"]]
        bits = codes.pop(row["unit_id"])
        if row["responder_class"] == "U":
            continue
        j = "HGB".index(row["responder_class"])
        stamp = int(datetime.fromisoformat(row["time"].replace("Z", "+00:00")).timestamp())
        day = (stamp - created[i]) // 86400 + 1
        onsets[i, j] = min(day, onsets[i, j])
        for k, bit in enumerate((7, 3, 4, 8, 16)):
            if bits & bit:
                pos = 3 + 6 * j + k
                onsets[i, pos] = min(day, onsets[i, pos])
        for k in range(2):
            if bits & (1 << k):
                pos = 21 + 2 * j + k
                onsets[i, pos] = min(day, onsets[i, pos])
    return onsets


def build():
    with (ROOT / "data/panel_index.csv").open(encoding="utf-8-sig") as f:
        index = {x["pr_id"]: int(x["index"]) for x in csv.DictReader(f)}
    created, controls, base = covariates(index)
    onsets = exposures(index, created)
    np.save("technical_onsets.npy", onsets[:, 21:])
    with np.load(HERE / "intervals.npz") as grid:
        pr, start, state = (grid[k] for k in ("pr", "start", "state"))
    stop = np.roll(start, -1)
    stop[stop == 0] = 84
    mask = np.zeros(len(pr), np.uint32)
    for j in range(21):
        if j >= 3 and (j - 3) % 6 == 5:
            end = np.minimum.reduce(onsets[:, [j - 5, j - 2, j - 1]], axis=1)
            active = (start >= onsets[pr, (j - 3) // 6]) & (start < end[pr])
        else:
            active = start >= onsets[pr, j]
        mask[active] |= 1 << j
    key = pr * 100 + start
    daily = np.zeros((len(index), 84), np.uint32)
    outcomes = {k: np.zeros(len(pr), np.uint32) for k in ("Y_all", "Y_clean")}
    events = [(index[x["first_pr_id"]], x["day"], x["relationship"]) for x in records("followups")]
    rows = np.searchsorted(key, [100 * i + d for i, d, _ in events], side="right") - 1
    for (i, d, kind), r in zip(events, rows):
        daily[i, d] += 1
        outcomes["Y_all"][r] += 1
        if base["recent"][i] and kind not in ("backport", "resubmit"):
            outcomes["Y_clean"][r] += 1
    np.save("daily_events.npy", daily)
    band = (np.searchsorted(BANDS, start, side="right") - 1).astype(np.uint8)
    np.savez_compressed(
        "panel.npz",
        pr=pr,
        start=start,
        stop=stop,
        band=band,
        state=state,
        mask=mask,
        **outcomes,
        **controls,
        **base,
    )


if __name__ == "__main__":
    build()
