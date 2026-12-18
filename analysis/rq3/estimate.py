from pathlib import Path
import json
import sys
from tempfile import TemporaryDirectory
from models import *
from inference import bh_adjust
from full_fit import fit_model

OUT = Path(__file__).resolve().parent
DAY_EVENTS = OUT / "daily_events.npy"
STATE_TERMS = ["state:" + s for s in STATES[1:4]]
P = (
    "E1",
    "R1_E1",
    "R3_E1",
    "R1_R3_E1",
    "E3a",
    "R1_E3a",
    "E4a",
    "late_presence",
    "within_late_presence",
    "between_presence_state_clean",
    "within_presence_clean",
    "presence_additive",
    "within_presence_additive",
    "daily_presence",
)
C = (
    "E2a",
    "R1_E2a",
    "R3_E2a",
    "R1_R3_E2a",
    "E3b",
    "R1_E3b",
    "late_R3_E2a",
    "late_R1_R3_E2a",
    "E2a_T123",
    "R1_E2a_T123",
    "daily_E2a",
    "R3_E2a_Y_clean",
    "R1_R3_E2a_Y_clean",
)


def specification(job):
    if job not in P + C:
        raise ValueError(job)
    if job == "E4a":
        return Model(
            job, ["H", "B", "H:recent", "B:recent", "G"], e4_comparisons(["H", "B"]), cross_period=True
        )
    within = job.removeprefix("late_").startswith(("R1_", "within_"))
    state = "R3_" in job or job.endswith("presence_clean") or "state_clean" in job or "late_" in job
    outcome = "Y_clean" if job.endswith("_clean") else "Y_all"
    if job in P:
        terms = list(PRESENCE)
        if job.endswith("additive"):
            comps = single("出场 IRR", terms) + [
                difference("出场 Wald", *pair) for pair in combinations(terms, 2)
            ]
        else:
            terms.append("H:G")
            comps = e1_comparisons()
    else:
        terms = [s + "_" + k for s in PRESENCE for k in ("T", "P", "S", "O")]
        comps = e2_comparisons(terms)
        if job.endswith("T123"):
            terms = [s + "_" + k for s in PRESENCE for k in ("T1", "T2", "T3", "P", "S", "O")]
            comps = single("内容 IRR", [k for k in terms if k.endswith(("1", "2", "3"))])

    if job.endswith(("E3a", "E3b")):
        universe = list(PRESENCE) if job in P else terms
        interactions = [k + ":Agent" for k in universe]
        return Model(
            job,
            terms + interactions,
            e3_comparisons(universe),
            known_agent=True,
            conditional=within,
            joint_agent=interactions,
            joint_agent_expected=True,
        )
    if state:
        comps += single("状态 IRR", STATE_TERMS)
    return Model(job, terms, comps, outcome=outcome, conditional=within, with_state=state)


def extend_state(data):
    with np.load(OUT / "updated_states.npz") as f:
        late = {k: f[k] for k in ("pr", "band", "state", "start", "stop", "Y_all")}
    standard = data.panel
    early = (data.recent[standard["pr"]] == 1) & (standard["start"] < 31)
    at31 = (data.recent[standard["pr"]] == 1) & (standard["start"] == 31)
    masks = np.zeros(len(data.repo), dtype=np.uint32)
    masks[standard["pr"][at31]] = standard["mask"][at31]
    after = late["start"] >= 31
    late["mask"] = masks[late["pr"]]
    panel = {key: np.concatenate((standard[key][early], late[key][after])) for key in late}
    order = np.lexsort((panel["start"], panel["pr"]))
    panel = {k: v[order] for k, v in panel.items()}
    return panel


def split_technical(data):
    onsets = np.load(OUT / "technical_onsets.npy")
    recent = data.recent[data.pr] == 1
    base = {k: v[recent] for k, v in data.panel.items() if k != "Y_clean"}
    pid, start, stop = (base[k] for k in ("pr", "start", "stop"))
    active = onsets[pid]
    cuts = np.where((start[:, None] < active) & (active < stop[:, None]), active, 85)
    cuts.sort(axis=1)
    cuts[:, 1:][cuts[:, 1:] == cuts[:, :-1]] = 85
    pick = cuts != 85
    sizes = 1 + pick.sum(axis=1)
    ends = sizes.cumsum()
    begins = ends - sizes
    inside = np.repeat(np.arange(len(pid), dtype=np.int32), sizes)
    first = np.empty(len(inside), dtype=np.uint8)
    add = np.ones(len(inside), dtype=bool)
    add[begins] = False
    first[begins], first[add] = start, cuts[pick]
    last = np.roll(first, -1)
    last[ends - 1] = stop
    panel = {k: base[k][inside] for k in ("pr", "band", "state", "mask")}
    panel.update(start=first, stop=last)
    for j, bit in enumerate(EXTRA_MASKS.values()):
        panel["mask"][first >= onsets[panel["pr"], j]] |= bit
    prefix = np.zeros((len(data.repo), 85), dtype=np.uint32)
    np.cumsum(np.load(DAY_EVENTS, mmap_mode="r"), axis=1, dtype=np.uint32, out=prefix[:, 1:])
    panel["Y_all"] = prefix[panel["pr"], last] - prefix[panel["pr"], first]
    data.__class__ = TechnicalData
    return panel


def summarize(model, fit, terms, diag):
    if model.joint_agent:
        model.joint_agent = [k for k in model.joint_agent if k in terms]
    rows = contrasts(model, fit, terms + STATE_TERMS if model.with_state else terms)
    bh_adjust(rows)
    if "H:G" in terms and not model.known_agent:
        for label, term in [("Both vs. GenAI only", "H"), ("Both vs. human only", "G")]:
            values, status = fit.contrast({term: 1, "H:G": 1})
            rows.append(
                dict(
                    model=model.name,
                    outcome=model.outcome,
                    family="Wald CI",
                    comparison=label,
                    status=status,
                    **{k: values.get(k) for k in ("irr", "low", "high")},
                )
            )
    fields = (
        "model",
        "outcome",
        "requested_newcomers",
        "requested_intervals",
        "newcomers",
        "events",
        "intervals",
        "max_abs_score",
        "converged",
        "df",
        "repo_clusters",
        "developer_clusters",
    )
    return dict(
        diagnostic={k: diag[k] for k in fields if k in diag},
        terms=terms,
        rows=rows,
        fit=dict(names=fit.names, beta=fit.beta.tolist(), df=fit.df, covariance=fit.covariance.tolist()),
    )


def estimate(job):
    model = specification(job)
    data = load_data(OUT / "panel.npz")
    if job.startswith(("late_", "within_late_")):
        data.panel = extend_state(data)
    elif job.endswith("_T123"):
        data.panel = split_technical(data)
    data.pr = data.panel["pr"]
    diag = dict(model=job, outcome=model.outcome)
    if job.startswith("daily_"):
        from daily_fit import fit as daily_fit

        fit = daily_fit(data, np.load(DAY_EVENTS, mmap_mode="r"), model, diag)
        terms = model.terms
    else:
        with TemporaryDirectory() as temp:
            fit, terms = fit_model(data, model, 100, Path(temp) / "design.bin", diag, [])
    return summarize(model, fit, terms, diag)


if __name__ == "__main__":
    (job,) = sys.argv[1:]
    result = estimate(job)
    Path(job + ".json").write_text(
        json.dumps(result, ensure_ascii=False, allow_nan=False), encoding="utf-8"
    )
