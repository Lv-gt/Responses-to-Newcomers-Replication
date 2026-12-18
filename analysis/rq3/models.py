from dataclasses import dataclass
from itertools import combinations
import numpy as np

PRESENCE = ("H", "G", "B")
CONTENT = ("T", "T12", "T3", "P", "S", "O")
EXPOSURES = (*PRESENCE, *(f"{source}_{k}" for source in PRESENCE for k in CONTENT))
PANELS = ("pr", "start", "stop", "band", "state", "mask", "Y_all", "Y_clean")
STATES = ("open", "merged", "closed_by_author", "closed_by_others", "unknown")
MASKS = {name: 1 << i for i, name in enumerate(EXPOSURES)}


@dataclass
class Comparison:
    family: str
    label: str
    contrast: dict


@dataclass
class Model:
    name: str
    terms: list
    comparisons: list
    outcome: str = "Y_all"
    known_agent: bool = False
    cross_period: bool = False
    conditional: bool = False
    with_state: bool = False
    joint_agent: list | None = None
    joint_agent_expected: bool = False


def single(family, names):
    return [Comparison(family, name, {name: 1}) for name in names]


def difference(family, first, second):
    return Comparison(family, f"{first} vs {second}", {first: 1, second: -1})


def e1_comparisons():
    return [
        Comparison("出场 IRR", "仅 H vs 两者均无", {"H": 1}),
        Comparison("出场 IRR", "仅 G vs 两者均无", {"G": 1}),
        Comparison("出场 IRR", "H 和 G vs 两者均无", {"H": 1, "G": 1, "H:G": 1}),
        Comparison("出场 IRR", "B", {"B": 1}),
        *(difference("出场 Wald", *pair) for pair in combinations(PRESENCE, 2)),
        Comparison("出场 Wald", "H×G", {"H:G": 1}),
    ]


def e2_comparisons(content):
    return single("内容 IRR", content) + [
        difference(f"{code} 主体间 Wald", f"{left}_{code}", f"{right}_{code}")
        for code in ("T", "P", "S")
        for left, right in combinations(PRESENCE, 2)
    ]


def e3_comparisons(content):
    contrasts = []
    for term in content:
        inter = term + ":Agent"
        contrasts.extend(
            [
                Comparison("Agent=0 IRR", term, {term: 1}),
                Comparison("Agent=1 IRR", term, {term: 1, inter: 1}),
                Comparison("Agent 交互 IRR", term, {inter: 1}),
            ]
        )
    return contrasts


def e4_comparisons(terms):
    result = []
    for name in terms:
        result += [
            Comparison("历史期 IRR", name, {name: 1}),
            Comparison("近期 IRR", name, {name: 1, name + ":recent": 1}),
            Comparison("跨期 IRR 比", name, {name + ":recent": 1}),
        ]
    return result


class ModelData:
    def base_variable(self, name, rows):
        if name == "recent":
            return self.recent[self.pr[rows]]
        if name in self.controls:
            return self.controls[name][self.pr[rows]]
        return ((self.panel["mask"][rows] & MASKS[name]) != 0).astype(float)

    def term(self, name, rows):
        if ":" not in name:
            return self.base_variable(name, rows)
        left, right = name.split(":")
        return self.base_variable(left, rows) * self.base_variable(right, rows)

    def row_selection(self, model):
        selected = self.common[self.pr] if model.cross_period else self.recent[self.pr] == 1
        diagnostics = {}
        if model.known_agent:
            selected &= self.controls["agent_unknown"][self.pr] == 0
        if model.with_state:
            unknown = selected & (self.panel["state"] == STATES.index("unknown"))
            diagnostics["unknown_state_intervals_excluded"] = int(unknown.sum())
            diagnostics["unknown_state_PRs_affected"] = int(np.unique(self.pr[unknown]).size)
            selected &= ~unknown
        return np.flatnonzero(selected), diagnostics


TERMS = ("H_T1", "H_T2", "G_T1", "G_T2", "B_T1", "B_T2")
EXTRA_MASKS = {name: 1 << (len(MASKS) + i) for i, name in enumerate(TERMS)}


class TechnicalData(ModelData):
    def base_variable(self, name, rows):
        if name in EXTRA_MASKS:
            return ((self.panel["mask"][rows] & EXTRA_MASKS[name]) != 0).astype(float)
        return super().base_variable(name, rows)


def load_data(path):
    data = ModelData()
    with np.load(path) as arrays:
        data.panel = {key: arrays[key] for key in PANELS}
        data.controls = {key[8:]: arrays[key] for key in arrays.files if key.startswith("control_")}
        for key in ("repo", "dev", "quarter", "recent", "has_returns", "common"):
            setattr(data, key, arrays[key])
    data.pr = data.panel["pr"]
    return data


def contrasts(model, fit, terms):
    result = []
    for comp in model.comparisons:
        status = ""
        values = {}
        if not status and any(
            term not in terms
            and not (model.cross_period and term.endswith(":recent") and term in model.terms)
            for term in comp.contrast
        ):
            status = "NA（未达门槛）"
        if not status:
            values, status = fit.contrast(comp.contrast) if fit else ({}, "NA（模型不可估）")
        result.append(
            dict(
                model=model.name,
                outcome=model.outcome,
                family=comp.family,
                comparison=comp.label,
                status=status,
                **values,
            )
        )
    if model.joint_agent_expected:
        values, status = fit.joint(model.joint_agent) if fit else ({}, "NA（模型不可估）")
        result.append(
            dict(
                model=model.name,
                outcome=model.outcome,
                family="Agent 联合 Wald",
                comparison="全部纳入的 Agent 交互为 0",
                status=status,
                **values,
            )
        )
    return result
