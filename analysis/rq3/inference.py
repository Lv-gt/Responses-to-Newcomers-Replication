from dataclasses import dataclass
import math

import numpy as np
from scipy.stats import f, t


def codes(values):
    return np.unique(values, return_inverse=True)[1]


def group_sum(matrix, groups, n_groups):
    return np.column_stack(
        [np.bincount(groups, weights=column, minlength=n_groups) for column in matrix.T]
    )


@dataclass
class Fit:
    names: list
    beta: np.ndarray
    covariance: np.ndarray
    df: int
    diagnostics: dict

    def vector(self, terms):
        if not all(term in self.names for term in terms):
            return None
        vec = np.zeros(len(self.names))
        for term, weight in terms.items():
            vec[self.names.index(term)] = weight
        return vec

    def contrast(self, terms):
        vec = self.vector(terms)
        if vec is None:
            return {}, "NA（共线、分离或不可估）"
        estimate = float(vec @ self.beta)
        variance = float(vec @ self.covariance @ vec)
        if variance <= 0 or not np.isfinite(variance):
            return dict(log_irr=estimate, irr=math.exp(estimate)), "NA（双向聚类方差非正）"
        se = math.sqrt(variance)
        width = t.ppf(0.975, self.df) * se
        return dict(
            log_irr=estimate,
            irr=math.exp(estimate),
            se_log=se,
            low=math.exp(estimate - width),
            high=math.exp(estimate + width),
            p=2 * t.sf(abs(estimate / se), self.df),
        ), "OK"

    def joint(self, terms):
        vectors = [self.vector({term: 1}) for term in terms]
        if not vectors or any(v is None for v in vectors):
            return {}, "NA（无可用交互或参数不可估）"
        contrast = np.stack(vectors)
        estimate = contrast @ self.beta
        covariance = contrast @ self.covariance @ contrast.T
        if np.linalg.eigvalsh(covariance).min() <= 0:
            return {}, "NA（联合双向聚类协方差非正定）"
        statistic = float(estimate @ np.linalg.solve(covariance, estimate)) / len(terms)
        return dict(
            statistic=statistic, numerator_df=len(terms), p=f.sf(statistic, len(terms), self.df)
        ), "OK"


def bh_adjust(rows):
    groups = {}
    for row in rows:
        row["p_BH"] = None
        if row.get("p") is not None:
            groups.setdefault((row["model"], row["family"]), []).append(row)
    for group in groups.values():
        ordered = sorted(group, key=lambda row: row["p"])
        minimum = 1.0
        for i in range(len(ordered), 0, -1):
            row = ordered[i - 1]
            minimum = min(minimum, len(ordered) * row["p"] / i)
            row["p_BH"] = minimum
