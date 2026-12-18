from dataclasses import dataclass

import numpy as np
from scipy.optimize import minimize
from threadpoolctl import threadpool_limits


from full_fit import ModelStopped, max_score, refine
from inference import Fit, codes, group_sum


DAYS = 84
WIDTH = DAYS + 1


def range_totals(lower, upper, weight, groups):
    """Sum a constant segment weight over each covered day within each group."""
    size = groups * WIDTH
    difference = np.bincount(lower, weights=weight, minlength=size)
    difference -= np.bincount(upper, weights=weight, minlength=size)
    return np.cumsum(difference.reshape(groups, WIDTH)[:, :DAYS], axis=1)


@dataclass
class Moments:
    segment: np.ndarray
    baseline: np.ndarray
    day: np.ndarray
    day_weight: np.ndarray
    log_denom: np.ndarray


class DailyDesign:
    def __init__(self, x, start, stop, group, group_period, y, daily_y):
        self.x = x
        self.start, self.stop, self.group, self.period = start, stop, group, group_period
        self.n_groups = len(group_period)
        self.n_periods = int(group_period.max()) + 1
        self.seg_period = group_period[group]
        self.lower, self.upper = group * WIDTH + start, group * WIDTH + stop
        self.period_lower, self.period_upper = (
            self.seg_period * WIDTH + start,
            self.seg_period * WIDTH + stop,
        )
        self.y = y
        self.durations = (stop - start).astype(np.float64)
        self.totals = np.bincount(group, weights=y)
        self.event_count = int(self.totals.sum())
        self.observed_z = x.T @ y
        self.observed_day = daily_y
        self.choose_z = np.arange(x.shape[1])
        self.choose_day = np.tile(np.arange(DAYS) > 0, self.n_periods)

    def day_totals(self, base):
        return range_totals(self.lower, self.upper, base, self.n_groups)

    def moments(self, beta):
        k = self.x.shape[1]
        log_weight = np.zeros(self.n_periods * DAYS, dtype=np.float64)
        log_weight[self.choose_day] = beta[k:]
        log_weight = log_weight.reshape(self.n_periods, DAYS)
        shift = np.max(log_weight, axis=1)
        day_weight = np.exp(log_weight - shift[:, None])
        prefix = np.zeros((self.n_periods, WIDTH), dtype=np.float64)
        np.cumsum(day_weight, axis=1, out=prefix[:, 1:])
        eta = self.x @ beta[:k]
        top = np.full(self.n_groups, -np.inf, dtype=np.float64)
        np.maximum.at(top, self.group, eta)
        base = np.exp(eta - top[self.group])
        window = prefix[self.seg_period, self.stop] - prefix[self.seg_period, self.start]
        denom = np.bincount(self.group, weights=base * window, minlength=self.n_groups)
        baseline = base * (self.totals / denom)[self.group]
        by_day = self.day_totals(baseline) * day_weight[self.period]
        log_denom = top + np.log(denom) + shift[self.period]
        return Moments(baseline * window, baseline, by_day, day_weight, log_denom), None

    def score(self, moments):
        expected_day = np.zeros((self.n_periods, DAYS), dtype=np.float64)
        np.add.at(expected_day, self.period, moments.day)
        return np.concatenate(
            (
                self.x.T @ (self.y - moments.segment),
                (self.observed_day - expected_day).ravel()[self.choose_day],
            )
        )

    def objective(self, beta):
        current, _ = self.moments(beta)
        ll = (
            self.observed_z @ beta[: self.x.shape[1]]
            + self.observed_day.ravel()[self.choose_day] @ beta[self.x.shape[1] :]
            - self.totals @ current.log_denom
        )
        return -ll / self.event_count, -self.score(current) / self.event_count

    def information(self, moments, group_total=None, with_means=False):
        totals = self.totals if group_total is None else group_total
        k = self.x.shape[1]
        means_z = (
            np.column_stack(
                [
                    np.bincount(self.group, weights=column * moments.segment, minlength=self.n_groups)
                    for column in self.x.T
                ]
            )
            / totals[:, None]
        )
        means_day = np.zeros((self.n_groups, self.n_periods, DAYS), dtype=np.float64)
        means_day[np.arange(self.n_groups), self.period] = moments.day / totals[:, None]
        means_day = means_day.reshape(self.n_groups, -1)[:, self.choose_day]
        info_z = np.zeros((k, k), dtype=np.float64)
        for start in range(0, len(self.group), 200_000):
            part = slice(start, start + 200_000)
            centered = self.x[part] - means_z[self.group[part]]
            info_z += centered.T @ (centered * moments.segment[part, None])
        mixed = np.empty((k, int(self.choose_day.sum())), dtype=np.float64)
        for j in range(k):
            centered = self.x[:, j] - means_z[self.group, j]
            day = range_totals(
                self.period_lower, self.period_upper, centered * moments.baseline, self.n_periods
            )
            mixed[j] = (day * moments.day_weight).ravel()[self.choose_day]
        day_sum = np.zeros((self.n_periods, DAYS), dtype=np.float64)
        np.add.at(day_sum, self.period, moments.day)
        h_day = np.diag(day_sum.ravel()[self.choose_day]) - means_day.T @ (means_day * totals[:, None])
        info = np.block([[info_z, mixed], [mixed.T, h_day]])
        return (info, means_z, means_day) if with_means else info

    def select_columns(self, z_names, term_count, periods):
        baseline = np.ones(len(self.group), dtype=np.float64)
        exposure_days = self.day_totals(baseline)
        moments = Moments(
            self.durations,
            baseline,
            exposure_days,
            np.ones((self.n_periods, DAYS), dtype=np.float64),
            None,
        )
        gram = self.information(moments, exposure_days.sum(axis=1))
        scale = np.sqrt(np.maximum(np.diag(gram), 0))
        norm = np.where(scale > 1e-9, scale, 1)
        gram /= norm[:, None]
        gram /= norm[None, :]
        k = len(z_names)
        day_names = [
            f"day_{d}:period_{p}" if periods else f"day_{d}"
            for p in range(self.n_periods)
            for d in range(1, DAYS)
        ]
        # Preserve the dense ordering for the alias test.
        order = (*range(term_count), *range(k, k + len(day_names)), *range(term_count, k))
        keep = []
        for j in order:
            if scale[j] <= 1e-9:
                continue
            if keep:
                picked = gram[j, keep]
                if 1 - picked @ np.linalg.solve(gram[np.ix_(keep, keep)], picked) <= 1e-9:
                    continue
            keep.append(j)
        if not keep:
            raise ModelStopped("No identified covariates after absorbing fixed effects")
        names = z_names + day_names
        kept = sorted(keep)
        self.choose_z = np.array([j for j in kept if j < k])
        self.choose_day[self.choose_day] = [j in keep for j in range(k, k + len(day_names))]
        if len(self.choose_z) < k:
            self.x = self.x[:, self.choose_z]
            self.observed_z = self.observed_z[self.choose_z]
        return [names[j] for j in kept], [names[j] for j in order if j not in keep]


def cluster_covariance(
    design, moments, intervals_pr, person_group, daily_y, developer, repo, information
):
    _, z_mean, day_mean = information
    n = len(person_group)
    s_interval = design.y - moments.segment
    totals = np.bincount(intervals_pr, weights=s_interval, minlength=n)
    k = design.x.shape[1]
    scores = np.empty((n, k + int(design.choose_day.sum())), dtype=np.float64)
    for j in range(k):
        raw = np.bincount(intervals_pr, weights=s_interval * design.x[:, j], minlength=n)
        scores[:, j] = raw - totals * z_mean[person_group, j]
    lo, hi = intervals_pr * WIDTH + design.start, intervals_pr * WIDTH + design.stop
    observed = range_totals(lo, hi, moments.baseline, n)
    observed *= moments.day_weight[design.period[person_group]]
    observed *= -1
    observed += daily_y
    j = k
    for period, day in zip(*np.nonzero(design.choose_day.reshape(design.n_periods, DAYS))):
        scores[:, j] = np.where(design.period[person_group] == period, observed[:, day], 0)
        scores[:, j] -= totals * day_mean[person_group, j - k]
        j += 1
    del observed
    refactor = (n * DAYS - 1) / (n * DAYS - design.n_groups - scores.shape[1])
    meats, cluster_counts = [], []
    for ids in (developer, repo):
        index = codes(ids)
        count = int(index.max()) + 1
        if count < 2:
            raise ModelStopped("A cluster dimension has fewer than two clusters")
        grouped = group_sum(scores, index, count)
        meats.append(refactor * (count / (count - 1)) * (grouped.T @ grouped))
        cluster_counts.append(count)
    joint = refactor * (n / (n - 1)) * (scores.T @ scores)
    bread = np.linalg.pinv(information[0], rcond=1e-12, hermitian=True)
    cov = bread @ (meats[0] + meats[1] - joint) @ bread
    return (cov + cov.T) / 2, (*cluster_counts, n)


@threadpool_limits.wrap(limits=2, user_api="blas")
def fit(data, daily, model, diagnostic):
    requested, _ = data.row_selection(model)
    i = data.pr[requested]
    absorb = 2 * data.repo[i] + data.recent[i] if model.cross_period else data.repo[i]
    group = codes(absorb)
    y = data.panel["Y_all"][requested].astype(np.float64)
    ok = np.bincount(group, weights=y)[group] > 0
    requested_n = int(np.unique(i).size)
    rows, member, group, y = requested[ok], i[ok], codes(absorb[ok]), y[ok]
    persons, local = np.unique(member, return_inverse=True)
    person_group = np.zeros(len(persons), dtype=group.dtype)
    person_group[local] = group
    group_period = np.zeros(int(group.max()) + 1, dtype=np.int64)
    period = data.recent[member] if model.cross_period else np.zeros(len(member), dtype=np.int64)
    group_period[group] = period
    del requested, i, absorb, member, ok, period
    z = {name: (lambda name=name: data.term(name, rows)) for name in model.terms}
    for q in np.unique(data.quarter[persons])[1:]:
        z[f"quarter_{q}"] = lambda q=q: data.quarter[data.pr[rows]] == q
    z.update({name: (lambda value=value: value[data.pr[rows]]) for name, value in data.controls.items()})
    x = np.empty((len(rows), len(z)), dtype=np.float64, order="F")
    for j, (name, column) in enumerate(z.items()):
        value = column()
        if value.min() == 0 and value.max() == 1 and not np.any(value[y > 0]):
            raise ModelStopped(f"Complete separation on {name}")
        x[:, j] = value
    z_names = list(z)
    del z, value
    daily_y = daily[persons]
    time_y = np.stack(
        [
            daily_y[group_period[person_group] == p].sum(axis=0, dtype=np.float64)
            for p in range(int(group_period.max()) + 1)
        ]
    )
    if np.any(time_y[:, 1:] == 0):
        raise ModelStopped("Complete separation on a day fixed effect")
    design = DailyDesign(
        x, data.panel["start"][rows], data.panel["stop"][rows], group, group_period, y, time_y
    )
    del x
    names, aliased = design.select_columns(z_names, len(model.terms), model.cross_period)
    diagnostic.update(
        requested_newcomers=requested_n,
        requested_intervals=requested_n * DAYS,
        eligible_newcomers=len(persons),
        eligible_intervals=len(persons) * DAYS,
        zero_event_group_newcomers=requested_n - len(persons),
        zero_event_group_rows=(requested_n - len(persons)) * DAYS,
        eligible_events=design.event_count,
        aliased_terms=aliased,
    )
    opt = minimize(
        design.objective,
        np.zeros(len(names)),
        method="BFGS",
        jac=True,
        options={"gtol": 1e-9, "maxiter": 400},
    )
    beta, mu, _, s, bfgs_score, steps, stop = refine(
        opt.x, design.moments, design.score, design.information
    )
    norm = max_score(s)
    change = np.abs(beta - opt.x)
    diagnostic.update(
        bfgs_status=str(opt.message),
        bfgs_max_abs_score=bfgs_score,
        newton_steps=steps,
        newton_stop=stop,
        max_abs_score=norm,
        max_score_term=names[int(np.argmax(np.abs(s)))],
        max_abs_coefficient_change=float(change.max()),
        max_coefficient_change_term=names[int(np.argmax(change))],
    )
    info = design.information(mu, with_means=True)
    condition = float(np.linalg.cond(info[0]))
    diagnostic["information_condition"] = condition
    if (
        not norm < 0.002
        or not condition < 1e12
        or any(abs(v) >= 20 for v, name in zip(beta, names) if name in model.terms)
    ):
        raise ModelStopped(
            f"convergence or information check failed: score={norm:.9g}, condition={condition:.9g}"
        )
    covariance, (gd, gr, gdr) = cluster_covariance(
        design, mu, local, person_group, daily_y, data.dev[persons], data.repo[persons], info
    )
    diagnostic.update(
        converged=True,
        status="OK",
        newcomers=len(persons),
        intervals=len(persons) * DAYS,
        events=design.event_count,
        absorbed_groups=design.n_groups,
        developer_clusters=gd,
        repo_clusters=gr,
        intersection_clusters=gdr,
        df=min(gd, gr) - 1,
        covariance_nonpositive_diagonal=int((np.diag(covariance) <= 0).sum()),
    )
    return Fit(names, beta, covariance, min(gd, gr) - 1, diagnostic)
