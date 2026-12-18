import numpy as np
from scipy.optimize import minimize
from threadpoolctl import threadpool_limits

from inference import Fit, codes, group_sum
from models import STATES


CHUNK = 300_000


class ModelStopped(ValueError):
    pass


def column_functions(data, model, terms, newcomer):
    columns = {term: lambda rows, term=term: data.term(term, rows) for term in terms}
    if model.cross_period:
        for period in (0, 1):
            for band in range(1, 24):
                columns[f"band_{band}:period_{period}"] = lambda rows, band=band, period=period: (
                    (data.panel["band"][rows] == band) & (data.recent[data.pr[rows]] == period)
                )
    else:
        for band in range(1, 24):
            columns[f"band_{band}"] = lambda rows, band=band: data.panel["band"][rows] == band
    if not model.conditional:
        for q in np.unique(data.quarter[newcomer])[1:]:
            columns[f"quarter_{q}"] = lambda rows, q=q: data.quarter[data.pr[rows]] == q
        for name, vector in data.controls.items():
            columns[name] = lambda rows, vector=vector: vector[data.pr[rows]]
    if model.with_state:
        for state in STATES[1:4]:
            index = STATES.index(state)
            columns["state:" + state] = lambda rows, index=index: data.panel["state"][rows] == index
    return columns


def chunks(n):
    for start in range(0, n, CHUNK):
        yield slice(start, min(start + CHUNK, n))


def design_matrix(columns, rows, absorb, y, work):
    n_groups = int(absorb.max()) + 1
    sizes = np.bincount(absorb)
    means = np.empty((n_groups, len(columns)))
    for j, (name, column) in enumerate(columns.items()):
        values = column(rows)
        if values.min() == 0 and values.max() == 1 and not np.any(values[y > 0] != 0):
            raise ModelStopped(f"Complete separation on {name}")
        means[:, j] = np.bincount(absorb, weights=values, minlength=n_groups) / sizes
    del values

    def block(part, funcs):
        return np.column_stack([column(rows[part]) for column in funcs]).astype(float, copy=False)

    scale_squared = np.zeros(len(columns))
    for part in chunks(len(rows)):
        centered = block(part, columns.values()) - means[absorb[part]]
        scale_squared += np.linalg.norm(centered, axis=0) ** 2
    scale = np.sqrt(scale_squared)
    divisor = np.where(scale > 1e-9, scale, 1)
    gram = np.zeros((len(columns), len(columns)))
    for part in chunks(len(rows)):
        centered = block(part, columns.values()) - means[absorb[part]]
        centered /= divisor
        gram += centered.T @ centered
    del means, centered
    keep = []
    for j in range(len(columns)):
        if scale[j] <= 1e-9:
            continue
        if keep:
            with_kept = gram[j, keep]
            remaining = 1 - with_kept @ np.linalg.solve(gram[np.ix_(keep, keep)], with_kept)
            if remaining <= 1e-9:
                continue
        keep.append(j)
    if not keep:
        raise ModelStopped("No identified covariates after absorbing fixed effects")
    names = list(columns)
    active = [names[j] for j in keep]
    shape = len(rows), len(keep)
    matrix = (
        np.memmap(work, dtype=np.float64, mode="w+", shape=shape)
        if np.prod(shape) * 8 > 1024**3
        else np.empty(shape)
    )
    funcs = [columns[name] for name in active]
    for part in chunks(len(rows)):
        matrix[part] = block(part, funcs)
    aliased = [name for name in names if name not in active]
    return matrix, active, aliased


def profiled_information(x, absorb, mu, totals, on_centered=None):
    n, k = x.shape
    n_groups = len(totals)
    weighted = np.zeros((n_groups, k), dtype=np.float64)
    for part in chunks(n):
        weighted += group_sum(x[part] * mu[part, None], absorb[part], n_groups)
    weighted /= totals[:, None]
    information = np.zeros((k, k), dtype=np.float64)
    for part in chunks(n):
        centered = x[part] - weighted[absorb[part]]
        information += centered.T @ (centered * mu[part, None])
        if on_centered is not None:
            on_centered(part, centered)
    return information


def covariance(x, absorb, y, mu, totals, cluster_ids):
    n, k = x.shape
    n_groups = len(totals)
    indexes = [codes(ids) for ids in cluster_ids]
    counts = [int(index.max()) + 1 for index in indexes]
    if min(counts) < 2:
        raise ModelStopped("A cluster dimension has fewer than two clusters")
    scores = [np.zeros((count, k), dtype=np.float64) for count in counts]

    def cluster_scores(part, centered):
        score = centered * (y[part] - mu[part])[:, None]
        for index, total, count in zip(indexes, scores, counts):
            total += group_sum(score, index[part], count)

    information = profiled_information(x, absorb, mu, totals, cluster_scores)
    condition = float(np.linalg.cond(information))
    if not np.isfinite(condition) or condition >= 1e12:
        return None, counts, condition, information
    residual_df = n - n_groups - k
    if residual_df <= 0:
        raise ModelStopped("Non-positive residual degrees of freedom")
    bread = np.linalg.pinv(information, rcond=1e-12, hermitian=True)
    factor = (n - 1) / residual_df
    meats = [(factor * count / (count - 1)) * (score.T @ score) for score, count in zip(scores, counts)]
    cov = bread @ (meats[0] + meats[1] - meats[2]) @ bread
    return (cov + cov.T) / 2, counts, condition, information


def max_score(score):
    return float(np.max(np.abs(score))) if np.isfinite(score).all() else float("inf")


def refine(beta, mean, score, information):
    mu, log_probability = mean(beta)
    vector = score(mu)
    bfgs_score = max_score(vector)
    norm = bfgs_score
    steps = 0
    for _ in range(25):
        if norm < 2e-5:
            return beta, mu, log_probability, vector, bfgs_score, steps, "target"
        if not np.isfinite(norm):
            return beta, mu, log_probability, vector, bfgs_score, steps, "nonfinite_score"
        try:
            delta = np.linalg.solve(information(mu), vector)
        except np.linalg.LinAlgError:
            return beta, mu, log_probability, vector, bfgs_score, steps, "information_solve_failed"
        for halvings in range(11):
            candidate = beta + (2.0**-halvings) * delta
            candidate_mu, candidate_log_probability = mean(candidate)
            candidate_vector = score(candidate_mu)
            candidate_norm = max_score(candidate_vector)
            if candidate_norm < norm:
                beta, mu, log_probability, vector = (
                    candidate,
                    candidate_mu,
                    candidate_log_probability,
                    candidate_vector,
                )
                norm = candidate_norm
                steps += 1
                break
        else:
            return beta, mu, log_probability, vector, bfgs_score, steps, "no_decrease_after_10_halvings"
    stop = "target" if norm < 2e-5 else "25_step_limit"
    return beta, mu, log_probability, vector, bfgs_score, steps, stop


def failure_detail(diag, information, names, log_probability, totals, absorb):
    if np.isfinite(information).all():
        diag["information_condition"] = float(np.linalg.cond(information))
        eigenvalues, eigenvectors = np.linalg.eigh((information + information.T) / 2)
        diag["smallest_information_eigenvalues"] = [
            dict(
                value=float(eigenvalues[i]),
                top_loadings=[
                    dict(variable=names[j], loading=float(eigenvectors[j, i]))
                    for j in np.argsort(-np.abs(eigenvectors[:, i]), kind="stable")[:3]
                ],
            )
            for i in range(min(3, len(eigenvalues)))
        ]
    # Includes the profiled fixed effect and the log-duration offset.
    eta = log_probability + np.log(totals)[absorb]
    diag.update(linear_predictor_min=float(eta.min()), linear_predictor_max=float(eta.max()))


@threadpool_limits.wrap(limits=1, user_api="blas")
def fit_model(data, model, r1_threshold, work, diag, variation):
    rows, inclusion = data.row_selection(model)
    diag.update(inclusion)
    newcomer = data.pr[rows]
    requested = int(np.unique(newcomer).size)
    diag.update(requested_newcomers=requested, requested_intervals=len(rows))
    terms = model.terms.copy()
    if model.conditional:
        terms = []
        for term in model.terms:
            exposed = data.term(term, rows) > 0
            varying = len(np.unique(newcomer[exposed & data.has_returns[newcomer]]))
            admitted = varying >= r1_threshold
            variation.append(
                dict(model=model.name, term=term, varying_event_newcomers=varying, admitted=admitted)
            )
            if admitted:
                terms.append(term)
    diag["terms"] = ";".join(terms)
    if not len(rows) or not terms:
        raise ModelStopped("No terms pass the estimation gate")
    columns = column_functions(data, model, terms, newcomer)
    repos = data.repo[newcomer]
    absorb = codes(
        newcomer
        if model.conditional
        else (2 * repos + data.recent[newcomer] if model.cross_period else repos)
    )
    y = data.panel[model.outcome][rows].astype(np.float64)
    positive_groups = np.bincount(absorb, weights=y) > 0
    active = positive_groups[absorb]
    n_eligible = int(np.unique(newcomer[active]).size)
    diag.update(
        zero_event_group_rows=int((~active).sum()),
        zero_event_group_newcomers=requested - n_eligible,
        eligible_newcomers=n_eligible,
        eligible_intervals=int(active.sum()),
        eligible_events=int(y.sum()),
        separation_rows=0,
        separated_terms=[],
    )
    if not active.any():
        raise ModelStopped("No observations with finite estimable means")
    rows, newcomer, repos, y = rows[active], newcomer[active], repos[active], y[active]
    absorb = codes(absorb[active])
    del active
    x, names, aliased = design_matrix(columns, rows, absorb, y, work)
    diag["aliased_terms"] = aliased
    duration = data.panel["stop"][rows] - data.panel["start"][rows]
    if model.with_state:
        duration = duration.astype(np.int64)
    offset = np.log(duration)
    totals = np.bincount(absorb, weights=y)
    n_groups = len(totals)
    n_events = y.sum()
    observed_score = x.T @ y

    def mean(beta):
        log_weight = offset + x @ beta
        top = np.full(n_groups, -np.inf, dtype=np.float64)
        np.maximum.at(top, absorb, log_weight)
        centered = log_weight - top[absorb]
        weight = np.exp(centered)
        den = np.bincount(absorb, weights=weight)
        log_prob = centered - np.log(den[absorb])
        return np.exp(log_prob) * totals[absorb], log_prob

    def objective(beta):
        mu, log_probability = mean(beta)
        return -(y @ log_probability) / n_events, (x.T @ mu - observed_score) / n_events

    opt = minimize(
        objective, np.zeros(len(names)), method="BFGS", jac=True, options={"gtol": 1e-9, "maxiter": 400}
    )
    bfgs_beta = opt.x.copy()

    def score(mu):
        return x.T @ (y - mu)

    def information(mu):
        return profiled_information(x, absorb, mu, totals)

    beta, mu, log_probability, vector, bfgs_score, steps, stop = refine(
        bfgs_beta, mean, score, information
    )
    norm = max_score(vector)
    max_score_index = int(np.argmax(np.abs(vector)))
    change = np.abs(beta - bfgs_beta)
    max_change_index = int(np.argmax(change))
    diag.update(
        bfgs_status=str(opt.message),
        bfgs_status_code=int(opt.status),
        bfgs_max_abs_score=bfgs_score,
        newton_steps=steps,
        newton_stop=stop,
        max_abs_score=norm,
        max_score_term=names[max_score_index],
        max_abs_coefficient_change=float(change[max_change_index]),
        max_coefficient_change_term=names[max_change_index],
    )
    if not norm < 0.002 or any(abs(coef) >= 20 for name, coef in zip(names, beta) if name in terms):
        failure_detail(diag, information(mu), names, log_probability, totals, absorb)
        raise ModelStopped(f"PPML did not yield a stable finite fit: score={norm:.9g}, Newton={stop}")
    cov, (gd, gr, gdr), condition, final_information = covariance(
        x, absorb, y, mu, totals, (data.dev[newcomer], repos, newcomer)
    )
    diag["information_condition"] = condition
    if cov is None:
        failure_detail(diag, final_information, names, log_probability, totals, absorb)
        raise ModelStopped(
            f"PPML did not yield a stable finite fit: information condition={condition:.4g}"
        )
    diag.update(
        newcomers=n_eligible,
        intervals=len(y),
        events=int(n_events),
        absorbed_groups=n_groups,
        developer_clusters=gd,
        repo_clusters=gr,
        intersection_clusters=gdr,
        df=min(gd, gr) - 1,
        converged=True,
        status="OK",
        covariance_nonpositive_diagonal=int((np.diag(cov) <= 0).sum()),
    )
    return Fit(names, beta, cov, min(gd, gr) - 1, diag), terms
