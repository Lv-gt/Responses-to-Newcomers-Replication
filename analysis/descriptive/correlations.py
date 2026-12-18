from tables_common import OUT, pq, np, write_csv
from scipy.stats import rankdata, spearmanr


def bootstrap():
    data = (
        pq.read_table(OUT / "newcomer_level.parquet", columns=["repo_id", "cohort", "H", "G"])
        .to_pandas()
        .astype({"repo_id": "int64"})
        .assign(newcomers=1)
    )
    counts = data.groupby(["repo_id", "cohort"])[["H", "G", "newcomers"]].sum().unstack("cohort")
    counts = counts.loc[(counts["newcomers"] >= 30).all(axis=1)]
    h, r = "historical", "recent"
    n = len(counts)
    y = (counts["H", r] / counts["newcomers", r] - counts["H", h] / counts["newcomers", h]).to_numpy()
    measures = {
        "log_newcomer_growth": np.log(counts["newcomers", r] / counts["newcomers", h]).to_numpy(),
        "recent_genai_coverage": (counts["G", r] / counts["newcomers", r]).to_numpy(),
    }
    rng = np.random.default_rng(20261205)
    boot = rng.integers(n, size=(10000, n))

    def rank(v):
        x = rankdata(v[boot], axis=1)
        return x - x.mean(axis=1, keepdims=True)

    yr = rank(y)
    result = []
    for label, x in measures.items():
        stat, p = spearmanr(x, y)
        xr = rank(x)
        sim = (xr * yr).sum(axis=1) / np.sqrt((xr * xr).sum(axis=1) * (yr * yr).sum(axis=1))
        lo, hi = np.quantile(sim, [0.025, 0.975])
        result.append(
            dict(
                measure=label,
                n=n,
                rho=stat,
                p=p,
                ci_low=lo,
                ci_high=hi,
                repetitions=len(boot),
                seed=20261205,
            )
        )
    write_csv("repository_spearman.csv", result)


if __name__ == "__main__":
    bootstrap()
