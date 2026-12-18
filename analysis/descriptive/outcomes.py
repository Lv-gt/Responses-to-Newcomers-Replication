from tables_common import pq, OUT, np, pd

data = pq.read_table(
    OUT / "newcomer_level.parquet",
    columns=[
        "pr_id",
        "cohort",
        "H",
        "G",
        "H_T",
        "state31",
        "merged_actor_class",
        "agent",
        "Y_all",
        "Y_clean",
    ],
).to_pandas()
idx = pd.read_csv(OUT.parents[1] / "data/panel_index.csv", dtype={"pr_id": str}).sort_values("index")
data = data.set_index("pr_id").loc[idx.pr_id]
daily = np.load(OUT.parent / "rq3/daily_events.npy", mmap_mode="r")
data["first_week"] = daily[:, :7].sum(axis=1)
data["after31"] = daily[:, 31:].sum(axis=1)
d = data[data.cohort.eq("recent")]
merged = d[d.state31.eq("merged")]
print(merged.H.mean(), merged.merged_actor_class.value_counts(dropna=False))
print(pd.crosstab([d.H, d.G], d.state31, normalize="index"))
print(d.groupby(["state31", "H", "G"]).after31.mean() * 700 / 53)
print(d.groupby(["state31", "H", "G", "H_T"]).after31.mean() * 700 / 53)
print(d.groupby("agent").Y_all.mean())
print(d.groupby("agent").first_week.sum() / d.groupby("agent").Y_all.sum())
print(d.Y_all.sum(), d.Y_clean.sum())
