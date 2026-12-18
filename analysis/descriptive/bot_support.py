import pyarrow.parquet as pq
from pathlib import Path

f = Path(__file__).with_name("newcomer_level.parquet")
n = p = 0
for b in pq.ParquetFile(f).iter_batches(
    columns=["cohort", "units.list.element.source", "units.list.element.bits"], batch_size=4000
):
    for x in b.to_pylist():
        if x["cohort"] != "recent":
            continue
        for r in x["units"]:
            if r["source"] == "B" and r["bits"] & 16:
                n += 1
                p += bool(r["bits"] & 8)
                break
print("P and S", p, n, p / n)
