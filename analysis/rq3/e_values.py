from pathlib import Path
from math import sqrt
import csv, json

folder = Path(__file__).resolve().parents[2] / "estimation"


def e_value(x):
    ratio = max(x, 1 / x)
    return ratio + sqrt(ratio * (ratio - 1))


def e_values():
    for model in ("E1", "R3_E1", "E2a", "R3_E2a"):
        for row in json.loads((folder / (model + ".json")).read_bytes())["rows"]:
            if "irr" not in row:
                continue
            bound = max(row["low"], min(1, row["high"]))
            yield [model, row["comparison"], e_value(row["irr"]), e_value(bound)]


if __name__ == "__main__":
    with open("e_values.csv", "w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["model", "comparison", "E_value", "CI_E_value"])
        writer.writerows(e_values())
