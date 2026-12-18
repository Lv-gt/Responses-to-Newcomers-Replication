import gzip, json, sys
from datetime import datetime
from pathlib import Path
import pyarrow as pa
from tables_common import LABELS, SUBJECTS, SUPPORTS, pq

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "responder_classification"))
from classify import normalize_login


def records(name):
    directory = ROOT / "data"
    if name == "responses":
        paths = [directory / f"responses_{part:02d}.jsonl.gz" for part in range(1, 8)]
    else:
        paths = [directory / f"{name}.jsonl.gz"]
    for path in paths:
        with gzip.open(path, "rb") as stream:
            yield from map(json.loads, stream)


def unit(slot, zero, bits, body_size, parts, body):
    account = normalize_login(slot["login"]) or (
        f"id:{slot['actor_id']}" if slot["actor_id"] is not None else None
    )
    at = int(datetime.fromisoformat(slot["time"].replace("Z", "+00:00")).timestamp())
    source = slot["responder_class"]

    return dict(
        unit_id=slot["unit_id"],
        rank=slot["rank"],
        time=at,
        source=source,
        actor=account,
        bits=bits,
        rule_zero=zero,
        review=slot["kind"] == "review",
        state=slot["state"],
        body_chars=body_size,
        raw_body_chars=slot["raw_body_chars"],
        inline_chars=sum(parts),
        inline_lengths=parts,
        inline_total=slot["inline_total"],
        human_body=body if source == "H" else None,
    )


def config(h, g, b):
    return (5 if h and g else 4 if h else 3 if g else 2 if b else 1), 4 * h + 2 * g + b


def extract(pr, units):
    by_actor = {s: [u for u in units if u["source"] == s] for s in SUBJECTS}
    has = {s: bool(v) for s, v in by_actor.items()}
    c5, c8 = config(has["H"], has["G"], has["B"])
    result = dict(
        pr,
        units=units,
        config5=c5,
        config8=c8,
        answered=bool(units),
        only_U=has["U"] and c5 == 1,
        NoPrior=pr["prior_prs"] == 0,
    )
    first = units[0] if units else None
    result.update(
        first_source=first["source"] if first else None,
        first_label_bits=first["bits"] if first else None,
        first_seconds=first["seconds"] if first else None,
    )
    for source, group in by_actor.items():
        result[source] = has[source]
        result[f"{source}_n"] = len(group)
        result[f"{source}_first_hours"] = group[0]["seconds"] / 3600 if group else None
        if source == "U":
            continue
        union = 0
        for item in group:
            union |= item["bits"]
        for j, label in enumerate(LABELS):
            result[f"{source}_{label}"] = bool(union & (1 << j))
        result[f"{source}_T12"] = bool(union & 3)
        result[f"{source}_T"] = bool(union & 7)
        result[f"{source}_none"] = bool(group) and union == 0
        result[f"{source}_first_T_hours"] = next(
            (item["seconds"] / 3600 for item in group if item["bits"] & 7), None
        )
    human = by_actor["H"]
    first_g = result["G_first_hours"]
    result.update(
        H_distinct=len({row["actor"] for row in human if row["actor"] is not None}),
        human_span_hours=(human[-1]["seconds"] - human[0]["seconds"]) / 3600 if human else None,
        later_H_after_first_seconds=next((u["seconds"] for u in units[1:] if u["source"] == "H"), None),
        G_1h=first_g is not None and first_g < 1,
        ladder=4
        if result["H_T3"]
        else 3
        if result["H_T12"]
        else 2
        if result["H_P"] or result["H_S"]
        else 1
        if human
        else 0,
    )

    return result


def schema():
    text = pa.string()
    number = pa.int64()
    floating = pa.float64()
    flag = pa.bool_()
    nested = pa.struct(
        [
            ("unit_id", text),
            ("rank", pa.int8()),
            ("seconds", number),
            ("source", text),
            ("post_decision", flag),
            ("actor", text),
            ("bits", pa.uint8()),
            ("rule_zero", flag),
            ("review", flag),
            ("state", text),
            ("body_chars", number),
            ("raw_body_chars", number),
            ("inline_chars", number),
            ("inline_lengths", pa.list_(number)),
            ("inline_total", number),
            ("human_body", text),
        ]
    )
    fields = []
    for names, dtype in (
        (
            "pr_id repo_id repository author_id cohort quarter first_source state31 merged_actor_class closed_actor_class",
            text,
        ),
        (
            "created_epoch decision_epoch first_seconds later_H_after_first_seconds agent config5 config8 ladder "
            "first_label_bits H_distinct Y_all Y_clean",
            number,
        ),
        ("prior_prs prior_merged_prs account_age_days human_span_hours terminal31_hours", floating),
        ("NoPrior answered only_U nonauthor_human_terminal G_1h", flag),
    ):
        fields.extend((name, dtype) for name in names.split())
    for source in SUBJECTS:
        fields.extend([(source, flag), (f"{source}_n", number), (f"{source}_first_hours", floating)])
        if source != "U":
            fields.extend((f"{source}_{name}", flag) for name in SUPPORTS)
            fields.append((f"{source}_first_T_hours", floating))
    return pa.schema([*fields, ("units", pa.list_(nested))])


def rows():
    import sqlite3
    from contextlib import closing

    codes = {}
    for x in records("response_codes"):
        bits = sum(int(x[k]) << j for j, k in enumerate(LABELS))
        codes[x["unit_id"]] = (
            bool(x["rule_zero"]),
            bits,
            x["body_chars"],
            x["inline_lengths"],
            x["source"],
        )
    bodies = {}
    for part in range(1, 11):
        path = ROOT / "response_coding" / f"inputs_{part:02d}.jsonl.gz"
        with gzip.open(path, "rb") as stream:
            for row in map(json.loads, stream):
                uid = row["unit_id"]
                if codes[uid][-1] == "H":
                    bodies[uid] = row["body"]
    with closing(sqlite3.connect("")) as db:
        db.execute(
            "CREATE TABLE units(pr TEXT,rank INTEGER,payload TEXT, PRIMARY KEY(pr,rank)) WITHOUT ROWID"
        )
        for slot in records("responses"):
            zero, bits, size, parts, source = codes.pop(slot["unit_id"])
            body = bodies.pop(slot["unit_id"]) if source == "H" and not zero else ""
            values = unit(slot, zero, bits, size, parts, body)
            db.execute(
                "INSERT INTO units VALUES(?,?,?)", (slot["pr_id"], slot["rank"], json.dumps(values))
            )
        for pr in records("first_prs"):
            data = db.execute("SELECT payload FROM units WHERE pr=? ORDER BY rank", (pr["pr_id"],))
            units = [json.loads(x[0]) for x in data]
            for u in units:
                u["post_decision"] = (
                    pr["decision_epoch"] is not None and u["time"] >= pr["decision_epoch"]
                )
                u["seconds"] = u.pop("time") - pr["created_epoch"]
            yield extract(pr, units)


if __name__ == "__main__":
    from itertools import islice

    stream = rows()
    with pq.ParquetWriter("newcomer_level.parquet", schema(), compression="zstd") as writer:
        while batch := list(islice(stream, 4000)):
            writer.write_table(pa.Table.from_pylist(batch, schema=schema()))
