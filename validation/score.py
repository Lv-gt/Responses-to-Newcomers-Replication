"""Read the original Coding worksheet without third-party dependencies."""
from pathlib import Path
import zipfile, gzip, csv, json, argparse
from xml.etree import ElementTree as ET

codes = ('T1','T2','T3','P','S')
ids = {f'{i:03d}' for i in range(1,151)}

def worksheet(path):
    with zipfile.ZipFile(path) as z:
        strings = [''.join(e.itertext()) for e in ET.fromstring(z.read('xl/sharedStrings.xml'))] if 'xl/sharedStrings.xml' in z.namelist() else []
        sheet = ET.fromstring(z.read('xl/worksheets/sheet1.xml'))
    out = {}
    def cell(c):
        if c.find('{*}f') is not None:
            raise ValueError('Expected literal labels')
        t=c.get('t')
        v=c.findtext('{*}v')
        if t=='inlineStr': return ''.join(c.find('{*}is').itertext())
        return strings[int(v)] if t=='s' else (v or '')
    header=False
    for row in sheet.findall('.//{*}row'):
        r=int(row.get('r'))
        if r<4:continue
        fields={c.get('r').rstrip('0123456789'):cell(c) for c in row.findall('{*}c')}
        vals=[fields.get(col,'').strip() for col in 'BCDEFG']
        if r==4:
            header=vals==['Item ID',*codes]
            continue
        if not any(vals):continue
        key=vals[0].zfill(3)
        if key not in ids or key in out or not set(vals[1:]) <= {'0','1'}:
            raise ValueError(f'{path.name}: check row {r}')
        out[key]=dict(zip(codes,map(int,vals[1:])))
    if not header or set(out)!=ids:raise ValueError(f'{path.name}: expected header and exactly items 001-150')
    return out

home = Path(__file__).resolve().parent
items = json.loads((home / "items.json").read_text("utf8"))
db = {k: {x["item_id"]: x[k] for x in items} for k in ("unit_id", "source")}
db["sample_actor"] = db["source"]
groups = ("Human", "GenAI_Bot", "Trad_Bot")
if len(items)!=150 or set(db["unit_id"])!=ids:
    raise ValueError("Invalid item mapping")

def load(name):
    return worksheet(home / ("Annotation Worksheet_" + name + ".xlsx"))

def automated():
    lookup = {r["unit_id"]: r["item_id"] for r in items}
    out = {}
    with gzip.open(home.parent / "response_coding" / "labels.csv.gz", "rt", encoding="utf8") as f:
        for row in csv.DictReader(f):
            i = lookup.get(row["unit_id"])
            if i is None: continue
            if i in out or any(row[c] not in ("0","1") for c in codes):
                raise ValueError(f"Check Luna labels for item {i}")
            out[i] = {c:int(row[c]) for c in codes}
    if set(out)!=ids: raise ValueError("Missing Luna labels")
    return out

def ratio(a, b):
    return a / b if b else None


def scores(gold, pred, cats, group=None):
    indices = [i for i in gold if group is None or db["sample_actor"][i] == group]
    a, b, c, d = [
        sum((gold[i][t], pred[i][t]) == pair for i in indices for t in cats)
        for pair in ((1, 1), (0, 1), (1, 0), (0, 0))
    ]
    n = a + b + c + d
    expected = (a + b) * (a + c) + (c + d) * (b + d)
    return dict(
        n=n,
        gold=a + c,
        pred=a + b,
        TP=a,
        FP=b,
        FN=c,
        TN=d,
        precision=ratio(a, a + b),
        recall=ratio(a, a + c),
        F1=ratio(2 * a, 2 * a + b + c),
        kappa=ratio(n * (a + d) - expected, n * n - expected),
    )


def compute(adjudicated):
    A, B = load("A"), load("B")
    if len(set(db["unit_id"].values())) != 150 or any(
        list(db["sample_actor"].values()).count(g) != 50 for g in groups
    ):
        raise ValueError("Expected 150 responses, 50 per responder type")
    pred = automated()
    return dict(
        human_kappa={t: scores(A, B, [t])["kappa"] for t in codes},
        per_code={t: scores(adjudicated, pred, [t]) for t in codes},
        micro_precision_by_source={g: scores(adjudicated, pred, codes, g)["precision"] for g in groups},
        micro_by_source={g: scores(adjudicated, pred, codes, g) for g in groups},
        by_source_and_code={g: {t: scores(adjudicated, pred, [t], g) for t in codes} for g in groups},
    )



if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Compare A and B before adjudication and score Luna against adjudication.")
    parser.add_argument("--check",action="store_true",help="Compare all metrics with validation_metrics.json")
    result = compute(load("Adjudicated"))
    if parser.parse_args().check:
        if result != json.loads((home / "validation_metrics.json").read_text("utf8")):
            raise SystemExit("Validation results differ from the packaged metrics")
        print("Validation passed")
    else:
        print(json.dumps(result,indent=2))
