from pathlib import Path
import sys, json, re, subprocess

OUT = Path(__file__).resolve().parent


def enc(x):
    return json.dumps(x, ensure_ascii=False, separators=(",", ":"))


HTML = re.compile(r"<!--.*?-->", re.S)


class Cleaner:
    def __init__(self):
        self.child = subprocess.Popen(
            ["pwsh", "-NoProfile", "-File", str(OUT / "strip_service.ps1")],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf8",
        )

    def clean(self, values):
        values = [HTML.sub("", s or "").strip() for s in values]
        ids = [i for i, s in enumerate(values) if ">" in s]
        for start in range(0, len(ids), 200):
            group = ids[start : start + 200]
            self.child.stdin.write(enc([values[i] for i in group]) + "\n")
            self.child.stdin.flush()
            reply = self.child.stdout.readline()
            if not reply:
                raise RuntimeError(self.child.stderr.read()[-1000:])
            clean = json.loads(reply)

            for i, s in zip(group, clean, strict=True):
                values[i] = s
        return values

    def close(self):
        self.child.stdin.close()
        self.child.wait(timeout=30)
        error = self.child.stderr.read() if self.child.returncode else ""
        self.child.stdout.close()
        self.child.stderr.close()
        if self.child.returncode:
            raise RuntimeError(error)


def prepare(records):
    cleaner = Cleaner()
    try:
        for row in records:
            values = [row["body"]] + [x["body"] for x in row["inline"][:10]]
            body, *parts = cleaner.clean(values)
            if body or any(parts):
                yield dict(unit_id=row["unit_id"], body=body[:5000], inline=[x[:2500] for x in parts])
    finally:
        cleaner.close()


if __name__ == "__main__":
    for row in prepare(map(json.loads, sys.stdin.buffer)):
        print(enc(row))
