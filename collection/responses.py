"""Read a public PR and the three response channels using a supplied GitHub credential."""

import os, sys, json, re
from urllib.request import Request, urlopen
from urllib.parse import urlsplit


def fetch(route):
    url = "https://api.github.com" + route
    while url:
        if urlsplit(url).scheme != "https" or urlsplit(url).netloc != "api.github.com":
            raise ValueError("Unexpected API origin")
        req = Request(
            url,
            headers={
                "Authorization": "Bearer " + os.environ["GITHUB_TOKEN"],
                "Accept": "application/vnd.github+json",
                "User-Agent": "newcomer-study",
            },
        )
        with urlopen(req, timeout=60) as response:
            records = json.load(response)
            links = response.headers.get("Link", "")
        yield from records if isinstance(records, list) else [records]
        nxt = re.search(r'<([^>]+)>;\s*rel="next"', links)
        url = nxt.group(1) if nxt else None


def records(repo, number):
    if not re.fullmatch(r"[\w.-]+/[\w.-]+", repo) or int(number) <= 0:
        raise ValueError("Supply owner/repo and PR number")
    pr = f"/repos/{repo}/pulls/{int(number)}"
    for kind, path in [
        ("first_pr", pr),
        ("issue_comment", f"/repos/{repo}/issues/{int(number)}/comments"),
        ("review", pr + "/reviews"),
        ("inline", pr + "/comments"),
    ]:
        for item in fetch(path + "?per_page=100"):
            yield {"channel": kind, "item": item}


if __name__ == "__main__":
    for row in records(sys.argv[1], sys.argv[2]):
        print(json.dumps(row))
