"""Bounded, shared-token official GitHub transport. Standard library only."""

import http.client
import json
import queue
import threading
import time
import urllib.error
import urllib.parse
import urllib.request

STOP = threading.Event()
PRINT_LOCK = threading.Lock()
LOG_FILE = None


def log(message):
    with PRINT_LOCK:
        line = time.strftime("[%H:%M:%S] ") + message
        print(line, flush=True)
        if LOG_FILE is not None:
            LOG_FILE.write(line + "\n")
            LOG_FILE.flush()


class RequestFailure(Exception):
    def __init__(self, message, http_status=None, permanent=False):
        super().__init__(message)
        self.http_status, self.permanent = http_status, permanent


class API:
    def __init__(self, tokens, opener=None):
        self.pool, self.lock = queue.PriorityQueue(), threading.Lock()
        self.opener = opener or urllib.request.urlopen
        self.active, self.calls, self.last_wait = len(tokens), 0, 0.0
        for i, token in enumerate(tokens, 1):
            self.pool.put([0.0, i, token])

    def acquire(self):
        while not STOP.is_set():
            try:
                slot = self.pool.get(timeout=0.5)
            except queue.Empty:
                if self.active == 0:
                    raise RequestFailure("All tokens rejected; replace token file and resume.")
                continue
            wait = slot[0] - time.time()
            if wait <= 0:
                return slot
            self.pool.put(slot)
            with self.lock:
                if time.monotonic() - self.last_wait >= 20:
                    log(
                        f"Tokens cooling; earliest queued availability in {int(wait) + 1}s. Checkpoints retained."
                    )
                    self.last_wait = time.monotonic()
            STOP.wait(min(1, wait))
        raise InterruptedError("Stopped")

    def request(self, url, params=None, query=None):
        if query is not None:
            url = "https://api.github.com/graphql"
        elif url.startswith("/"):
            url = "https://api.github.com" + url
        parsed = urllib.parse.urlparse(url)
        if parsed.scheme != "https" or parsed.netloc != "api.github.com":
            raise ValueError("Only the official GitHub API host is permitted")
        if params:
            url += ("&" if "?" in url else "?") + urllib.parse.urlencode(params)
        ordinary = switches = 0
        error = "Request failed"
        while ordinary < 3 and switches < 40:
            slot = self.acquire()
            disabled = False
            try:
                headers = {
                    "Authorization": "Bearer " + slot[2],
                    "Accept": "application/vnd.github+json",
                    "X-GitHub-Api-Version": "2022-11-28",
                    "User-Agent": "creation-snapshot",
                }
                body = json.dumps({"query": query}).encode("utf-8") if query is not None else None
                if body is not None:
                    headers["Content-Type"] = "application/json"
                req = urllib.request.Request(url, data=body, headers=headers)
                with self.lock:
                    self.calls += 1
                with self.opener(req, timeout=60) as response:
                    data = json.loads(response.read())
                    if response.headers.get("X-RateLimit-Remaining") == "0":
                        slot[0] = float(response.headers.get("X-RateLimit-Reset", time.time() + 60)) + 2
                    links = {}
                    for item in response.headers.get("Link", "").split(","):
                        if 'rel="next"' in item:
                            links["next"] = True
                if isinstance(data, dict) and data.get("errors"):
                    kinds = {v.get("type", "") for v in data["errors"] if isinstance(v, dict)}
                    if "RATE_LIMITED" in kinds:
                        slot[0] = max(slot[0], time.time() + 60)
                        switches += 1
                        continue
                    error = "GraphQL errors: " + ",".join(sorted(kinds or {"unknown"}))
                    ordinary += 1
                else:
                    slot[0] = max(slot[0], time.time() + 0.35)
                    return data, links
            except urllib.error.HTTPError as exc:
                error = "HTTP " + str(exc.code)
                if exc.code == 401:
                    disabled = True
                    with self.lock:
                        self.active -= 1
                    switches += 1
                    log(f"Token #{slot[1]} rejected HTTP 401; disabled; switching token.")
                    continue
                if exc.code in (403, 429):
                    remaining = exc.headers.get("X-RateLimit-Remaining")
                    retry = exc.headers.get("Retry-After")
                    if exc.code == 429 or remaining == "0" or retry:
                        slot[0] = max(
                            time.time() + float(retry or 60),
                            float(exc.headers.get("X-RateLimit-Reset") or 0) + 2,
                        )
                        switches += 1
                        continue
                if exc.code in (404, 410, 422, 451):
                    raise RequestFailure(error, exc.code, True) from None
                ordinary += 1
            except (OSError, ValueError, http.client.HTTPException) as exc:
                error = type(exc).__name__
                ordinary += 1
                log(f"Interrupted response ({error}); retry {ordinary}/3.")
            finally:
                if not disabled:
                    self.pool.put(slot)
            if ordinary < 3:
                if STOP.wait(2 ** max(0, ordinary - 1)):
                    raise InterruptedError("Stopped")
        raise RequestFailure(error + "; bounded retries exhausted")
