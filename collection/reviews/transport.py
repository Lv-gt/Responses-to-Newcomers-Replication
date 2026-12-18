
import os
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from urllib.parse import urlencode
import requests

STOP = threading.Event()
LOG_LOCK = threading.Lock()
LOG_FILE = None


def now():
    return datetime.now(timezone.utc).isoformat()


def log(text):
    line = f"[{time.strftime('%H:%M:%S')}] {text}"
    with LOG_LOCK:
        print(line, flush=True)
        if LOG_FILE:
            LOG_FILE.write(line + "\n")
            LOG_FILE.flush()


def safe_error(exc):
    text = re.sub(r"(?:github_pat_|gh[pousr]_)[A-Za-z0-9_]+", "[TOKEN]", str(exc))
    text = re.sub(r"(https?://)[^\s/]+@", r"\1[REDACTED]@", text)
    text = re.sub(r"(?i)bearer\s+\S+", "Bearer [TOKEN]", text)
    return text.replace("\n", " ")[:800]


class ApiFailure(Exception):
    def __init__(self, message, terminal=False):
        super().__init__(message)
        self.terminal = terminal


class FatalAuth(Exception):
    pass


class RunLock:
    def __init__(self, path):
        self.path = path

    def __enter__(self):
        self.handle = open(self.path, "a+b")
        if self.handle.tell() == 0:
            self.handle.write(b"0")
            self.handle.flush()
        self.handle.seek(0)
        try:
            if os.name == "nt":
                import msvcrt

                msvcrt.locking(self.handle.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl

                fcntl.flock(self.handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            self.handle.close()
            raise RuntimeError("Another process is writing this output directory")
        return self

    def __exit__(self, *args):
        self.handle.close()


class Client:
    def __init__(self, token):
        self.session = requests.Session()
        self.session.headers.update(
            {
                "Authorization": f"Bearer {token}",
                "Accept": "application/vnd.github+json",
                "X-GitHub-Api-Version": "2022-11-28",
                "User-Agent": "newcomer-study",
            }
        )
        self.ready_at = 0
        self.next_request = 0
        self.requests = 0
        self.label = "worker"

    def pause(self, seconds):
        if STOP.wait(max(0, seconds)):
            raise InterruptedError("Stopped")

    def request(self, method, url, body=None):
        for attempt in range(6):
            if STOP.is_set():
                raise InterruptedError("Stopped")
            self.pause(max(self.ready_at - time.time(), self.next_request - time.monotonic()))
            self.next_request = time.monotonic() + 0.8
            delay = min(60, 2**attempt)
            try:
                self.requests += 1
                response = self.session.request(method, url, json=body, timeout=(15, 60))
                if response.status_code == 401:
                    raise FatalAuth("Token rejected (401); fix token and resume")
                if response.status_code == 200:
                    value = response.json()
                    rate = (
                        ((value.get("data") or {}).get("rateLimit") or {})
                        if isinstance(value, dict)
                        else {}
                    )
                    if rate.get("remaining") == 0 and rate.get("resetAt"):
                        self.ready_at = max(
                            self.ready_at,
                            datetime.fromisoformat(rate["resetAt"].replace("Z", "+00:00")).timestamp()
                            + 3,
                        )
                    if response.headers.get("X-RateLimit-Remaining") == "0":
                        self.ready_at = (
                            float(response.headers.get("X-RateLimit-Reset", time.time() + 60)) + 3
                        )
                    errors = value.get("errors", []) if isinstance(value, dict) else []
                    transient = any(
                        any(
                            w in str(e).lower()
                            for w in (
                                "rate_limit",
                                "rate limit",
                                "timeout",
                                "timed out",
                                "something went wrong",
                                "resource limit",
                            )
                        )
                        for e in errors
                    )
                    if not transient:
                        return value, response.links
                    error = "GraphQL transient error"
                    delay = min(300, 15 * 2**attempt)
                else:
                    error = f"HTTP {response.status_code}"
                    if response.status_code in (404, 410, 451):
                        raise ApiFailure(error, terminal=True)
                    if (
                        response.status_code not in (403, 408, 409, 425, 429, 499)
                        and response.status_code < 500
                    ):
                        raise ApiFailure(error)
                    if response.status_code in (403, 429):
                        delay = max(delay, float(response.headers.get("Retry-After", 0)))
                        if response.headers.get("X-RateLimit-Remaining") == "0":
                            delay = max(
                                delay,
                                float(response.headers.get("X-RateLimit-Reset", time.time() + 60))
                                - time.time()
                                + 3,
                            )
                        else:
                            delay = max(delay, min(300, 10 * 2**attempt))
            except (requests.RequestException, ValueError) as exc:
                error = safe_error(exc)
            if attempt == 5:
                raise ApiFailure(error + "; retries exhausted")
            log(f"{self.label}: {error}; retry {attempt + 1}/6 in {delay:.0f}s")
            self.pause(delay)

    def get(self, path, params=None):
        url = path if path.startswith("https://api.github.com/") else "https://api.github.com" + path
        if params:
            url += "?" + urlencode(params)
        return self.request("GET", url)

    def graphql(self, query):
        return self.request("POST", "https://api.github.com/graphql", {"query": query})[0]


def tokens(path, maximum):
    values = list(
        dict.fromkeys(
            s.strip().strip(",").strip().strip("\"'")
            for s in path.read_text(encoding="utf-8-sig").splitlines()
            if s.strip() and not s.strip().startswith("#")
        )
    )
    accounts, result = set(), []

    def inspect(value):
        client = Client(value)
        try:
            user, _ = client.get("/user")
            client.label = user["login"]
            return client, user["id"]
        except (ApiFailure, FatalAuth, KeyError) as exc:
            client.session.close()
            log(f"Credential unavailable: {safe_error(exc)}")
            return None, None

    pool = ThreadPoolExecutor(max_workers=min(4, maximum))
    try:
        for offset in range(0, len(values), 4):
            for client, identity in pool.map(inspect, values[offset : offset + 4]):
                if client is not None:
                    if identity not in accounts and len(result) < maximum:
                        accounts.add(identity)
                        result.append(client)
                        log(f"Account {client.label} ready")
                    else:
                        client.session.close()
            if len(result) >= maximum:
                break
    except BaseException:
        STOP.set()
        raise
    finally:
        pool.shutdown(wait=True, cancel_futures=True)
    if not result:
        raise RuntimeError("No usable distinct GitHub accounts")
    return result
