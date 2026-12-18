import re
from difflib import SequenceMatcher

DAY = 86400
BACKPORT = re.compile(r"\bback[ -]?port\w*\b|\bcherry[- ]pick\w*\b|\[release[-_/][^\]]+\]", re.I)
RESUBMIT = re.compile(r"\b(?:replaces?|supersedes?|re[ -]?opens?|re[ -]?opened)\b", re.I)
SPLIT = re.compile(r"\bsplit\b|\bpart\s+of\b|\bfollow[- ]?up\b", re.I)


def possible_reference(body, repository, number):
    local = rf"(?<![\w/#.-])\#{number}(?!\w)"
    qualified = rf"(?<![\w./-]){re.escape(repository)}\#{number}(?!\w)"
    url = rf"https?://github\.com/{re.escape(repository)}/pull/{number}(?!\d)"
    return bool(re.search("|".join((local, qualified, url)), body, flags=re.I))


def normal_title(title):
    return " ".join(re.findall(r"\w+", (title or "").casefold()))


def relationship(
    repository,
    number,
    initial_title,
    initial_files,
    title,
    body,
    later_files,
    file_count,
    base,
    default,
    at,
    requests,
):
    initial_title = normal_title(initial_title)
    overlap = initial_files & later_files
    jaccard = None
    if initial_files and later_files and file_count is not None and len(later_files) == int(file_count):
        jaccard = len(overlap) / len(initial_files | later_files)
    follow_title = normal_title(title)
    similar = (
        initial_title
        and follow_title
        and SequenceMatcher(None, initial_title, follow_title, autojunk=False).ratio() >= 0.9
    )
    replacement = bool(body and RESUBMIT.search(body))
    reference = bool(body and possible_reference(body, repository, number))
    split = bool(body and SPLIT.search(body))
    split_requested = bool(overlap and any(0 < at - t <= 7 * DAY for t in requests))
    no_content = not (title is not None or body is not None or later_files)
    if no_content:
        category = "unknown_content"
    elif (
        (base and default and base != default)
        or (title and BACKPORT.search(title))
        or (reference and jaccard is not None and jaccard >= 0.8)
    ):
        category = "backport"
    elif similar or replacement or (jaccard is not None and jaccard >= 0.5):
        category = "resubmit"
    elif split or split_requested:
        category = "split"
    else:
        category = "independent"
    return category
