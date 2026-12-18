import re

SLASH = re.compile(r"^\s*/([a-z][a-z0-9_-]*)(?=\s|$|[,:;])", re.I)
JENKINS = re.compile(r"^\s*jenkins\b[^\r\n]{0,120}\btest\b", re.I)
BORS = re.compile(r"^\s*@bors\s+(r[+=-]|try\b)", re.I)
MENTION_TRIGGER = re.compile(
    r"^\s*@([a-z0-9_-]*bot[a-z0-9_-]*|cursor|copilot|coderabbitai|blueorangutan)(?:\[bot\])?\s+"
    r"(test|retest|review|merge|package|cherry-pick|backport|run)(?=\s|$)",
    re.I,
)
PLAIN_TRIGGER = re.compile(
    r"^\s*(buildkite\b[^\r\n]{0,60}\btest\b|build_jenkins\b|run buildall\b|\[approve ci\])", re.I
)


def command_name(text):
    match = SLASH.match(text)
    if match:
        return "/" + match[1].lower()
    if JENKINS.match(text):
        return "Jenkins test"
    if BORS.match(text):
        return "@bors"
    mention = MENTION_TRIGGER.match(text)
    if mention:
        return "@" + mention[1].lower() + " " + mention[2].lower()
    named = PLAIN_TRIGGER.match(text)
    if named:
        return named[1].lower()
    return ""
