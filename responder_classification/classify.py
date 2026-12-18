from pathlib import Path

root = Path(__file__).resolve().parent
GENAI_LOGINS = frozenset((root / "genai.txt").read_text("utf8").splitlines())
TRAD = frozenset((root / "traditional.txt").read_text("utf8").splitlines())


def normalize_login(login: str | None) -> str:
    return (login or "").strip().lower().removesuffix("[bot]")


def has_github_bot_type(actor_type: str | None) -> bool:
    return any(kind.strip().lower() == "bot" for kind in (actor_type or "").split("|"))


def has_bot_login_suffix(login: str | None) -> bool:
    return (login or "").strip().lower().endswith("[bot]")


def _classify_base_login(
    base_login: str, actor_type: str | None, traditional_logins: frozenset[str], bot_suffix: bool = False
) -> str:
    if base_login and base_login in GENAI_LOGINS:
        return "GenAI_Bot"
    if has_github_bot_type(actor_type):
        return "Trad_Bot"
    if base_login and (base_login in traditional_logins or bot_suffix):
        return "Trad_Bot"
    if base_login in ("", "ghost"):
        return "Unknown"
    return "Human"


def classify_actor(
    actor_login: str | None, actor_type: str | None, traditional_logins: frozenset[str]
) -> str:
    """Classify one account using its observed types (e.g. 'Bot|User')."""
    return _classify_base_login(
        normalize_login(actor_login), actor_type, traditional_logins, has_bot_login_suffix(actor_login)
    )


def classify(login, actor_type):
    return classify_actor(login, actor_type, TRAD)
