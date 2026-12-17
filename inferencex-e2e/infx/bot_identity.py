"""GitHub's actor filter takes a login; account ownership uses the immutable REST ID."""

BOT_LOGIN = "butter-robot-infx"
BOT_ID = 256449835


def is_bot(user: object) -> bool:
    return isinstance(user, dict) and user.get("id") == BOT_ID
