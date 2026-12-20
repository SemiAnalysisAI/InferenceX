"""GitHub REST actor fixtures."""

from infx.bot_identity import BOT_ID, BOT_LOGIN


def actor_user(login=BOT_LOGIN):
    return {"login": login, "id": BOT_ID if login == BOT_LOGIN else 1}
