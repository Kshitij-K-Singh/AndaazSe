"""Atomic per-session recipe and chat allowances, reset at midnight UTC."""

from datetime import UTC, datetime, timedelta
from typing import Literal

from boto3.dynamodb.conditions import Attr

LIMITS = {"uploads": 3, "chats": 60}


class QuotaExceeded(Exception):
    pass


def consume(table, session_id: str, kind: Literal["uploads", "chats"]):
    now = datetime.now(UTC)
    counter = Attr(kind)
    try:
        table.update_item(
            Key={"PK": f"QUOTA#{session_id}#{now:%Y%m%d}", "SK": "COUNTER"},
            UpdateExpression="SET ttl_epoch = if_not_exists(ttl_epoch, :ttl) ADD #counter :one",
            ExpressionAttributeNames={"#counter": kind},
            ExpressionAttributeValues={
                ":one": 1,
                ":ttl": int((now + timedelta(days=2)).timestamp()),
            },
            ConditionExpression=counter.not_exists() | counter.lt(LIMITS[kind]),
        )
    except table.meta.client.exceptions.ConditionalCheckFailedException:
        label = "recipe uploads" if kind == "uploads" else "chat messages"
        raise QuotaExceeded(
            f"You've used today's {LIMITS[kind]} {label}. Please try again after midnight UTC."
        ) from None
