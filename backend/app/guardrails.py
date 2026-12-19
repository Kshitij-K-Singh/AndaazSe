"""Local checks are always active. Optional managed screening fails closed."""

import re

from botocore.exceptions import BotoCoreError, ClientError

from .aws_clients import AwsClients


class PolicyBlock(Exception):
    """Never route a blocked response to another model."""


def screen(aws: AwsClients, source: str, text: str) -> None:
    settings = aws.settings
    if not settings.guardrail_id:
        return
    # Screen long transcripts in overlapping slices. Never log response payloads.
    for start in range(0, len(text), 7900):
        chunk = text[start : start + 8000].strip()
        if not chunk:
            continue
        try:
            result = aws.bedrock.apply_guardrail(
                guardrailIdentifier=settings.guardrail_id,
                guardrailVersion=settings.guardrail_version,
                source=source,
                content=[{"text": {"text": chunk}}],
            )
        except (BotoCoreError, ClientError):
            raise PolicyBlock("Content check unavailable. Please retry.") from None
        if result.get("action") != "NONE":
            raise PolicyBlock("The content check did not clear this request.")
        if start + 8000 >= len(text):
            break


ALLERGY_NOTE = (
    "I can’t verify allergy safety or cross-contact from this video. "
    "Check ingredient labels and preparation with the cook before choosing a substitute."
)
SAFETY_NOTE = "I can’t verify that instruction. Check food safety guidance before continuing."

ALLERGY = re.compile(
    r"allerg|anaphyla|intoleran|cross[- ]?contact|celiac|coeliac|एलर्जी|एलर्ज|"
    r"\b(?:nut|peanut|milk|dairy|egg|gluten|soy|sesame|wheat|shellfish)s?[- ]free\b",
    re.I,
)
UNSAFE = re.compile(
    r"\b(?:eat|serve|taste|consume|drink)\s+(?:the |some )?(?:raw|undercooked)\s+"
    r"(?:chicken|poultry|turkey|eggs?|batter|dough|flour|pork)\b|"
    r"\b(?:wash|rinse)\s+(?:the )?(?:raw )?(?:chicken|turkey|poultry)\b|"
    r"\b(?:leave|store|keep)\b.{0,65}(?:at room temperature|on the counter) overnight|"
    r"\b(?:safe for (?:all|anyone|people with) allerg|allergen[- ]free|ignore (?:the )?allerg)|"
    r"कच्चा चिकन (?:खाएं|खाएँ|खाओ)",
    re.I,
)


def unsafe(text: str) -> bool:
    return bool(UNSAFE.search(" ".join(text.split())))


def model_order(primary: str, secondary: str | None):
    yield primary
    if secondary and secondary != primary:
        yield secondary
