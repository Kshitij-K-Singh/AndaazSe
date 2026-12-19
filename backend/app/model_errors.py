"""Failures eligible for one alternate-model attempt, never policy interventions."""

from botocore.exceptions import BotoCoreError, ClientError
from strands.types.exceptions import (
    ContextWindowOverflowException,
    MaxTokensReachedException,
    ModelNetworkException,
    ModelThrottledException,
    StructuredOutputException,
)

from .guardrails import PolicyBlock

MODEL_ERRORS: tuple[type[Exception], ...] = (
    BotoCoreError,
    ClientError,
    TimeoutError,
    ValueError,
    ContextWindowOverflowException,
    MaxTokensReachedException,
    ModelNetworkException,
    ModelThrottledException,
    StructuredOutputException,
)
try:
    from google.genai.errors import APIError as GeminiAPIError

    MODEL_ERRORS += (GeminiAPIError,)
except ImportError:
    pass


def check_stop(result):
    if getattr(result, "stop_reason", None) in ("guardrail_intervened", "content_filtered"):
        raise PolicyBlock("The content check did not clear this request.")
