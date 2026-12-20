"""Provider helpers for optional Google Gemini inference and embeddings."""

import json
import os
from threading import Lock

import boto3
from pydantic import ValidationError
from strands.types.exceptions import MaxTokensReachedException, StructuredOutputException

from .config import Settings
from .guardrails import PolicyBlock

_SECRET_CACHE: dict[tuple[str, str], str] = {}
_CACHE_LOCK = Lock()
_SAFETY_REASONS = {
    "SAFETY",
    "RECITATION",
    "BLOCKLIST",
    "PROHIBITED_CONTENT",
    "SPII",
    "IMAGE_SAFETY",
    "IMAGE_PROHIBITED_CONTENT",
    "IMAGE_RECITATION",
}


async def gemini_structured(model, schema, blocks, prompt):
    messages = [{"role": "user", "content": blocks}]
    async for event in model.structured_output(schema, messages, prompt):
        if "output" in event:
            return event["output"]
    raise StructuredOutputException("Missing Gemini structured output.")


def parse_gemini_secret(raw: str) -> str:
    text = raw.strip()
    if not text:
        raise RuntimeError("Gemini API key secret is empty.")
    if text.startswith("{"):
        try:
            payload = json.loads(text)
        except json.JSONDecodeError:
            raise RuntimeError("Gemini API key secret must be valid JSON or a raw key.") from None
        if isinstance(payload, dict):
            for field in ("api_key", "GEMINI_API_KEY", "key"):
                value = payload.get(field)
                if isinstance(value, str) and value.strip():
                    return value.strip()
        raise RuntimeError("Gemini API key secret JSON is missing api_key.")
    return text


def resolve_gemini_api_key(settings: Settings, session=None) -> str:
    direct = os.getenv("GEMINI_API_KEY", "").strip()
    if direct:
        return direct
    arn = settings.gemini_api_key_secret_arn
    if not arn:
        raise RuntimeError("GEMINI_API_KEY_SECRET_ARN is required when LLM_PROVIDER=gemini.")
    cache_key = (settings.region, arn)
    with _CACHE_LOCK:
        if cache_key in _SECRET_CACHE:
            return _SECRET_CACHE[cache_key]
        boto_session = session or boto3.Session(region_name=settings.region)
        client = boto_session.client("secretsmanager")
        try:
            secret_string = client.get_secret_value(SecretId=arn)["SecretString"]
        except Exception:
            raise RuntimeError("Could not load Gemini API key from Secrets Manager.") from None
        key = parse_gemini_secret(secret_string)
        _SECRET_CACHE[cache_key] = key
        return key


def _http_options(read_timeout: float, total_max_attempts: int):
    from google.genai import types

    return types.HttpOptions(
        timeout=max(1, int(read_timeout * 1000)),
        retry_options=types.HttpRetryOptions(attempts=max(1, total_max_attempts)),
    )


def build_gemini_client(api_key: str, *, read_timeout: float = 30, total_max_attempts: int = 3):
    from google import genai

    return genai.Client(
        api_key=api_key,
        http_options=_http_options(read_timeout, total_max_attempts),
    )


def build_gemini_model(
    api_key: str,
    model_id: str,
    *,
    temperature: float,
    max_tokens: int,
    read_timeout: float,
    total_max_attempts: int,
    thinking_level: str = "LOW",
):
    from google.genai import types
    from strands.models.gemini import GeminiModel, _map_client_errors

    class JsonSchemaGeminiModel(GeminiModel):
        """Pass Pydantic JSON Schema via response_json_schema to avoid Schema field rejections."""

        async def structured_output(self, output_model, prompt, system_prompt=None, **kwargs):
            params = {
                **(self.config.get("params") or {}),
                "response_mime_type": "application/json",
                "response_json_schema": output_model.model_json_schema(),
            }
            request = self._format_request(prompt, None, system_prompt, params)
            with _map_client_errors(), self._get_client() as sync_client:
                async with sync_client.aio as client:
                    response = await client.models.generate_content(**request)
            candidates = getattr(response, "candidates", None) or []
            finish = str(getattr(candidates[0], "finish_reason", "")).upper() if candidates else ""
            blocked = getattr(getattr(response, "prompt_feedback", None), "block_reason", None)
            if blocked or any(reason in finish for reason in _SAFETY_REASONS):
                raise PolicyBlock("The content check did not clear this request.")
            if "MAX_TOKENS" in finish:
                raise MaxTokensReachedException("Gemini truncated the response.")
            text = getattr(response, "text", None)
            if not text:
                raise StructuredOutputException("Gemini returned empty structured output.")
            try:
                yield {"output": output_model.model_validate_json(text)}
            except ValidationError as exc:
                raise StructuredOutputException("Gemini structured output failed validation.") from exc

    return JsonSchemaGeminiModel(
        client_args={
            "api_key": api_key,
            "http_options": _http_options(read_timeout, total_max_attempts),
        },
        model_id=model_id,
        params={
            "temperature": temperature,
            "max_output_tokens": max_tokens,
            "thinking_config": types.ThinkingConfig(thinking_level=thinking_level),
        },
    )
