import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import numpy as np
import pytest
from app import providers
from app.config import Settings
from app.copilot import copilot_agent
from app.guardrails import PolicyBlock
from app.pipeline import rag_indexer, synthesis_agent
from app.schemas import CopilotOut, StructuredRecipe
from strands.types.exceptions import StructuredOutputException


def _gemini_settings(secret_arn="arn:aws:secretsmanager:ap-south-1:123456789012:secret:test-key"):
    return Settings(
        region="ap-south-1",
        bucket="local-media",
        table="local-table",
        synthesis_model_id="gemini-3.5-flash-lite",
        embed_model_id="gemini-embedding-2",
        demo_recipe_id="demo",
        copilot_model_id="gemini-3.5-flash-lite",
        llm_provider="gemini",
        gemini_api_key_secret_arn=secret_arn,
    )


def test_settings_rejects_unknown_provider():
    with pytest.raises(ValueError, match="LLM_PROVIDER"):
        Settings(
            "ap-south-1",
            "b",
            "t",
            "m",
            "e",
            "demo",
            copilot_model_id="m",
            llm_provider="invalid",
        )


def test_parse_gemini_secret_supports_json_and_raw_without_leaking():
    assert providers.parse_gemini_secret('{"api_key":"k1"}') == "k1"
    assert providers.parse_gemini_secret('{"GEMINI_API_KEY":"k2"}') == "k2"
    assert providers.parse_gemini_secret("raw-key") == "raw-key"
    with pytest.raises(RuntimeError) as exc:
        providers.parse_gemini_secret('{"wrong":"sensitive-value"}')
    assert "sensitive-value" not in str(exc.value)


def test_resolve_gemini_api_key_caches_secrets_manager_lookup(monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    providers._SECRET_CACHE.clear()
    settings = _gemini_settings()
    sm = Mock()
    sm.get_secret_value.return_value = {"SecretString": '{"api_key":"cached-secret"}'}
    session = Mock()
    session.client.return_value = sm
    try:
        assert providers.resolve_gemini_api_key(settings, session) == "cached-secret"
        assert providers.resolve_gemini_api_key(settings, session) == "cached-secret"
        assert sm.get_secret_value.call_count == 1
    finally:
        providers._SECRET_CACHE.clear()


def test_gemini_embed_and_write_index_batch_and_normalize(aws, monkeypatch):
    gemini_client = Mock()
    vec1 = [3.0, 4.0] + [0.0] * 510
    vec2 = [0.0, 5.0] + [0.0] * 510
    gemini_client.models.embed_content.side_effect = lambda *, model, contents, config: (
        SimpleNamespace(
            embeddings=[
                SimpleNamespace(values=vec1 if i == 0 else vec2)
                for i in range(len(contents))
            ]
        )
    )
    aws.settings = _gemini_settings()
    aws.gemini = gemini_client
    single = rag_indexer.embed(aws.embedder, "gemini-embedding-2", "roast carrots")
    assert single.shape == (512,)
    assert np.isclose(np.linalg.norm(single), 1.0)
    assert np.allclose(single[:2], [0.6, 0.8])

    gemini_client.models.embed_content.reset_mock()
    keys = rag_indexer.write_index(
        aws, "rec_test", [{"search_text": "first"}, {"search_text": "second"}]
    )
    assert gemini_client.models.embed_content.call_count == 1
    matrix, chunks = rag_indexer.read_index(aws, keys)
    assert matrix.shape == (2, 512)
    assert np.allclose(np.linalg.norm(matrix, axis=1), [1.0, 1.0])
    assert len(chunks) == 2


def test_gemini_structured_output_uses_response_json_schema(recipe, monkeypatch):
    model = providers.build_gemini_model(
        "test-key",
        "gemini-3.5-flash-lite",
        temperature=0.1,
        max_tokens=5000,
        read_timeout=180,
        total_max_attempts=3,
    )
    captured = {}

    async def fake_generate(**request):
        captured.update(request)
        return SimpleNamespace(
            text=recipe.model_dump_json(),
            candidates=[SimpleNamespace(finish_reason="STOP")],
        )

    fake_client = SimpleNamespace(
        aio=SimpleNamespace(models=SimpleNamespace(generate_content=AsyncMock(side_effect=fake_generate)))
    )
    monkeypatch.setattr(model, "_get_client", lambda: fake_client)

    async def run():
        return [
            item
            async for item in model.structured_output(
                StructuredRecipe, [{"role": "user", "content": [{"text": "hi"}]}], "sys"
            )
        ]

    events = asyncio.run(run())
    assert events[0]["output"].dish_name == recipe.dish_name
    cfg = captured["config"]
    assert cfg["response_mime_type"] == "application/json"
    assert "response_json_schema" in cfg and "response_schema" not in cfg


def test_gemini_structured_output_maps_safety_and_invalid_json(monkeypatch):
    model = providers.build_gemini_model(
        "test-key",
        "gemini-3.5-flash-lite",
        temperature=0.2,
        max_tokens=1000,
        read_timeout=10,
        total_max_attempts=1,
    )

    async def blocked(**request):
        return SimpleNamespace(text="", candidates=[SimpleNamespace(finish_reason="SAFETY")])

    fake_blocked = SimpleNamespace(
        aio=SimpleNamespace(models=SimpleNamespace(generate_content=AsyncMock(side_effect=blocked)))
    )
    monkeypatch.setattr(model, "_get_client", lambda: fake_blocked)

    async def run():
        return [
            item
            async for item in model.structured_output(
                CopilotOut, [{"role": "user", "content": [{"text": "hi"}]}], "sys"
            )
        ]

    with pytest.raises(PolicyBlock):
        asyncio.run(run())

    async def bad_json(**request):
        return SimpleNamespace(text="{bad", candidates=[SimpleNamespace(finish_reason="STOP")])

    fake_bad = SimpleNamespace(
        aio=SimpleNamespace(models=SimpleNamespace(generate_content=AsyncMock(side_effect=bad_json)))
    )
    monkeypatch.setattr(model, "_get_client", lambda: fake_bad)
    with pytest.raises(StructuredOutputException):
        asyncio.run(run())


def test_synthesis_and_copilot_select_gemini_model(recipe, manifest, tmp_path, monkeypatch):
    settings = _gemini_settings()
    for f in manifest:
        (tmp_path / f"{f.frame_id}.jpg").write_bytes(b"img")
    called = []

    def fake_build(*args, **kwargs):
        called.append((args[1], kwargs["max_tokens"], kwargs["read_timeout"]))
        m = Mock()
        return m

    monkeypatch.setattr(synthesis_agent, "build_gemini_model", fake_build)
    fake_agent = Mock(return_value=SimpleNamespace(structured_output=recipe, stop_reason="end_turn"))
    monkeypatch.setattr(synthesis_agent, "Agent", Mock(return_value=fake_agent))
    transcript = SimpleNamespace(words=[], languages_detected=["hi-IN"])
    out = synthesis_agent.synthesize(
        settings, transcript, manifest, tmp_path, 20.0, None, gemini_api_key="test-key"
    )
    assert out == recipe
    assert called[0] == ("gemini-3.5-flash-lite", 12000, 180)

    monkeypatch.setattr(copilot_agent, "build_gemini_model", fake_build)
    monkeypatch.setattr(copilot_agent, "resolve_gemini_api_key", lambda *a: "test-key")
    copilot_out = CopilotOut(answer="ok", citations=[])
    fake_copilot_agent = Mock(
        return_value=SimpleNamespace(
            structured_output=copilot_out.model_dump(), stop_reason="end_turn"
        )
    )
    monkeypatch.setattr(copilot_agent, "Agent", Mock(return_value=fake_copilot_agent))
    aws = SimpleNamespace(settings=settings, session=None, embedder=Mock())
    res = copilot_agent.ask_model(
        aws, "gemini-3.5-flash-lite", recipe, np.zeros((1, 512)), [], "{}", "{}", [], {}, False
    )
    assert res == copilot_out
    assert called[1] == ("gemini-3.5-flash-lite", 4096, 10)
