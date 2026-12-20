import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import numpy as np
import pytest
from app import providers
from app.config import Settings
from app.copilot import copilot_agent
from app.guardrails import PolicyBlock
from app.pipeline import orchestrator, rag_indexer
from app.pipeline.cue_sampler import Transcript, Word
from app.pipeline.transcript_ingredients import TranscriptIngredients
from app.schemas import CopilotOut, StructuredRecipe
from google.genai.models import AsyncModels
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

    monkeypatch.setattr(AsyncModels, "generate_content", AsyncMock(side_effect=fake_generate))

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

    monkeypatch.setattr(AsyncModels, "generate_content", AsyncMock(side_effect=blocked))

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

    monkeypatch.setattr(AsyncModels, "generate_content", AsyncMock(side_effect=bad_json))
    with pytest.raises(StructuredOutputException):
        asyncio.run(run())


def _response(text, finish="STOP"):
    return SimpleNamespace(text=text, candidates=[SimpleNamespace(finish_reason=finish)])


@pytest.mark.parametrize("failure", [None, "truncated", "malformed", "timeline", "transcript timeout"])
def test_gemini_synthesis_native_schema_and_retry(
    recipe, manifest, tmp_path, monkeypatch, failure, caplog
):
    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    aws = SimpleNamespace(settings=_gemini_settings(), session=None)
    for frame in manifest:
        (tmp_path / f"{frame.frame_id}.jpg").write_bytes(b"img")
    transcript = Transcript([Word("private speech", 1, 1.3)], [], ["hi-IN"])
    responses = [_response(recipe.model_dump_json())]
    if failure == "truncated":
        responses.insert(0, _response(recipe.model_dump_json(), "MAX_TOKENS"))
    elif failure == "malformed":
        responses.insert(0, _response("private model response"))
    elif failure == "timeline":
        bad = recipe.model_copy(deep=True)
        bad.steps[-1].end_sec = 600
        responses.insert(0, _response(bad.model_dump_json()))
    responses.insert(0, TimeoutError() if failure == "transcript timeout" else _response('{"ingredients":[]}'))
    generate = AsyncMock(side_effect=responses)
    monkeypatch.setattr(AsyncModels, "generate_content", generate)
    result = orchestrator.reviewed_recipe(aws, transcript, manifest, tmp_path, 513.36, None, [])
    assert result.dish_name == recipe.dish_name
    assert result.languages_detected == ["hi-IN"]
    assert generate.await_count == len(responses)
    first_request = generate.await_args_list[0].kwargs
    assert first_request["config"]["response_json_schema"] == TranscriptIngredients.model_json_schema()
    assert first_request["model"] == aws.settings.copilot_model_id
    assert all(
        "inline_data" not in part for part in first_request["contents"][0]["parts"]
    )
    for call in generate.await_args_list[1:]:
        request = call.kwargs
        config = request["config"]
        assert request["model"] == aws.settings.synthesis_model_id
        assert config["response_json_schema"] == StructuredRecipe.model_json_schema()
        assert config["response_mime_type"] == "application/json"
        assert config["max_output_tokens"] == 12000
        assert not config.get("tools")
        parts = request["contents"][0]["parts"]
        assert "513.36" in parts[0]["text"]
        assert "frame_id=f_1000" in parts[1]["text"]
        assert parts[2]["inline_data"]["mime_type"] == "image/jpeg"
        assert "private speech" in parts[-2]["text"]
        assert "f_15000=15.00s" in parts[-1]["text"]
    if failure and failure != "transcript timeout":
        assert "shorter complete recipe" in config["system_instruction"]
        assert "private" not in caplog.text


def test_transcript_pass_adds_unseen_ingredient_and_works_with_visual_recipe(
    recipe, manifest, tmp_path, monkeypatch
):
    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    aws = SimpleNamespace(settings=_gemini_settings(), session=None)
    for frame in manifest:
        (tmp_path / f"{frame.frame_id}.jpg").write_bytes(b"img")
    speech = "mix two teaspoons of black lime powder"
    transcript = Transcript([Word(w, 4 + i / 4, 4.2 + i / 4) for i, w in enumerate(speech.split())], [], ["en-IN"])
    claims = TranscriptIngredients(ingredients=[dict(
        name="Black lime powder", ingredient_phrase="black lime powder",
        quote=speech, quote_start_sec=4, amount_phrase="two teaspoons", low=2, unit="tsp",
    )])
    generate = AsyncMock(side_effect=[
        _response(claims.model_dump_json()),
        _response(recipe.model_dump_json()),
    ])
    monkeypatch.setattr(AsyncModels, "generate_content", generate)
    result = orchestrator.reviewed_recipe(aws, transcript, manifest, tmp_path, 20, None, [])
    item = next(row for row in result.ingredients if row.name == "Black lime powder")
    assert (item.quantity_source, item.display_amount, item.timestamp_sec) == ("spoken", "2 tsp", 4)
    assert item.original_phrase == speech
    assert result.steps[0].primary_frame_id == recipe.steps[0].primary_frame_id


@pytest.mark.parametrize(
    "bad", ["wrong words", "wrong time", "wrong amount", "wrong ingredient", "cut", "timer"]
)
def test_transcript_quantity_rejects_bad_citations(bad):
    from app.pipeline.transcript_ingredients import ground_claims

    speech = "mix two teaspoons of black lime powder"
    claim = dict(
        name="Black lime powder", ingredient_phrase="black lime powder",
        quote=speech, quote_start_sec=4, amount_phrase="two teaspoons", low=2, unit="tsp",
    )
    cuts = []
    if bad == "wrong words":
        claim["quote"] += " and then add salt"
    elif bad == "wrong time":
        claim["quote_start_sec"] = 12
    elif bad == "wrong amount":
        claim["low"] = 5
    elif bad == "wrong ingredient":
        speech = "mix two teaspoons of salt with black lime powder"
        claim.update(quote=speech)
    elif bad == "cut":
        cuts = [0, 5]
    else:
        speech = "mix black lime powder for two minutes"
        claim.update(quote=speech, amount_phrase="two", unit="piece")
    words = [Word(w, 4 + i / 4, 4.2 + i / 4) for i, w in enumerate(speech.split())]
    result = ground_claims(
        TranscriptIngredients(ingredients=[claim]), Transcript(words, [], []), 20, cuts
    )
    assert not any(row.quantity for row in result.values())


def test_new_quantity_phrasing_requires_an_independent_spoken_match(recipe):
    from app.pipeline.transcript_ingredients import ground_claims, merge_transcript_ingredients

    quote = "use a scant teaspoon of ghee"
    words = [Word(w, 4 + i / 4, 4.2 + i / 4) for i, w in enumerate(quote.split())]
    result = ground_claims(TranscriptIngredients(ingredients=[dict(
        name="Ghee", ingredient_phrase="ghee", quote=quote, quote_start_sec=4,
        amount_phrase="a scant teaspoon", low=1, unit="tsp",
    )]), Transcript(words, [], []), 20, [])
    assert result["ghee"].quantity.low == 1
    assert not result["ghee"].parsed
    row = recipe.ingredients[0]
    row.estimated_quantity, row.unit = 1, "tsp"
    assert not merge_transcript_ingredients(recipe, result, [], [])
    row.original_phrase = quote
    row.is_vague_estimate = False
    assert merge_transcript_ingredients(recipe, result, [], []) == {"ghee"}
    assert row.quantity_source == "spoken" and row.confidence == "medium"


def test_conflicting_transcript_amounts_stay_unconfirmed(recipe, manifest):
    from app.evidence import assess
    from app.pipeline.transcript_ingredients import ground_claims, merge_transcript_ingredients

    claims, words = [], []
    for timestamp, count in ((1, 2), (11, 3)):
        quote = f"use {count} tbsp ghee"
        claims.append(dict(
            name="Ghee", ingredient_phrase="ghee", quote=quote, quote_start_sec=timestamp,
            amount_phrase=f"{count} tbsp", low=count, unit="tbsp",
        ))
        words.extend(Word(w, timestamp + i / 4, timestamp + i / 4 + 0.1)
                     for i, w in enumerate(quote.split()))
    transcript = Transcript(words, [], [])
    grounded = ground_claims(TranscriptIngredients(ingredients=claims), transcript, 20, [])
    assert grounded["ghee"].conflicting
    reviewed = merge_transcript_ingredients(recipe, grounded, manifest, [])
    assert assess(recipe, transcript, manifest, [], transcript_checked=frozenset(reviewed)) > 0
    assert recipe.ingredients[0].display_amount == "Confirm amount"


@pytest.mark.parametrize("blocked", [True, False])
def test_gemini_synthesis_stops_on_block_or_second_failure(monkeypatch, tmp_path, blocked):
    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    aws = SimpleNamespace(settings=_gemini_settings(), session=None)
    response = _response("bad")
    if blocked:
        response.prompt_feedback = SimpleNamespace(block_reason="SAFETY")
    generate = AsyncMock(return_value=response)
    monkeypatch.setattr(AsyncModels, "generate_content", generate)
    with pytest.raises(PolicyBlock if blocked else StructuredOutputException):
        orchestrator.reviewed_recipe(aws, Transcript([], [], []), [], tmp_path, 20, None, [])
    assert generate.await_count == (1 if blocked else 2)


def test_copilot_selects_gemini_model(recipe, monkeypatch):
    settings = _gemini_settings()
    called = []

    def fake_build(*args, **kwargs):
        called.append((args[1], kwargs["max_tokens"], kwargs["read_timeout"]))
        return Mock()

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
    assert called[0] == ("gemini-3.5-flash-lite", 4096, 10)
