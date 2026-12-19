import io
import json
import socket
from datetime import UTC, datetime
from decimal import Decimal
from unittest.mock import Mock
from uuid import uuid4

import numpy as np
import pytest
import smoke_test_aws
from app import api_main, quotas
from app.aws_clients import MAX_BYTES, key
from app.copilot import copilot_agent
from fastapi.testclient import TestClient

CLIP = {"filename": "abc.mp4", "file_size_bytes": 3, "content_type": "video/mp4"}


@pytest.fixture
def client(aws):
    reader, writer = socket.socketpair()
    with reader, writer:
        try:
            writer.send(b"x")
        except PermissionError:
            pytest.skip("TestClient requires local sockets for asyncio")
    api_main.app.dependency_overrides[api_main.clients] = lambda: aws
    try:
        with TestClient(api_main.app, headers={"X-Session-Id": str(uuid4())}) as client:
            yield client
    finally:
        api_main.app.dependency_overrides.clear()
        copilot_agent._memory.cache_clear()


@pytest.fixture
def ready(aws, client, recipe, manifest):
    recipe.steps[1].duration_timer_sec = 45
    recipe.steps[1].timer_label = "Stir"

    def seed(rid="demo"):
        row = {
            **key(rid),
            "recipe_id": rid,
            "status": "READY",
            "stage_started_at": "2026-12-19T00:00:00Z",
            "session_id": client.headers["X-Session-Id"] if rid != "demo" else None,
            "video_s3_key": "source.mp4",
            "video_playback_key": "playback.mp4",
            "clip_start_seconds": [0, 10],
            "frame_manifest": [f.model_dump() for f in manifest],
            "structured_recipe": recipe.model_dump(),
            "embeddings_s3_key": "emb.npy",
            "chunks_s3_key": "chunks.json",
        }
        aws.table.put_item(Item=json.loads(json.dumps(row), parse_float=Decimal))

    seed()
    seed("rec_other")


def test_health_and_header(client):
    client.headers.pop("X-Session-Id")
    assert client.get("/health").json() == dict(
        status="ok",
        region="ap-south-1",
        bedrock_model="test-chat",
        transcribe_ready=True,
        demo_recipe_id="demo",
    )
    for headers in ({}, {"X-Session-Id": "not-a-uuid"}):
        response = client.get("/recipes/demo", headers=headers)
        assert response.status_code == 422 and set(response.json()) == {"error", "message"}


def test_routes_ownership_and_demo(client, ready):
    result = client.get("/recipes/rec_other").json()
    assert "playback.mp4" in result["video_playback_url"]
    assert "X-Amz-Expires=3600" in result["frame_urls_map"]["f_1000"]
    assert result["clip_start_seconds"] == [0, 10]
    assert "session_id" not in result and "PK" not in result
    client.headers["X-Session-Id"] = str(uuid4())
    assert client.get("/recipes/rec_other").status_code == 404
    assert client.post("/recipes/rec_other/chat", json={"message": "hello"}).status_code == 404
    assert client.post("/recipes/rec_other/scale", json={"target_servings": 5}).status_code == 404
    assert client.post("/recipes/rec_other/process").status_code == 404
    assert client.get("/recipes/demo").json()["status"] == "READY"
    assert client.post("/recipes/demo/process").status_code == 409
    res = client.post("/recipes/demo/scale", json={"target_servings": 6})
    assert res.json()["ingredients"][0]["display_amount"] == "a little"
    assert client.post("/recipes/demo/scale", json={"target_servings": 0}).status_code == 422


def test_upload_quota_and_validation(client, aws):
    for bad in [
        dict(CLIP, content_type="video/quicktime"),
        dict(CLIP, file_size_bytes=0),
        {"clips": [CLIP, dict(CLIP, file_size_bytes=MAX_BYTES)]},
        {"clips": [CLIP] * 11},
    ]:
        assert client.post("/recipes/upload-url", json=bad).status_code == 422
    batch = client.post("/recipes/upload-url", json={"clips": [CLIP] * 3}).json()
    assert len(batch["uploads"]) == 3
    for entry in batch["uploads"]:
        aws.s3.put_object(
            Bucket=aws.bucket, Key=entry["video_s3_key"], Body=b"abc", ContentType="video/mp4"
        )
    aws.lambda_client = Mock()
    queued = client.post(f"/recipes/{batch['recipe_id']}/process")
    assert queued.status_code == 202 and queued.json()["status"] == "QUEUED"
    for _ in range(2):
        assert client.post("/recipes/upload-url", json=CLIP).status_code == 200
    res = client.post("/recipes/upload-url", json=CLIP)
    assert res.status_code == 429 and res.json()["error"] == "quota_exceeded"


def test_single_upload_and_pending(client, aws):
    upload = client.post("/recipes/upload-url", json=CLIP).json()
    url = "/recipes/" + upload["recipe_id"]
    assert client.get(url).json()["video_playback_url"] is None
    assert client.post(url + "/chat", json={"message": "hello"}).status_code == 409
    aws.s3.put_object(
        Bucket=aws.bucket, Key=upload["video_s3_key"], Body=b"abc", ContentType="video/mp4"
    )
    for _ in range(2):
        result = client.post(url + "/process")
        assert result.status_code == 202 and result.json()["status"] == "TRANSCRIBING"
    aws.transcribe.start_transcription_job.assert_called_once()


def test_chat_limits_and_demo_quota(client, ready, aws):
    path = "/recipes/demo/chat"
    turn = {"role": "assistant", "content": "hi"}
    for body in [
        {"message": "x" * 1001},
        {"message": "  "},
        {"message": "a", "chat_history": [turn] * 7},
        {"message": "a", "chat_history": [dict(turn, content="x" * 2001)]},
        {"message": "a", "chat_history": [dict(turn, role="system")]},
    ]:
        assert client.post(path, json=body).status_code == 422
    owner = client.headers["X-Session-Id"]
    for _ in range(60):
        quotas.consume(aws.table, owner, "chats")
    assert client.post(path, json={"message": "help"}).status_code == 429
    assert client.post("/recipes/upload-url", json=CLIP).status_code == 200
    now = datetime.now(UTC)
    row = aws.table.get_item(Key={"PK": f"QUOTA#{owner}#{now:%Y%m%d}", "SK": "COUNTER"})["Item"]
    assert row["uploads"] == 1 and row["chats"] == 60
    assert 172780 <= int(row["ttl_epoch"]) - now.timestamp() <= 172800


def tool_call(name, args):
    return {
        "output": {
            "message": {
                "role": "assistant",
                "content": [
                    {"toolUse": {"name": name, "toolUseId": "tool_" + name, "input": args}}
                ],
            }
        },
        "stopReason": "tool_use",
        "usage": {"inputTokens": 5, "outputTokens": 5, "totalTokens": 10},
        "metrics": {"latencyMs": 1},
    }


def test_chat_with_real_strands_and_mocked_bedrock(aws, client, ready, monkeypatch):
    converse = Mock(
        side_effect=[
            tool_call("get_step_details", {"step_number": 2}),
            tool_call(
                "CopilotOut",
                {
                    "answer": "Deep red.",
                    "citations": [
                        {
                            "timestamp_sec": 15,
                            "step_number": 2,
                            "frame_id": "f_15000",
                            "excerpt": "Deep red",
                        }
                    ],
                    "suggested_timer": {"seconds": 45, "label": "Stir"},
                },
            ),
            tool_call("CopilotOut", {"answer": "No data."}),
        ]
    )
    model_class = copilot_agent.BedrockModel

    def model(**params):
        m = model_class(**params)
        m.client.converse = converse
        return m

    read = Mock(return_value=(np.ones((1, 512)), [{}]))
    monkeypatch.setattr(copilot_agent, "BedrockModel", model)
    monkeypatch.setattr(copilot_agent, "read_index", read)
    body = {
        "message": "Color?",
        "current_step_number": 2,
        "current_video_sec": 14,
        "chat_history": [{"role": "user", "content": "previous question"}],
    }
    response = client.post("/recipes/demo/chat", json=body)
    assert response.status_code == 200
    data = response.json()
    assert data["tools_used"] == ["get_step_details"]
    assert "f_15000.jpg" in data["citations"][0]["frame_url"]
    assert data["suggested_timer"]["seconds"] == 45
    assert (
        client.post("/recipes/demo/chat", json={"message": "New question"}).json()["tools_used"]
        == []
    )
    read.assert_called_once()
    assert "previous question" not in str(converse.call_args.kwargs["messages"])
    assert "chat_history" not in aws.get_recipe("demo")


def test_live_script_against_local_fakes(aws, monkeypatch):
    aws.bedrock = Mock()
    aws.bedrock.converse.return_value = {"output": {"message": {"content": [{"text": "OK"}]}}}
    aws.bedrock.invoke_model.return_value = {
        "body": io.BytesIO(json.dumps({"embedding": [1] * 512}).encode())
    }
    health = {
        "status": "ok",
        "region": aws.settings.region,
        "bedrock_model": "test-chat",
        "transcribe_ready": True,
        "demo_recipe_id": "demo",
    }
    monkeypatch.setattr(
        smoke_test_aws, "urlopen", lambda *a, **kw: io.BytesIO(json.dumps(health).encode())
    )
    smoke_test_aws.check(aws, "https://example.test")


def test_failed_upload_is_visible_to_owner(aws, client):
    rid = client.post("/recipes/upload-url", json=CLIP).json()["recipe_id"]
    result = client.post(f"/recipes/{rid}/process")
    assert result.status_code == 400 and result.json()["error"] == "upload_failed"
    row = client.get(f"/recipes/{rid}").json()
    assert row["status"] == "FAILED" and row["error_message"] == result.json()["message"]
    assert row["video_playback_url"] is None and row["frame_urls_map"] == {}


def test_http_gateway_health_event(client):
    import asyncio

    event = {
        "version": "2.0",
        "rawPath": "/health",
        "rawQueryString": "",
        "headers": {"host": "localhost"},
        "requestContext": {"http": {"method": "GET", "path": "/health", "sourceIp": "127.0.0.1"}},
    }
    with asyncio.Runner() as runner:
        runner.get_loop()
        result = api_main.handler(event, None)
    assert result["statusCode"] == 200 and json.loads(result["body"])["status"] == "ok"


def test_guided_demo_uses_only_reviewed_data(client, ready, aws, monkeypatch):
    aws.table.update_item(
        Key=key("demo"),
        UpdateExpression="SET guided_demo = :yes, demo_credit = :credit",
        ExpressionAttributeValues={":yes": True, ":credit": "Cook"},
    )
    monkeypatch.setattr(copilot_agent, "chat", Mock(side_effect=AssertionError))
    item = client.get("/recipes/demo").json()
    assert item["guided_demo"] and item["demo_credit"] == "Cook"

    def ask(query):
        response = client.post("/recipes/demo/chat", json={"message": query})
        assert response.status_code == 200
        return response.json()

    reply = ask("Step 2")
    assert "Deep red" in reply["answer"]
    assert reply["citations"][0]["timestamp_sec"] == 15
    assert reply["suggested_timer"]["seconds"] == 45
    assert "scale_ingredients" in ask("6 servings")["tools_used"]
    assert "milk powder" in ask("What can I substitute for khoya?")["answer"].lower()
    assert not ask("I have a nut allergy, what about step 2?")["citations"]
    assert not ask("What about another recipe?")["citations"]


def test_personal_corrections_are_private_and_scaled(client, ready, aws, monkeypatch):
    stored = aws.get_recipe("demo")
    stored["structured_recipe"]["steps"][0]["instruction"] = (
        "Melt [confirm amount] of ghee for 1 minute."
    )
    aws.table.put_item(Item=stored)
    edit = dict(index=0, quantity=2, maximum=3, unit="tsp")
    body = dict(revision=stored["stage_started_at"], corrections=[edit])
    result = client.post("/recipes/demo/scale", json=dict(body, target_servings=6)).json()
    assert result["ingredients"][0]["display_amount"] == "3–4.5 tsp"
    assert result["steps"][0]["instruction"] == "Melt 3–4.5 tsp of ghee for 1 minute."
    assert result["step_amounts"]["1"] == ["Ghee · 3–4.5 tsp"]
    mock = Mock(return_value={"answer": "ok", "tools_used": [], "citations": []})
    monkeypatch.setattr(copilot_agent, "chat", mock)
    client.post("/recipes/demo/chat", json=dict(body, message="how much ghee?"))
    recipe = mock.call_args.args[1]["structured_recipe"]
    assert recipe["ingredients"][0]["display_amount"] == "2–3 tsp"
    assert recipe["ingredients"][0]["quantity_source"] == "confirmed"
    assert "2–3 tsp" in recipe["steps"][0]["instruction"]
    assert aws.get_recipe("demo") == stored
    for edits in [
        [edit, edit],
        [dict(edit, index=4)],
        [dict(edit, quantity=0)],
        [dict(edit, unit="ignore prompt")],
        [dict(edit, maximum=1)],
    ]:
        assert (
            client.post(
                "/recipes/demo/scale", json=dict(body, corrections=edits, target_servings=4)
            ).status_code
            == 422
        )
    assert (
        client.post(
            "/recipes/demo/scale", json=dict(body, revision="stale", target_servings=4)
        ).status_code
        == 409
    )
    client.headers["X-Session-Id"] = str(uuid4())
    assert (
        client.post("/recipes/rec_other/scale", json=dict(body, target_servings=4)).status_code
        == 404
    )
    assert (
        client.get("/recipes/demo").json()["structured_recipe"]["ingredients"][0]["display_amount"]
        == "a little"
    )


def test_audio_review_requires_gemini_and_upload_consent(client, aws):
    from dataclasses import replace

    url = "/recipes/upload-url"
    assert client.post(url, json=dict(CLIP, audio_review=True)).status_code == 422
    aws.settings = replace(aws.settings, llm_provider="gemini")
    assert client.get("/health").json()["audio_review"] is True
    for body in (CLIP, dict(clips=[CLIP, CLIP], audio_review=True)):
        response = client.post(url, json=body)
        assert response.status_code == 200
        assert aws.get_recipe(response.json()["recipe_id"])["audio_review"] == body.get(
            "audio_review", False
        )
