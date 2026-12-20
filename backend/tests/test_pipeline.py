import base64
import io
import json
import shutil
import socket
import subprocess
from datetime import datetime
from unittest.mock import Mock

import numpy as np
import pytest
from strands.types.exceptions import ModelThrottledException, StructuredOutputException

from app import worker_main
from app.aws_clients import MAX_BYTES
from app.pipeline import orchestrator, synthesis_agent
from app.pipeline.cue_sampler import Transcript, Word
from app.pipeline.rag_indexer import build_chunks, read_index, search
from app.schemas import FrameManifestEntry, StructuredRecipe


def event(rid, attempt=1, status="COMPLETED"):
    return {
        "source": "aws.transcribe",
        "detail-type": "Transcribe Job State Change",
        "detail": {
            "TranscriptionJobName": f"andaaz-{rid}-{attempt}",
            "TranscriptionJobStatus": status,
        },
    }


def upload(aws, data=b"video", ext="mp4"):
    result = aws.create_upload("owner", "video/" + ext, len(data))
    rid = result["recipe_id"]
    aws.s3.put_object(
        Bucket=aws.bucket, Key=result["video_s3_key"], Body=data, ContentType="video/" + ext
    )
    return rid


def test_policy_and_expiry(aws):
    result = aws.create_upload("owner", "video/webm", MAX_BYTES)
    form = result["upload"]["fields"]
    regional = f"https://{aws.bucket}.s3.{aws.settings.region}.amazonaws.com/"
    assert result["upload"]["url"] == regional
    assert aws.signed_get(result["video_s3_key"]).startswith(regional)
    policy = json.loads(base64.b64decode(form["policy"]))
    assert ["content-length-range", 1, MAX_BYTES] in policy["conditions"]
    assert {"Content-Type": "video/webm"} in policy["conditions"]
    assert form["key"] == result["video_s3_key"]
    item = aws.get_recipe(result["recipe_id"])
    created = datetime.fromisoformat(item["created_at"])
    assert item["ttl_epoch"] == int(created.timestamp()) + 30 * 86400
    assert 899 <= (datetime.fromisoformat(policy["expiration"]) - created).total_seconds() <= 901
    assert "X-Amz-Expires=3600" in aws.signed_get(form["key"])
    assert "upload" not in item


@pytest.mark.parametrize(
    "mime,size", [("video/quicktime", 20), ("video/mp4", MAX_BYTES + 1), ("video/webm", 0)]
)
def test_reject_invalid_upload(aws, mime, size):
    with pytest.raises(ValueError):
        aws.create_upload("owner", mime, size)


def test_missing_object_fails(aws):
    rid = aws.create_upload("owner", "video/mp4", 1)["recipe_id"]
    with pytest.raises(ValueError, match="upload"):
        aws.start_processing(rid, "owner")
    assert aws.get_recipe(rid)["status"] == "FAILED"
    aws.transcribe.start_transcription_job.assert_not_called()


def test_ownership_replay_and_transcription_failure(aws):
    rid = upload(aws)
    assert not aws.start_processing(rid, "wrong")
    assert aws.start_processing(rid, "owner")["status"] == "TRANSCRIBING"
    assert not aws.start_processing(rid, "owner")
    aws.transcribe.start_transcription_job.assert_called_once_with(
        TranscriptionJobName=f"andaaz-{rid}-1",
        MediaFormat="mp4",
        Media={"MediaFileUri": f"s3://{aws.bucket}/raw/{rid}/video.mp4"},
        OutputBucketName=aws.bucket,
        OutputKey=f"transcripts/{rid}.json",
        IdentifyMultipleLanguages=True,
        LanguageOptions=["hi-IN", "en-IN"],
    )
    worker_main.handler(event(rid, attempt=2), None)
    assert aws.get_recipe(rid)["status"] == "TRANSCRIBING"
    aws.transcribe.get_transcription_job.return_value = {
        "TranscriptionJob": {"FailureReason": "x" * 400}
    }
    worker_main.handler(event(rid, status="FAILED"), None)
    worker_main.handler(event(rid), None)
    row = aws.get_recipe(rid)
    assert row["attempt"] == 1 and row["status"] == "FAILED"
    assert len(row["error_message"]) == 300


def recipe():
    return StructuredRecipe(
        dish_name="Halwa",
        winter_context="Winter carrots",
        total_estimated_minutes=30,
        ingredients=[],
        languages_detected=["wrong"],
        vague_cue_resolutions=[
            dict(
                spoken_cue="थोड़ा",
                cue_type="quantity",
                resolved_meaning="A little",
                visual_observation="One spoon",
                confidence="medium",
                timestamp_sec=1.5,
                frame_id="f_1500",
            )
        ],
        steps=[
            dict(
                step_number=1,
                title="Roast",
                instruction="Roast the carrots",
                start_sec=0,
                end_sec=10,
                primary_frame_id="f_1500",
                sensory_checkpoint=dict(
                    checkpoint_name="Color",
                    visual_cue="Deep red",
                    heat_level="low",
                    timestamp_sec=1.5,
                    frame_id="f_1500",
                ),
            )
        ],
    )


def test_windows_overlap():
    transcript = Transcript([Word("roast", 16, 17), Word("carrots", 22, 23)], [], ["en-IN"])
    chunks = build_chunks(recipe(), transcript, 35)
    assert [c["raw_quote"] for c in chunks if c["type"] == "transcript_window"] == [
        "roast",
        "roast carrots",
    ]


@pytest.mark.parametrize("success", [True, False])
def test_json_retry_once(aws, monkeypatch, tmp_path, success):
    agent = Mock(
        side_effect=[
            StructuredOutputException("invalid"),
            recipe().model_dump_json() if success else "bad",
        ]
    )
    monkeypatch.setattr(synthesis_agent, "Agent", lambda **kwargs: agent)
    args = (aws.settings, Transcript([], [], []), [], tmp_path, 12, None)
    if success:
        assert synthesis_agent.synthesize(*args) == recipe()
    else:
        with pytest.raises(synthesis_agent.SynthesisError, match="llm_unavailable"):
            synthesis_agent.synthesize(*args)
    assert agent.call_count == 2
    assert agent.call_args_list[0].kwargs["structured_output_model"] is StructuredRecipe
    assert "strict JSON" in agent.call_args_list[1].args[0][-1]["text"]


@pytest.mark.parametrize(
    "failure,detail",
    [(StructuredOutputException, "complete recipe"), (ModelThrottledException, "busy")],
)
def test_exhausted_synthesis_shows_safe_message(aws, monkeypatch, caplog, failure, detail):
    rid = upload(aws)
    aws.start_processing(rid, "owner")
    result = (Transcript([], [], []), 513.36, [], None)
    monkeypatch.setattr(orchestrator, "extract", Mock(return_value=result))
    error = failure("private model response")
    monkeypatch.setattr(orchestrator, "reviewed_recipe", Mock(side_effect=error))
    worker_main.handler(event(rid), None)
    row = aws.get_recipe(rid)
    assert row["status"] == "FAILED"
    assert detail in row["error_message"] == row["status_detail"]
    assert failure.__name__ in caplog.text
    assert "private model response" not in caplog.text


@pytest.mark.parametrize("reason", ["Video too long", "Couldn't understand the audio"])
def test_invalid_clip_is_terminal(aws, monkeypatch, reason):
    rid = upload(aws)
    aws.start_processing(rid, "owner")
    monkeypatch.setattr(orchestrator, "extract", Mock(side_effect=orchestrator.InvalidClip(reason)))
    worker_main.handler(event(rid), None)
    assert aws.get_recipe(rid)["error_message"] == reason


def test_duration_limit(monkeypatch, tmp_path):
    metadata = {
        "format": {"duration": "900.01"},
        "streams": [{"codec_type": "video", "codec_name": "h264"}],
    }
    monkeypatch.setattr(subprocess, "check_output", lambda *a, **k: json.dumps(metadata))
    with pytest.raises(orchestrator.InvalidClip, match="Video too long"):
        orchestrator.probe(tmp_path / "clip")


def fake_embedding(**kwargs):
    data = json.loads(kwargs["body"])
    assert data["dimensions"] == 512 and data["normalize"] is True
    v = [0.0] * 512
    v[int("Deep red" in data["inputText"])] = 1.0
    return {"body": io.BytesIO(json.dumps({"embedding": v}).encode())}


@pytest.mark.skipif(
    not shutil.which("ffmpeg") or not shutil.which("ffprobe"), reason="requires ffmpeg"
)
@pytest.mark.parametrize("ext,codec", [("mp4", "libx264"), ("webm", "libvpx")])
def test_offline_pipeline(aws, tmp_path, monkeypatch, ext, codec):
    video = tmp_path / f"clip.{ext}"
    subprocess.run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-f",
            "lavfi",
            "-i",
            "testsrc2=s=160x90:r=12:d=12",
            "-c:v",
            codec,
            str(video),
        ],
        check=True,
    )
    rid = upload(aws, video.read_bytes(), ext)
    aws.start_processing(rid, "owner")
    transcript = {
        "results": {
            "items": [
                {
                    "type": "pronunciation",
                    "start_time": "1.0",
                    "end_time": "1.6",
                    "alternatives": [{"content": "थोड़ा"}],
                }
            ]
        }
    }
    aws.s3.put_object(
        Bucket=aws.bucket, Key=f"transcripts/{rid}.json", Body=json.dumps(transcript).encode()
    )
    aws.transcribe.get_transcription_job.return_value = {
        "TranscriptionJob": {"LanguageCodes": [{"LanguageCode": "hi-IN"}]}
    }
    aws.bedrock = Mock()
    aws.bedrock.invoke_model.side_effect = fake_embedding
    agent = Mock()
    agent.return_value.structured_output = recipe()
    monkeypatch.setattr(synthesis_agent, "Agent", lambda **kwargs: agent)
    worker_main.handler(event(rid), None)
    worker_main.handler(event(rid), None)
    agent.assert_called_once()
    blocks = agent.call_args.args[0]
    assert "f_1500" in blocks[1]["text"] and blocks[2]["image"]["source"]["bytes"].startswith(
        b"\xff\xd8"
    )
    row = aws.get_recipe(rid)
    assert row["status"] == "READY"
    assert row["structured_recipe"]["languages_detected"] == ["hi-IN"]
    assert row["frame_manifest"][0]["timestamp_sec"] == 1.5
    if ext == "webm":
        proxy = tmp_path / "playback.mp4"
        aws.s3.download_file(aws.bucket, row["video_playback_key"], str(proxy))
        assert orchestrator.probe(proxy)[1] == "h264"
    else:
        assert row["video_playback_key"] is None
    matrix, chunks = read_index(aws, row)
    assert matrix.shape == (4, 512)
    assert {c["type"] for c in chunks} == {
        "step",
        "sensory_checkpoint",
        "vague_cue",
        "transcript_window",
    }
    query = np.zeros(512, dtype=np.float32)
    query[1] = 1
    assert search(matrix, chunks, query, 1)[0]["type"] == "sensory_checkpoint"


def test_strands_request(aws, tmp_path, monkeypatch):
    # asyncio wakes its event loop through a local socket pair.
    reader, writer = socket.socketpair()
    with reader, writer:
        try:
            writer.send(b"x")
        except PermissionError:
            pytest.skip("Local sockets unavailable for asyncio")
    # Exercise Strands and its Bedrock adapter, stopping at the network boundary.
    model_class = synthesis_agent.BedrockModel
    converse = Mock(
        return_value={
            "output": {
                "message": {
                    "role": "assistant",
                    "content": [
                        {
                            "toolUse": {
                                "toolUseId": "abc",
                                "name": "StructuredRecipe",
                                "input": recipe().model_dump(),
                            }
                        }
                    ],
                }
            },
            "stopReason": "tool_use",
            "usage": {"inputTokens": 10, "outputTokens": 20, "totalTokens": 30},
            "metrics": {"latencyMs": 1},
        }
    )

    def offline_model(**params):
        model = model_class(**params)
        model.client.converse = converse
        return model

    monkeypatch.setattr(synthesis_agent, "BedrockModel", offline_model)

    (tmp_path / "f_1500.jpg").write_bytes(b"\xff\xd8")
    frames = [FrameManifestEntry(frame_id="f_1500", timestamp_sec=1.5, s3_key="test")]
    transcript = Transcript([Word("थोड़ा", 1, 1.6)], [], ["hi-IN"])
    assert (
        synthesis_agent.synthesize(aws.settings, transcript, frames, tmp_path, 12, None) == recipe()
    )
    converse.assert_called_once()
    request = converse.call_args.kwargs
    assert request["toolConfig"]["tools"][0]["toolSpec"]["name"] == "StructuredRecipe"
    blocks = request["messages"][0]["content"]
    assert "f_1500" in blocks[1]["text"] and blocks[2]["image"]["source"]["bytes"].startswith(
        b"\xff\xd8"
    )


def test_worker_records_unexpected_error_before_raising(aws, monkeypatch):
    rid = upload(aws)
    aws.start_processing(rid, "owner")
    monkeypatch.setattr(orchestrator, "extract", Mock(side_effect=RuntimeError("private text")))
    with pytest.raises(RuntimeError, match="Worker failed"):
        worker_main.handler(event(rid), None)
    row = aws.get_recipe(rid)
    assert row["status"] == "FAILED" and "private" not in row["error_message"]


def test_bad_model_output_cannot_be_saved(aws, monkeypatch):
    rid = upload(aws)
    aws.start_processing(rid, "owner")
    frames = [FrameManifestEntry(frame_id="f_1500", timestamp_sec=1.5, s3_key="test")]
    monkeypatch.setattr(
        orchestrator, "extract", Mock(return_value=(Transcript([], [], []), 12, frames, None))
    )
    draft = recipe()
    draft.steps[0].end_sec = 19
    monkeypatch.setattr(orchestrator, "synthesize", Mock(return_value=draft))
    with pytest.raises(RuntimeError, match="Worker failed"):
        worker_main.handler(event(rid), None)
    row = aws.get_recipe(rid)
    assert row["status"] == "FAILED" and "structured_recipe" not in row


def test_large_index_keeps_all_kinds_and_late_evidence():
    draft = recipe()
    draft.vague_cue_resolutions *= 70
    words = [Word("golden", t, t + 1) for t in range(1, 300, 10)]
    chunks = build_chunks(draft, Transcript(words, [], ["en-IN"]), 300)
    assert len(chunks) == len({c["chunk_id"] for c in chunks}) == 60
    assert len({c["type"] for c in chunks}) == 4
    assert max(c["start_sec"] for c in chunks) >= 280


def test_batch_limits_and_missing_clip(aws):
    clip = {"content_type": "video/mp4", "file_size_bytes": 1}
    for invalid in ([], [clip] * 11, [clip, dict(clip, file_size_bytes=MAX_BYTES)]):
        with pytest.raises(ValueError):
            aws.create_batch_upload("owner", invalid)
    result = aws.create_batch_upload("owner", [clip, clip])
    rid = result["recipe_id"]
    aws.lambda_client = Mock()
    with pytest.raises(ValueError, match="clips"):
        aws.start_processing(rid, "owner")
    assert aws.get_recipe(rid)["status"] == "FAILED"
    aws.lambda_client.invoke.assert_not_called()


def test_combined_duration_limit(monkeypatch, tmp_path):
    from app.pipeline import media

    monkeypatch.setattr(media, "inspect_clip", lambda p: (450.01, "h264", True))
    with pytest.raises(media.InvalidClip, match="15 minutes"):
        media.join_clips([tmp_path / "first", tmp_path / "second"], tmp_path / "out")


@pytest.mark.skipif(
    not shutil.which("ffmpeg") or not shutil.which("ffprobe"), reason="requires ffmpeg"
)
def test_batch_pipeline(aws, tmp_path, monkeypatch):
    first, second = tmp_path / "z.webm", tmp_path / "a.mp4"
    # Intentionally silent and portrait, followed by a landscape clip with sound.
    subprocess.run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-f",
            "lavfi",
            "-i",
            "color=red:s=90x160:d=3",
            "-c:v",
            "libvpx",
            str(first),
        ],
        check=True,
    )
    subprocess.run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-f",
            "lavfi",
            "-i",
            "color=blue:s=160x90:d=9",
            "-f",
            "lavfi",
            "-i",
            "sine=frequency=1000:duration=9",
            "-c:v",
            "libx264",
            "-c:a",
            "aac",
            str(second),
        ],
        check=True,
    )
    files = [first, second]
    clips = [
        {"content_type": "video/" + p.suffix[1:], "file_size_bytes": p.stat().st_size}
        for p in files
    ]
    result = aws.create_batch_upload("owner", clips)
    rid = result["recipe_id"]
    assert len(result["uploads"]) == 2
    for i in [1, 0]:
        entry = result["uploads"][i]
        policy = json.loads(base64.b64decode(entry["upload"]["fields"]["policy"]))
        assert ["content-length-range", 1, files[i].stat().st_size] in policy["conditions"]
        aws.s3.put_object(
            Bucket=aws.bucket,
            Key=entry["video_s3_key"],
            Body=files[i].read_bytes(),
            ContentType=clips[i]["content_type"],
        )
    aws.lambda_client = Mock()
    assert aws.start_processing(rid, "other") is None
    assert aws.start_processing(rid, "owner")["status"] == "QUEUED"
    assert aws.start_processing(rid, "owner") is None
    aws.lambda_client.invoke.assert_called_once()
    request = aws.lambda_client.invoke.call_args.kwargs
    assert request["InvocationType"] == "Event" and request["FunctionName"] == "test-worker"
    payload = json.loads(request["Payload"])
    worker_main.handler(payload, None)
    worker_main.handler(payload, None)
    aws.transcribe.start_transcription_job.assert_called_once()
    item = aws.get_recipe(rid)
    assert item["status"] == "TRANSCRIBING" and item["clip_start_seconds"] == [0, 3]
    assert (
        aws.transcribe.start_transcription_job.call_args.kwargs["Media"]["MediaFileUri"]
        == f"s3://{aws.bucket}/raw/{rid}/video.mp4"
    )
    merged = tmp_path / "joined.mp4"
    aws.s3.download_file(aws.bucket, item["video_s3_key"], str(merged))
    duration, codec = orchestrator.probe(merged)
    assert codec == "h264" and duration == pytest.approx(12, abs=0.05)
    audio = subprocess.check_output(
        [
            "ffmpeg",
            "-loglevel",
            "error",
            "-i",
            str(merged),
            "-vn",
            "-ac",
            "1",
            "-ar",
            "8000",
            "-f",
            "s16le",
            "-",
        ]
    )
    samples = np.frombuffer(audio, dtype="<i2")
    assert not samples[: 2 * 8000].any() and samples[4 * 8000 :].max() > 100
    for t, channel in [(1, 0), (5, 2)]:
        pixel = subprocess.check_output(
            [
                "ffmpeg",
                "-v",
                "error",
                "-ss",
                str(t),
                "-i",
                str(merged),
                "-vf",
                "crop=2:2",
                "-frames:v",
                "1",
                "-pix_fmt",
                "rgb24",
                "-f",
                "rawvideo",
                "-",
            ]
        )
        assert pixel[channel] > 200

    transcript = {
        "results": {
            "items": [
                {
                    "type": "pronunciation",
                    "language_code": "hi-IN",
                    "start_time": "4",
                    "end_time": "4.5",
                    "alternatives": [{"content": "थोड़ा"}],
                }
            ]
        }
    }
    aws.s3.put_object(
        Bucket=aws.bucket, Key=item["transcript_s3_key"], Body=json.dumps(transcript).encode()
    )
    aws.bedrock = Mock()
    aws.bedrock.invoke_model.side_effect = fake_embedding
    agent = Mock()
    agent.return_value.structured_output = recipe()
    monkeypatch.setattr(synthesis_agent, "Agent", lambda **kwargs: agent)
    worker_main.handler(event(rid), None)
    row = aws.get_recipe(rid)
    assert row["status"] == "READY" and row["attempt"] == 1
    assert json.loads(agent.call_args.args[0][0]["text"])["clip_starts_sec"] == [0, 3]
    assert any(f["timestamp_sec"] < 3 for f in row["frame_manifest"])
    assert any(f["timestamp_sec"] >= 3 for f in row["frame_manifest"])
