import json
from decimal import Decimal

import numpy as np
import pytest
import seed_demo
from app.aws_clients import key
from app.pipeline import rag_indexer

RID = "rec_abcdefghijklmnop"


def source(aws, status="FAILED", **fields):
    item = {
        **key(RID),
        "recipe_id": RID,
        "session_id": "private",
        "ttl": 12345,
        "status": status,
        "video_s3_key": f"raw/{RID}/video.mp4",
        "clip_start_seconds": [0, 12.25],
        **fields,
    }
    aws.s3.put_object(Bucket=aws.bucket, Key=item["video_s3_key"], Body=b"movie")
    aws.table.put_item(Item=json.loads(json.dumps(item), parse_float=Decimal))


def test_guided_demo_is_explicit_and_replacement_is_conditional(
    aws, recipe, manifest, monkeypatch
):
    source(aws)
    with pytest.raises(ValueError, match="READY"):
        seed_demo.publish(aws, RID, "Credit")

    def frames(aws, video, recipe, folder):
        for frame in manifest:
            frame.s3_key = f"frames/demo/{frame.frame_id}.jpg"
            (folder / f"{frame.frame_id}.jpg").write_bytes(b"proof")
        return 20, manifest

    monkeypatch.setattr(seed_demo, "guided_frames", frames)
    receipt = seed_demo.publish(aws, RID, "Credit", guided=recipe)
    item = aws.get_recipe("demo")
    assert item["guided_demo"] and item["demo_credit"] == "Credit"
    assert not {"session_id", "ttl", "embeddings_s3_key", "chunks_s3_key"}.intersection(
        item
    )
    assert item["clip_start_seconds"] == [0, Decimal("12.25")]
    assert item["video_s3_key"] == f"raw/{receipt['prefix']}/video.mp4"
    assert aws.get_recipe(RID)["status"] == "FAILED"
    for revision in (None, "stale"):
        with pytest.raises(ValueError, match="revision"):
            seed_demo.publish(aws, RID, "New", guided=recipe, replace_revision=revision)
    second = seed_demo.publish(
        aws, RID, "New", guided=recipe, replace_revision=receipt["revision"]
    )
    assert receipt["prefix"] != second["prefix"]
    assert aws.get_recipe("demo")["demo_credit"] == "New"


def test_generated_demo_copies_playback_frames_and_index(
    aws, recipe, manifest, monkeypatch
):
    monkeypatch.setattr(
        rag_indexer, "embed", lambda *args: np.ones(512, dtype=np.float32)
    )
    index = rag_indexer.write_index(aws, RID, [{"search_text": "carrots"}])
    for f in manifest:
        f.s3_key = f"frames/{RID}/{f.frame_id}.jpg"
        aws.s3.put_object(Bucket=aws.bucket, Key=f.s3_key, Body=b"frame")
    source(
        aws,
        "READY",
        duration_sec=20,
        structured_recipe=recipe.model_dump(),
        frame_manifest=[f.model_dump() for f in manifest],
        **index,
    )
    receipt = seed_demo.publish(aws, RID, "Credit")
    item = aws.get_recipe("demo")
    assert not item["guided_demo"] and RID not in str(item)
    assert item["status"] == "READY" and receipt["frames"] == 3
    assert rag_indexer.read_index(aws, item)[1] == [{"search_text": "carrots"}]
    for obj in [item["video_s3_key"], *(f["s3_key"] for f in item["frame_manifest"])]:
        assert receipt["prefix"] in obj
        assert aws.s3.head_object(Bucket=aws.bucket, Key=obj)["ContentLength"] == 5
