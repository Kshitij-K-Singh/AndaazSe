"""Publish a versioned copy of one reviewed recipe, outside the upload lifecycle."""

import argparse
import json
import re
import secrets
import tempfile
from datetime import UTC, datetime
from decimal import Decimal
from pathlib import Path

from boto3.dynamodb.conditions import Attr

from app.aws_clients import AwsClients, iso, key
from app.config import Settings
from app.guardrails import unsafe
from app.pipeline.cue_sampler import PlannedFrame, extract_frames
from app.pipeline.media import probe
from app.pipeline.rag_indexer import read_index
from app.schemas import FrameManifestEntry, StructuredRecipe
from app.validation import validate_recipe


def guided_frames(aws, source, recipe, folder):
    path = folder / "video.mp4"
    aws.s3.download_file(aws.bucket, source, str(path))
    duration, codec = probe(path)
    if codec != "h264":
        raise ValueError("The guided demo needs H.264 playback.")
    references = [
        *recipe.ingredients,
        *recipe.vague_cue_resolutions,
        *(s.sensory_checkpoint for s in recipe.steps if s.sensory_checkpoint),
    ]
    frames = [
        PlannedFrame(t, None)
        for t in sorted({x.timestamp_sec for x in references if x.frame_id})
    ]
    if not frames or len(frames) > 20 or frames[-1].timestamp_sec >= duration:
        raise ValueError("Provide 1–20 distinct proof frames within the clip.")
    return duration, extract_frames(path, folder, "demo", frames)


def publish(
    aws: AwsClients,
    rid: str,
    credit: str,
    *,
    guided: StructuredRecipe | None = None,
    replace_revision=None,
):
    if not re.fullmatch(r"rec_[a-zA-Z0-9_-]{16}", rid) or not credit.strip():
        raise ValueError("Provide an upload ID and a public credit.")
    demo = aws.settings.demo_recipe_id
    if demo != "demo":
        raise ValueError(
            "This publisher requires the demo prefix excluded from S3 expiry."
        )
    previous = aws.get_recipe(demo)
    if previous is not None and (
        not replace_revision or previous["stage_started_at"] != replace_revision
    ):
        raise ValueError(
            "A demo already exists. Verify its revision before replacing it."
        )
    if not previous and replace_revision:
        raise ValueError("No such demo revision.")
    item = aws.get_recipe(rid)
    if not item or item["status"] not in (
        ("READY", "FAILED") if guided else ("READY",)
    ):
        raise ValueError(
            "Choose a READY recipe or explicitly provide a reviewed guided draft."
        )
    source = item.get("video_playback_key") or item["video_s3_key"]
    if not re.fullmatch(rf"raw/{rid}/(?:video|playback)\.(?:mp4|webm)", source):
        raise ValueError("Unexpected playback key")
    version = secrets.token_hex(10)
    revision = iso(datetime.now(UTC))
    prefix = f"demo/{version}"
    destination = f"raw/{prefix}/video{Path(source).suffix}"

    def copy(src, dest):
        aws.s3.copy_object(
            Bucket=aws.bucket, Key=dest, CopySource={"Bucket": aws.bucket, "Key": src}
        )

    # Allowlist public fields. Never clone owner IDs, presigned forms or expiry.
    row = {
        **key(demo),
        "recipe_id": demo,
        "created_at": revision,
        "stage_started_at": revision,
        "status": "READY",
        "status_detail": "Guided demo" if guided else "Demo ready",
        "guided_demo": bool(guided),
        "demo_credit": credit.strip(),
        "video_s3_key": destination,
        "clip_start_seconds": [float(t) for t in item.get("clip_start_seconds", [])],
    }
    with tempfile.TemporaryDirectory() as temp:
        folder = Path(temp)
        if guided:
            recipe = guided
            duration, manifest = guided_frames(aws, source, recipe, folder)
        else:
            recipe = StructuredRecipe.model_validate(item["structured_recipe"])
            duration = float(item["duration_sec"])
            manifest = [
                FrameManifestEntry.model_validate(f) for f in item["frame_manifest"]
            ]
            for field, filename in [
                ("embeddings_s3_key", "embeddings.npy"),
                ("chunks_s3_key", "chunks.json"),
            ]:
                if item[field] != f"indexes/{rid}/{filename}":
                    raise ValueError("Unexpected index key")
                row[field] = f"indexes/{prefix}/{filename}"
            read_index(aws, item)
        validated = validate_recipe(
            recipe, manifest, duration, recipe.languages_detected
        )
        if validated != recipe or unsafe(validated.model_dump_json()):
            raise ValueError(
                "Review the recipe and frame references before publication."
            )
        for frame in manifest:
            if (
                not re.fullmatch(r"f_\d+", frame.frame_id)
                or frame.s3_key
                != f"frames/{demo if guided else rid}/{frame.frame_id}.jpg"
            ):
                raise ValueError("Unexpected frame key")
        copy(source, destination)
        for frame in manifest:
            target = f"frames/{prefix}/{frame.frame_id}.jpg"
            if guided:
                aws.s3.put_object(
                    Bucket=aws.bucket,
                    Key=target,
                    ContentType="image/jpeg",
                    Body=(folder / f"{frame.frame_id}.jpg").read_bytes(),
                )
            else:
                copy(frame.s3_key, target)
            frame.s3_key = target
        if not guided:
            for field in ("embeddings_s3_key", "chunks_s3_key"):
                copy(item[field], row[field])
            read_index(aws, row)
        row.update(
            duration_sec=duration,
            frame_manifest=[f.model_dump() for f in manifest],
            structured_recipe=validated.model_dump(),
        )
    # Publish last so a failed copy never points clients at an incomplete demo.
    condition = (
        Attr("stage_started_at").eq(replace_revision)
        if previous
        else Attr("PK").not_exists()
    )
    aws.table.put_item(
        Item=json.loads(json.dumps(row, allow_nan=False), parse_float=Decimal),
        ConditionExpression=condition,
    )
    return {
        "revision": revision,
        "prefix": prefix,
        "frames": len(manifest),
        "duration": duration,
        "guided": bool(guided),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("recipe_id")
    parser.add_argument("--credit", required=True)
    parser.add_argument(
        "--guided",
        type=Path,
        help="Explicitly use a reviewed recipe JSON instead of model output.",
    )
    parser.add_argument(
        "--replace-revision",
        help="Current demo stage_started_at for conditional replacement.",
    )
    args = parser.parse_args()
    draft = (
        StructuredRecipe.model_validate_json(args.guided.read_text())
        if args.guided
        else None
    )
    print(
        json.dumps(
            publish(
                AwsClients(Settings.from_env()),
                args.recipe_id,
                args.credit,
                guided=draft,
                replace_revision=args.replace_revision,
            )
        )
    )
