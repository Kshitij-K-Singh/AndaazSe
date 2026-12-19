"""AWS operations shared by the ingestion client and event worker."""

import json
import secrets
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from functools import cached_property

import boto3
from boto3.dynamodb.conditions import Attr
from botocore.config import Config
from botocore.exceptions import ClientError

from .config import Settings
from .pipeline.media import MAX_CLIPS

MAX_BYTES = 104857600
FORMATS = {"video/mp4": "mp4", "video/webm": "webm"}
NEXT_STAGE = {
    "UPLOADING": "TRANSCRIBING",
    "QUEUED": "JOINING",
    "JOINING": "TRANSCRIBING",
    "TRANSCRIBING": "EXTRACTING_FRAMES",
    "EXTRACTING_FRAMES": "SYNTHESIZING",
    "SYNTHESIZING": "INDEXING",
    "INDEXING": "READY",
}
BEDROCK_CONFIG = Config(retries={"mode": "standard", "total_max_attempts": 3}, read_timeout=180)


def key(rid):
    return {"PK": f"RECIPE#{rid}", "SK": "META"}


def iso(now):
    return now.isoformat().replace("+00:00", "Z")


class AwsClients:
    def __init__(self, settings: Settings):
        self.settings = settings
        self.session = boto3.Session(region_name=settings.region)
        self.table = self.session.resource("dynamodb").Table(settings.table)
        # The global S3 hostname can redirect preflight requests on new buckets.
        self.s3 = self.session.client(
            "s3", config=Config(signature_version="s3v4", s3={"addressing_style": "virtual"})
        )
        self.bucket = settings.bucket

    @cached_property
    def transcribe(self):
        return self.session.client("transcribe")

    @cached_property
    def bedrock(self):
        return self.session.client("bedrock-runtime", config=BEDROCK_CONFIG)

    @cached_property
    def gemini(self):
        from .providers import build_gemini_client, resolve_gemini_api_key

        return build_gemini_client(resolve_gemini_api_key(self.settings, self.session))

    @cached_property
    def embedder(self):
        return self.gemini if self.settings.llm_provider == "gemini" else self.bedrock

    def create_upload(
        self, session_id: str, content_type: str, size: int, dish_hint=None, *, audio_review=False
    ):
        file = {"content_type": content_type, "file_size_bytes": size}
        result = self.create_batch_upload(session_id, [file], dish_hint, audio_review=audio_review)
        return {"recipe_id": result["recipe_id"], **result["uploads"][0]}

    def create_batch_upload(
        self, session_id: str, clips: list[dict], dish_hint=None, *, audio_review=False
    ):
        if not 1 <= len(clips) <= MAX_CLIPS:
            raise ValueError(f"Choose 1 to {MAX_CLIPS} videos for one recipe.")
        rid = "rec_" + secrets.token_urlsafe(12)
        sources = []
        total = 0
        for i, clip in enumerate(clips):
            content_type = clip.get("content_type")
            size = clip.get("file_size_bytes")
            if content_type not in FORMATS or type(size) is not int or size < 1:
                raise ValueError("Choose non-empty MP4 or WebM files.")
            total += size
            if total > MAX_BYTES:
                raise ValueError("The videos must total 100 MB or less.")
            stem = f"clips/{i:02}" if len(clips) > 1 else "video"
            sources.append(
                {
                    "s3_key": f"raw/{rid}/{stem}.{FORMATS[content_type]}",
                    "content_type": content_type,
                    "file_size_bytes": size,
                }
            )
        batch = len(sources) > 1
        video = f"raw/{rid}/video.mp4" if batch else sources[0]["s3_key"]
        now = datetime.now(UTC)
        self.table.put_item(
            Item={
                **key(rid),
                "recipe_id": rid,
                "session_id": session_id,
                "video_s3_key": video,
                **({"source_clips": sources} if batch else {}),
                "dish_hint": dish_hint,
                "audio_review": audio_review,
                "status": "UPLOADING",
                "attempt": 0,
                "status_detail": "Waiting for upload",
                "created_at": iso(now),
                "stage_started_at": iso(now),
                "ttl_epoch": int((now + timedelta(days=30)).timestamp()),
            },
            ConditionExpression=Attr("PK").not_exists(),
        )
        uploads = []
        try:
            for source in sources:
                content_type = source["content_type"]
                # A form can never spend another clip's share of the aggregate budget.
                limit = source["file_size_bytes"] if batch else MAX_BYTES
                post = self.s3.generate_presigned_post(
                    Bucket=self.bucket,
                    Key=source["s3_key"],
                    Fields={"Content-Type": content_type},
                    Conditions=[["content-length-range", 1, limit], {"Content-Type": content_type}],
                    ExpiresIn=900,
                )
                uploads.append({"video_s3_key": source["s3_key"], "upload": post})
        except Exception:
            self.fail(rid, 0, "UPLOADING", "Could not prepare the upload. Please retry.")
            raise
        return {"recipe_id": rid, "uploads": uploads}

    def signed_get(self, object_key):
        return self.s3.generate_presigned_url(
            "get_object", Params={"Bucket": self.bucket, "Key": object_key}, ExpiresIn=3600
        )

    def get_recipe(self, rid):
        return self.table.get_item(Key=key(rid), ConsistentRead=True).get("Item")

    def transition(self, rid, attempt, previous, status, detail, *, session_id=None, **data):
        """Return the updated item, or None if a stale/duplicate invocation lost the race."""
        queue_batch = previous == "UPLOADING" and status == "QUEUED"
        if not queue_batch and (
            previous not in NEXT_STAGE or status not in (NEXT_STAGE[previous], "FAILED")
        ):
            raise ValueError("Invalid recipe transition")
        if rid == self.settings.demo_recipe_id:
            return None
        condition = Attr("status").eq(previous) & Attr("attempt").eq(attempt)
        if session_id is not None:
            condition &= Attr("session_id").eq(session_id)
        if previous == "UPLOADING" and status != "FAILED":
            data["attempt"] = attempt + 1
        now = datetime.now(UTC)
        data.update(status=status, status_detail=detail, stage_started_at=iso(now))
        # DynamoDB accepts Decimal, including in nested recipe and manifest objects.
        data = json.loads(json.dumps(data, allow_nan=False), parse_float=Decimal)
        names = {f"#f{i}": field for i, field in enumerate(data)}
        values = {f":field{i}": value for i, value in enumerate(data.values())}
        updates = ", ".join(f"#f{i} = :field{i}" for i in range(len(data)))
        try:
            old = self.table.update_item(
                Key=key(rid),
                ConditionExpression=condition,
                UpdateExpression="SET " + updates,
                ExpressionAttributeNames=names,
                ExpressionAttributeValues=values,
                ReturnValues="ALL_OLD",
            )["Attributes"]
        except self.table.meta.client.exceptions.ConditionalCheckFailedException:
            return None

        # Use the persisted start time, including time spent outside Lambda in Transcribe.
        elapsed = now - datetime.fromisoformat(old["stage_started_at"])
        print(
            json.dumps(
                {
                    "recipe_id": rid,
                    "attempt": int(data.get("attempt", attempt)),
                    "stage": previous,
                    "duration_ms": max(0, int(elapsed.total_seconds() * 1000)),
                    "status": status,
                }
            )
        )
        return old | data

    def fail(self, rid, attempt, stage, reason):
        return self.transition(
            rid, attempt, stage, "FAILED", reason[:300], error_message=reason[:300]
        )

    @cached_property
    def lambda_client(self):
        return self.session.client("lambda")

    def _queue_batch(self, rid, session_id):
        if not self.settings.worker_name:
            raise RuntimeError("WORKER_FUNCTION_NAME is required for multiple clips")
        item = self.transition(
            rid,
            0,
            "UPLOADING",
            "QUEUED",
            "Waiting to join clips",
            session_id=session_id,
            transcript_s3_key=f"transcripts/{rid}.json",
        )
        if not item:
            return None
        attempt = int(item["attempt"])
        reason = "One or more clips did not upload correctly. Please retry."
        try:
            for clip in item["source_clips"]:
                head = self.s3.head_object(Bucket=self.bucket, Key=clip["s3_key"])
                if (
                    head["ContentLength"] != clip["file_size_bytes"]
                    or head["ContentType"] != clip["content_type"]
                ):
                    raise ValueError(reason)
            reason = "Could not start joining clips. Please retry."
            payload = {"action": "join_clips", "recipe_id": rid, "attempt": attempt}
            self.lambda_client.invoke(
                FunctionName=self.settings.worker_name,
                InvocationType="Event",
                Payload=json.dumps(payload).encode(),
            )
        except Exception:
            self.fail(rid, attempt, "QUEUED", reason)
            raise ValueError(reason) from None
        return {"recipe_id": rid, "status": "QUEUED"}

    def start_processing(self, rid, session_id):
        row = self.get_recipe(rid)
        if not row or row.get("session_id") != session_id:
            return None
        if row.get("source_clips"):
            return self._queue_batch(rid, session_id)

        item = self.transition(
            rid,
            0,
            "UPLOADING",
            "TRANSCRIBING",
            "Transcribing audio",
            session_id=session_id,
            transcript_s3_key=f"transcripts/{rid}.json",
        )
        if not item:
            return None
        attempt = int(item["attempt"])
        video = item["video_s3_key"]
        ext = video.rsplit(".", 1)[1]
        reason = "Could not verify the upload. Upload an MP4 or WebM up to 100 MB."
        try:
            head = self.s3.head_object(Bucket=self.bucket, Key=video)
            if (
                not 1 <= head["ContentLength"] <= MAX_BYTES
                or FORMATS.get(head["ContentType"]) != ext
            ):
                raise ValueError(reason)
            reason = "Couldn't understand the audio"
            self.start_transcription(item)
        except (ClientError, ValueError):
            self.fail(rid, attempt, "TRANSCRIBING", reason)
            raise ValueError(reason) from None
        except Exception:
            self.fail(rid, attempt, "TRANSCRIBING", reason)
            raise
        return {"recipe_id": rid, "status": "TRANSCRIBING"}

    def start_transcription(self, item):
        rid = item["recipe_id"]
        attempt = int(item["attempt"])
        video = item["video_s3_key"]
        ext = video.rsplit(".", 1)[1]
        self.transcribe.start_transcription_job(
            TranscriptionJobName=f"andaaz-{rid}-{attempt}",
            Media={"MediaFileUri": f"s3://{self.bucket}/{video}"},
            MediaFormat=ext,
            OutputBucketName=self.bucket,
            OutputKey=item["transcript_s3_key"],
            IdentifyMultipleLanguages=True,
            LanguageOptions=["hi-IN", "en-IN"],
        )
