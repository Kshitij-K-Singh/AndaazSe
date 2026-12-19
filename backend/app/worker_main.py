"""Lambda entry point for clip assembly and terminal Transcribe events."""

import re
from functools import cache

from botocore.exceptions import BotoCoreError, ClientError

from .aws_clients import AwsClients
from .config import Settings
from .pipeline.orchestrator import prepare_batch, process


@cache
def clients():
    return AwsClients(Settings.from_env())


def handler(event, context):
    if event.get("action") == "join_clips":
        rid = event.get("recipe_id", "")
        attempt = event.get("attempt")
        if re.fullmatch(r"rec_[A-Za-z0-9_-]{16}", rid) and type(attempt) is int and attempt > 0:
            prepare_batch(clients(), rid, attempt)
        return
    if (
        event.get("source") != "aws.transcribe"
        or event.get("detail-type") != "Transcribe Job State Change"
    ):
        return
    detail = event["detail"]
    name = detail.get("TranscriptionJobName", "")
    match = re.fullmatch(r"andaaz-(rec_[A-Za-z0-9_-]{16})-([1-9][0-9]*)", name)
    if not match:
        return
    rid, number = match.groups()
    attempt = int(number)
    status = detail.get("TranscriptionJobStatus")
    if status == "COMPLETED":
        process(clients(), rid, attempt)
    elif status == "FAILED":
        aws = clients()
        reason = detail.get("FailureReason")
        if not reason:
            try:
                job = aws.transcribe.get_transcription_job(TranscriptionJobName=name)
                reason = job["TranscriptionJob"].get("FailureReason")
            except (ClientError, BotoCoreError):
                pass
        aws.fail(rid, attempt, "TRANSCRIBING", reason or "Couldn't understand the audio")
