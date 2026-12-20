"""Run the pipeline after a successful Transcribe job."""

import json
import logging
import subprocess
import tempfile
from collections import Counter
from dataclasses import replace
from pathlib import Path

from strands.types.exceptions import (
    MaxTokensReachedException,
    ModelThrottledException,
    StructuredOutputException,
)

from ..aws_clients import AwsClients
from ..evidence import assess, name_key
from ..guardrails import SAFETY_NOTE, PolicyBlock, screen, unsafe
from ..model_errors import MODEL_ERRORS
from ..providers import resolve_gemini_api_key
from ..validation import validate_recipe
from .audio_review import review_audio
from .cue_sampler import detect_cues, extract_frames, parse_transcript, plan_frames
from .media import InvalidClip, join_clips, probe
from .rag_indexer import build_chunks, write_index
from .synthesis_agent import SynthesisError, synthesize
from .transcript_ingredients import extract_transcript_ingredients, merge_transcript_ingredients

LOG = logging.getLogger(__name__)


def playback_proxy(aws, rid, video):
    output = video.parent / "playback.mp4"
    subprocess.run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-y",
            "-i",
            str(video),
            "-vf",
            "scale=-2:720",
            "-c:v",
            "libx264",
            "-preset",
            "veryfast",
            "-crf",
            "28",
            "-c:a",
            "aac",
            "-movflags",
            "+faststart",
            str(output),
        ],
        check=True,
        timeout=360,
    )
    key = f"raw/{rid}/playback.mp4"
    aws.s3.upload_file(str(output), aws.bucket, key, ExtraArgs={"ContentType": "video/mp4"})
    return key


def extract(aws, item, directory):
    rid = item["recipe_id"]
    video = directory / Path(item["video_s3_key"]).name
    source = directory / "transcript.json"
    aws.s3.download_file(aws.bucket, item["video_s3_key"], str(video))
    aws.s3.download_file(aws.bucket, item["transcript_s3_key"], str(source))
    duration, codec = probe(video)
    transcript = parse_transcript(json.loads(source.read_bytes()))
    if not transcript.words:
        raise InvalidClip("Couldn't understand the audio")
    if not transcript.languages_detected:
        job = aws.transcribe.get_transcription_job(
            TranscriptionJobName=f"andaaz-{rid}-{item['attempt']}"
        )["TranscriptionJob"]
        transcript.languages_detected = [v["LanguageCode"] for v in job.get("LanguageCodes", [])]

    starts = [float(t) for t in item.get("clip_start_seconds", [])]
    plan = plan_frames(detect_cues(transcript.words, starts), duration, starts)
    frames = extract_frames(video, directory, rid, plan)
    for frame in frames:
        aws.s3.upload_file(
            str(directory / f"{frame.frame_id}.jpg"),
            aws.bucket,
            frame.s3_key,
            ExtraArgs={"ContentType": "image/jpeg"},
        )
    proxy = playback_proxy(aws, rid, video) if codec != "h264" else None
    return transcript, duration, frames, proxy


def choose_review(primary, secondary, transcript, frames, cuts):
    """Prefer a better-supported draft, never average two conflicting estimates."""
    first, first_issues, first_checked = primary
    second, second_issues, second_checked = secondary
    names = Counter(name_key(i.name) for i in first.ingredients)
    reviewed_names = Counter(name_key(i.name) for i in second.ingredients)
    estimates = {
        name_key(i.name): i.display_amount
        for i in first.ingredients
        if i.quantity_source == "visual"
    }
    disagreements = {
        name_key(i.name)
        for i in second.ingredients
        if name_key(i.name) in estimates
        and i.quantity_source != "spoken"
        and i.display_amount != estimates[name_key(i.name)]
    }
    if disagreements:
        for draft, transcript_checked in ((first, first_checked), (second, second_checked)):
            for i in draft.ingredients:
                if name_key(i.name) in disagreements:
                    i.confidence = "low"
            assess(draft, transcript, frames, cuts, transcript_checked=transcript_checked)

    # Do not reward a reviewer for simply omitting difficult content.
    if (
        not names <= reviewed_names
        or len(second.steps) < len(first.steps)
        or len(second.vague_cue_resolutions) < len(first.vague_cue_resolutions)
    ):
        return first

    def rank(draft, issues):
        unknown = sum(i.quantity_source == "unknown" for i in draft.ingredients)
        visual = sum(i.quantity_source == "visual" for i in draft.ingredients)
        return unknown, issues, visual

    return second if rank(second, second_issues) < rank(first, first_issues) else first


def reviewed_recipe(aws, transcript, frames, directory, duration, hint, cuts):
    settings = aws.settings
    screen(aws, "INPUT", (hint or "") + "\n" + " ".join(w.text for w in transcript.words))
    api_key = None
    evidence = {}
    if settings.llm_provider == "gemini":
        api_key = resolve_gemini_api_key(settings, aws.session)
        evidence = extract_transcript_ingredients(aws, transcript, duration, cuts, api_key)

    def draft_recipe(model_id, secondary, compact):
        draft = synthesize(
            replace(settings, synthesis_model_id=model_id),
            transcript,
            frames,
            directory,
            duration,
            hint,
            cuts,
            secondary=secondary,
            compact=compact,
            gemini_api_key=api_key,
            transcript_ingredient_names=tuple(row.name for row in evidence.values()),
        )
        raw = draft.model_dump_json(exclude_none=True)
        screen(aws, "OUTPUT", raw)
        if unsafe(raw):
            raise PolicyBlock(SAFETY_NOTE)
        try:
            return validate_recipe(
                draft, frames, duration, transcript.languages_detected,
                omit_unlinked_visuals=settings.llm_provider == "gemini",
            )
        except ValueError as exc:
            if settings.llm_provider != "gemini":
                raise
            raise StructuredOutputException("Invalid recipe timeline.") from exc

    def generate(model_id, secondary):
        # One retry for invalid Gemini output, including citations. Keep the
        # original evidence and never retry policy interventions.
        try:
            checked = draft_recipe(model_id, secondary, False)
        except (StructuredOutputException, MaxTokensReachedException) as exc:
            if settings.llm_provider != "gemini" or secondary:
                raise
            LOG.warning(
                "Retrying Gemini recipe (%s, cause=%s)",
                type(exc).__name__, type(exc.__cause__).__name__,
            )
            checked = draft_recipe(model_id, secondary, True)
        names = frozenset(merge_transcript_ingredients(checked, evidence, frames, cuts))
        issues = assess(checked, transcript, frames, cuts, transcript_checked=names)
        return checked, issues, names

    alternate = settings.fallback_model_id
    can_review = alternate and alternate != settings.synthesis_model_id
    try:
        primary = generate(settings.synthesis_model_id, False)
    except MODEL_ERRORS + (SynthesisError,):
        if not can_review:
            raise
        return generate(alternate, True)[0]
    checked, issues, _ = primary
    if not can_review or (
        not issues and not any(i.quantity_source == "visual" for i in checked.ingredients)
    ):
        return checked
    try:
        secondary = generate(alternate, True)
    except MODEL_ERRORS + (SynthesisError,):
        return checked
    return choose_review(primary, secondary, transcript, frames, cuts)


def process(aws: AwsClients, rid: str, attempt: int):
    stage = "TRANSCRIBING"

    def advance(target, detail, **fields):
        nonlocal stage
        updated = aws.transition(rid, attempt, stage, target, detail, **fields)
        if updated:
            stage = target
        return updated

    item = advance("EXTRACTING_FRAMES", "Extracting cue keyframes")
    if not item:
        return
    try:
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            transcript, duration, frames, proxy = extract(aws, item, directory)
            if not advance(
                "SYNTHESIZING",
                "Synthesizing recipe steps",
                duration_sec=duration,
                frame_manifest=[f.model_dump() for f in frames],
                video_playback_key=proxy,
            ):
                return
            recipe = reviewed_recipe(
                aws,
                transcript,
                frames,
                directory,
                duration,
                item.get("dish_hint"),
                [float(t) for t in item.get("clip_start_seconds", [])],
            )
            review_audio(aws, item, recipe, transcript, directory / Path(item["video_s3_key"]).name, duration)
        if not advance("INDEXING", "Building recipe index"):
            return
        chunks = build_chunks(recipe, transcript, duration)
        keys = write_index(aws, rid, chunks)
        advance(
            "READY",
            f"Indexed {len(chunks)} chunks across {len(recipe.steps)} steps",
            structured_recipe=recipe.model_dump(),
            **keys,
        )
    except ModelThrottledException as exc:
        LOG.warning("Recipe provider busy (%s)", type(exc).__name__)
        message = "The recipe service is busy. Please try again in a few minutes."
        advance("FAILED", message, error_message=message)
    except (SynthesisError, StructuredOutputException, MaxTokensReachedException) as exc:
        LOG.warning(
            "Recipe generation failed (%s, cause=%s)",
            type(exc).__name__, type(exc.__cause__).__name__,
        )
        message = "We couldn't generate a complete recipe from this video. Please try again."
        advance("FAILED", message, error_message=message)
    except (InvalidClip, PolicyBlock) as exc:
        advance("FAILED", str(exc)[:300], error_message=str(exc)[:300])
    except Exception as exc:
        message = "Recipe synthesis failed, please retry"
        advance("FAILED", message, error_message=message)
        # Avoid putting user text or model responses into Lambda error records.
        raise RuntimeError(f"Worker failed ({type(exc).__name__})") from None


def prepare_batch(aws: AwsClients, rid: str, attempt: int):
    item = aws.transition(rid, attempt, "QUEUED", "JOINING", "Joining recipe clips")
    if not item:
        return
    stage = "JOINING"
    try:
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            paths = []
            for source in item["source_clips"]:
                path = directory / Path(source["s3_key"]).name
                aws.s3.download_file(aws.bucket, source["s3_key"], str(path))
                if path.stat().st_size != source["file_size_bytes"]:
                    raise InvalidClip("An uploaded clip changed. Please upload again.")
                paths.append(path)
            output = directory / "video.mp4"
            starts = join_clips(paths, output)
            aws.s3.upload_file(
                str(output),
                aws.bucket,
                item["video_s3_key"],
                ExtraArgs={"ContentType": "video/mp4"},
            )
        item = aws.transition(
            rid, attempt, stage, "TRANSCRIBING", "Transcribing audio", clip_start_seconds=starts
        )
        if item:
            stage = "TRANSCRIBING"
            aws.start_transcription(item)
    except InvalidClip as exc:
        aws.fail(rid, attempt, stage, str(exc))
    except Exception as exc:
        aws.fail(rid, attempt, stage, "Could not process the clips. Please retry.")
        raise RuntimeError(f"Batch failed ({type(exc).__name__})") from None
