"""Check synthesized recipes against the source video before indexing."""

import logging
import math
from collections.abc import Sequence

from .schemas import FrameManifestEntry, StructuredRecipe

logger = logging.getLogger(__name__)


def validate_recipe(
    recipe: StructuredRecipe,
    frame_manifest: Sequence[FrameManifestEntry],
    duration_sec: float,
    languages_detected: Sequence[str],
    *,
    omit_unlinked_visuals: bool = False,
) -> StructuredRecipe:
    """Return a validated copy, or raise ValueError without changing the input."""
    if not math.isfinite(duration_sec) or duration_sec <= 0:
        raise ValueError("Invalid video duration")
    if not recipe.steps:
        raise ValueError("Recipe has no steps")

    def check_time(timestamp: float) -> None:
        if not 0 <= timestamp <= duration_sec:
            raise ValueError(f"Timestamp {timestamp} outside the video")

    frames: dict[str, float] = {}
    for frame in frame_manifest:
        check_time(frame.timestamp_sec)
        if frame.frame_id in frames:
            raise ValueError(f"Duplicate frame ID {frame.frame_id}")
        frames[frame.frame_id] = frame.timestamp_sec
    if not frames:
        raise ValueError("Empty frame manifest")

    repaired = 0

    def resolve(frame_id: str | None, timestamp: float, end: float | None = None) -> str:
        nonlocal repaired
        check_time(timestamp)
        if (
            frame_id in frames
            and timestamp - 3 <= frames[frame_id] <= (end if end is not None else timestamp) + 3
        ):
            return frame_id
        nearest = min(frames, key=lambda key: abs(frames[key] - timestamp))
        if abs(frames[nearest] - timestamp) > 3:
            raise ValueError(f"No matching frame for {frame_id!r} near {timestamp}s")
        repaired += 1
        return nearest

    checked = recipe.model_copy(deep=True)
    checked.languages_detected = list(languages_detected)
    if omit_unlinked_visuals:
        # Speech can identify an ingredient in a gap between sampled frames.
        # Drop unsupported visual claims instead of moving them to a distant shot.
        def has_frame(timestamp: float) -> bool:
            check_time(timestamp)
            return any(abs(t - timestamp) <= 3 for t in frames.values())

        for ingredient in checked.ingredients:
            if ingredient.frame_id is not None and not has_frame(ingredient.timestamp_sec):
                ingredient.frame_id = None
                ingredient.visual_evidence = None
                ingredient.confidence = "low"
        checked.vague_cue_resolutions = [
            cue for cue in checked.vague_cue_resolutions if has_frame(cue.timestamp_sec)
        ]
        for step in checked.steps:
            checkpoint = step.sensory_checkpoint
            if checkpoint and not has_frame(checkpoint.timestamp_sec):
                step.sensory_checkpoint = None

    count = len(checked.ingredients) + len(checked.vague_cue_resolutions) + len(checked.steps)
    for ingredient in checked.ingredients:
        if ingredient.frame_id is None:
            check_time(ingredient.timestamp_sec)
        else:
            resolved = resolve(ingredient.frame_id, ingredient.timestamp_sec)
            if ingredient.frame_id != resolved:
                ingredient.confidence = "low"
            ingredient.frame_id = resolved
    for cue in checked.vague_cue_resolutions:
        resolved = resolve(cue.frame_id, cue.timestamp_sec)
        if resolved != cue.frame_id:
            cue.confidence = "low"
        cue.frame_id = resolved

    previous_start = 0.0
    for number, step in enumerate(checked.steps, start=1):
        if step.step_number != number:
            raise ValueError("Step numbers must be contiguous starting at 1")
        check_time(step.start_sec)
        check_time(step.end_sec)
        if step.start_sec >= step.end_sec:
            raise ValueError(f"Step {number} must end after it starts")
        if step.start_sec < previous_start:
            raise ValueError("Steps must be ordered by start time")
        previous_start = step.start_sec
        # Steps have an interval instead of a single citation timestamp.
        step.primary_frame_id = resolve(step.primary_frame_id, step.start_sec, step.end_sec)
        checkpoint = step.sensory_checkpoint
        if checkpoint is not None:
            count += 1
            checkpoint.frame_id = resolve(checkpoint.frame_id, checkpoint.timestamp_sec)

    if repaired / count > 0.2:
        logger.warning("Repaired frame references for %d of %d recipe items", repaired, count)
    return checked
