"""Select bilingual cooking cues and extract local JPEGs for synthesis."""

import math
import subprocess
import unicodedata
from bisect import bisect_right
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from ..schemas import FrameManifestEntry

BUCKETS = 6
FRAMES_PER_BUCKET = 3
MAX_FRAMES = 20
MIN_GAP_SEC = 1.5

# fmt: off
CUES = {
    # weight 3: quantity and sensory cues (highest value)
    3: [
        "thoda", "thoda sa", "itna", "mutthi", "andaaz", "chutki", "katori", "chamach",
        "pinch", "handful", "rang", "laal", "golden", "gaadha", "thick", "sukh",
        "khushboo", "bubble", "ghee chhod",
        "थोड़ा", "इतना", "मुट्ठी", "अंदाज़ा", "चुटकी", "कटोरी", "चम्मच",
        "रंग", "लाल", "गाढ़ा", "खुशबू", "घी छोड़",
    ],
    # weight 1: action and transition cues
    1: [
        "bhoon", "roast", "ubal", "boil", "simmer", "dheemi", "jab tak", "until",
        "भून", "उबाल", "धीमी", "जब तक",
    ],
}
# fmt: on


@dataclass(frozen=True)
class Word:
    text: str
    start_sec: float
    end_sec: float


@dataclass
class Transcript:
    words: list[Word]
    audio_segments: list[dict]
    languages_detected: list[str]


def parse_transcript(document: dict) -> Transcript:
    results = document["results"]
    words = []
    languages = []
    for item in results["items"]:
        if item["type"] != "pronunciation":
            continue
        words.append(
            Word(
                item["alternatives"][0]["content"],
                float(item["start_time"]),
                float(item["end_time"]),
            )
        )
        language = item.get("language_code")
        if language and language not in languages:
            languages.append(language)
    return Transcript(words, results.get("audio_segments", []), languages)


def normalize(text: str) -> str:
    decomposed = unicodedata.normalize("NFD", text.lower()).replace("\u093c", "")
    composed = unicodedata.normalize("NFC", decomposed)
    # Regex word boundaries can split Devanagari vowel signs from consonants.
    return "".join(" " if unicodedata.category(c).startswith("P") else c for c in composed).strip()


_WEIGHTS = {
    tuple(normalize(phrase).split()): weight
    for weight, phrases in CUES.items()
    for phrase in phrases
}
_MAX_WORDS = max(map(len, _WEIGHTS))


@dataclass(frozen=True)
class Cue:
    timestamp_sec: float
    text: str
    weight: int


def detect_cues(words: Sequence[Word], clip_starts: Sequence[float] = ()) -> list[Cue]:
    """Prefer the longest exact phrase and preserve its spoken spelling."""
    tokens = [(token, i) for i, word in enumerate(words) for token in normalize(word.text).split()]
    cues = []
    pos = 0
    while pos < len(tokens):
        for size in range(min(_MAX_WORDS, len(tokens) - pos), 0, -1):
            phrase = tuple(token for token, _ in tokens[pos : pos + size])
            if phrase in _WEIGHTS:
                first = tokens[pos][1]
                last = tokens[pos + size - 1][1]
                if clip_starts and bisect_right(
                    clip_starts, words[first].start_sec
                ) != bisect_right(clip_starts, words[last].start_sec):
                    continue
                text = " ".join(word.text for word in words[first : last + 1])
                cues.append(Cue(words[first].start_sec, text, _WEIGHTS[phrase]))
                pos += size
                break
        else:
            pos += 1
    return cues


def merge_cues(cues: Sequence[Cue]) -> list[Cue]:
    merged = []
    for cue in sorted(cues, key=lambda c: c.timestamp_sec):
        if not merged or cue.timestamp_sec - merged[-1].timestamp_sec > 4:
            merged.append(cue)
        elif cue.weight > merged[-1].weight:
            merged[-1] = cue
    return merged


@dataclass(frozen=True)
class PlannedFrame:
    timestamp_sec: float
    matched_cue: str | None


def plan_frames(
    cues: Sequence[Cue], duration_sec: float, clip_starts: Sequence[float] = ()
) -> list[PlannedFrame]:
    """Distribute the main bursts before spending spare slots on other cues."""
    if not math.isfinite(duration_sec) or duration_sec < 0.1:
        raise ValueError("Invalid video duration")
    width = duration_sec / BUCKETS
    buckets: list[list[Cue]] = [[] for _ in range(BUCKETS)]
    for cue in merge_cues([c for c in cues if 0 <= c.timestamp_sec <= duration_sec]):
        buckets[min(int(cue.timestamp_sec / width), BUCKETS - 1)].append(cue)

    frames: list[PlannedFrame] = []

    def schedule(t: float, cue: Cue | None = None) -> None:
        t = max(0.0, min(t, duration_sec - 0.1))
        # A burst must not present a different clip as evidence for this cue.
        if (
            cue
            and clip_starts
            and bisect_right(clip_starts, t) != bisect_right(clip_starts, cue.timestamp_sec)
        ):
            return
        if len(frames) < MAX_FRAMES and all(
            abs(t - f.timestamp_sec) >= MIN_GAP_SEC for f in frames
        ):
            frames.append(PlannedFrame(t, cue.text if cue else None))

    # For short recordings that could disappear between buckets, reserve one
    # representative frame each before filling the rest of the shared budget.
    if clip_starts:
        for start, end in zip(clip_starts, [*clip_starts[1:], duration_sec], strict=True):
            strongest = max(
                (c for c in cues if start <= c.timestamp_sec < end),
                key=lambda c: c.weight,
                default=None,
            )
            t = (start + end) / 2
            if strongest:
                t = min(strongest.timestamp_sec + 0.5, end - 0.1)
            schedule(max(start, t), strongest)

    leftovers = []
    if clip_starts:
        # Keep six-bucket coverage for longer stretches of the same recording.
        for i, bucket in enumerate(buckets):
            if not any(i * width <= f.timestamp_sec < (i + 1) * width for f in frames):
                cue = max(bucket, key=lambda c: c.weight, default=None)
                t = (
                    min(cue.timestamp_sec + 0.5, (i + 1) * width - 0.1)
                    if cue
                    else (i + 0.5) * width
                )
                schedule(t, cue)
    for i, bucket in enumerate(buckets):
        if not bucket:
            continue
        bucket.sort(key=lambda c: -c.weight)
        primary = bucket[0]
        start_count = len(frames)
        # Prefer "during" over "before" unless it would leave the bucket.
        offsets = (0.5, -0.8, 2.0)
        if primary.timestamp_sec + 0.5 >= (i + 1) * width and i < BUCKETS - 1:
            offsets = (-0.8, 0.5, 2.0)
        for offset in offsets:
            schedule(primary.timestamp_sec + offset, primary)

        # Reuse slots freed by deduplication in this same part of the video.
        for cue in bucket[1:]:
            if len(frames) - start_count < FRAMES_PER_BUCKET:
                schedule(cue.timestamp_sec + 0.5, cue)
            else:
                leftovers.append(cue)

    spare_count = MAX_FRAMES - BUCKETS * FRAMES_PER_BUCKET
    spare_limit = len(frames) + spare_count
    for cue in sorted(leftovers, key=lambda c: -c.weight):
        if len(frames) >= spare_limit:
            break
        schedule(cue.timestamp_sec + 0.5, cue)

    # Add baseline shots last so a nearby cue always wins.
    for i, bucket in enumerate(buckets):
        if not bucket:
            schedule((i + 0.5) * width)
    return sorted(frames, key=lambda f: f.timestamp_sec)


def extract_frames(
    video: Path, output_dir: Path, recipe_id: str, frames: Sequence[PlannedFrame]
) -> list[FrameManifestEntry]:
    """Create local files and a manifest of their intended S3 keys."""
    output_dir.mkdir(parents=True, exist_ok=True)
    manifest = []
    for frame in frames:
        frame_id = f"f_{int(frame.timestamp_sec * 1000)}"
        path = output_dir / f"{frame_id}.jpg"
        subprocess.run(
            [
                "ffmpeg",
                "-v",
                "error",
                "-y",
                "-ss",
                f"{frame.timestamp_sec:.2f}",
                "-i",
                str(video),
                "-frames:v",
                "1",
                "-vf",
                "scale=640:-2",
                "-q:v",
                "5",
                str(path),
            ],
            check=True,
        )
        # ffmpeg can exit successfully without a frame for a seek past EOF.
        if not path.is_file() or path.stat().st_size == 0:
            raise ValueError(f"No image at {frame.timestamp_sec}s")
        manifest.append(
            FrameManifestEntry(
                frame_id=frame_id,
                timestamp_sec=frame.timestamp_sec,
                s3_key=f"frames/{recipe_id}/{path.name}",
                matched_cue=frame.matched_cue,
            )
        )
    return manifest
