"""Probe uploads and produce one continuous, seekable timeline for a recipe."""

import json
import math
import subprocess
from pathlib import Path

MAX_DURATION_SEC = 15 * 60
MAX_CLIPS = 10
FPS = 25


class InvalidClip(ValueError):
    pass


def inspect_clip(video: Path) -> tuple[float, str, bool]:
    try:
        raw = subprocess.check_output(
            [
                "ffprobe",
                "-v",
                "error",
                "-protocol_whitelist",
                "file",
                "-show_entries",
                "stream=codec_type,codec_name:format=duration",
                "-of",
                "json",
                str(video),
            ],
            timeout=30,
        )
        metadata = json.loads(raw)
        duration = float(metadata["format"]["duration"])
        streams = metadata["streams"]
        codec = next(s["codec_name"] for s in streams if s["codec_type"] == "video")
        audio = any(s["codec_type"] == "audio" for s in streams)
        if not math.isfinite(duration) or duration < 0.1:
            raise ValueError
    except (subprocess.SubprocessError, KeyError, StopIteration, ValueError) as exc:
        raise InvalidClip("Could not read the video. Please retry.") from exc
    if duration > MAX_DURATION_SEC:
        raise InvalidClip("Video too long")
    return duration, codec, audio


def probe(video: Path) -> tuple[float, str]:
    duration, codec, _ = inspect_clip(video)
    return duration, codec


def join_clips(paths: list[Path], output: Path) -> list[float]:
    """Normalize dimensions and audio before concatenating in the supplied order."""
    if not 2 <= len(paths) <= MAX_CLIPS:
        raise InvalidClip(f"Choose 2 to {MAX_CLIPS} clips.")
    info = [inspect_clip(p) for p in paths]
    if math.fsum(d for d, _, _ in info) > MAX_DURATION_SEC:
        raise InvalidClip("Combined video exceeds 15 minutes.")
    if not any(audio for _, _, audio in info):
        raise InvalidClip("Include at least one clip with spoken instructions.")

    command = ["ffmpeg", "-nostdin", "-v", "error", "-y"]
    filters = []
    starts = []
    elapsed = 0.0
    for i, (path, (duration, _, audio)) in enumerate(zip(paths, info, strict=True)):
        command.extend(["-protocol_whitelist", "file", "-threads", "1", "-i", str(path)])
        # Round cumulative boundaries so rounding each clip cannot drift over the limit.
        starts.append(round(elapsed * FPS) / FPS)
        elapsed += duration
        length = round(elapsed * FPS) / FPS - starts[-1]
        filters.append(
            f"[{i}:v:0]setpts=PTS-STARTPTS,fps={FPS},"
            "scale=1280:720:force_original_aspect_ratio=decrease:force_divisible_by=2,"
            "pad=1280:720:(ow-iw)/2:(oh-ih)/2,setsar=1,format=yuv420p,"
            f"tpad=stop_mode=clone:stop_duration={length:.2f},trim=duration={length:.2f}[v{i}]"
        )
        source = (
            f"[{i}:a:0]aresample=48000,aformat=channel_layouts=stereo,apad"
            if audio
            else "anullsrc=r=48000:cl=stereo"
        )
        filters.append(f"{source},atrim=duration={length:.2f},asetpts=N/SR/TB[a{i}]")
    streams = "".join(f"[v{i}][a{i}]" for i in range(len(paths)))
    filters.append(f"{streams}concat=n={len(paths)}:v=1:a=1[outv][outa]")
    command.extend(
        [
            "-filter_complex_threads",
            "2",
            "-filter_complex",
            ";".join(filters),
            "-map",
            "[outv]",
            "-map",
            "[outa]",
            "-c:v",
            "libx264",
            "-preset",
            "veryfast",
            "-crf",
            "26",
            "-threads",
            "2",
            "-c:a",
            "aac",
            "-movflags",
            "+faststart",
            str(output),
        ]
    )
    subprocess.run(command, check=True, timeout=720)
    actual, _ = probe(output)
    if abs(actual - elapsed) > 0.1:
        raise InvalidClip("Could not preserve clip timing. Please retry.")
    return starts
