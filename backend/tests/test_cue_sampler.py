import shutil
import subprocess
from itertools import pairwise

import pytest

from app.pipeline.cue_sampler import (
    Cue,
    PlannedFrame,
    Word,
    detect_cues,
    extract_frames,
    merge_cues,
    normalize,
    parse_transcript,
    plan_frames,
)


def pronunciation(text, start, language):
    return {
        "type": "pronunciation",
        "alternatives": [{"content": text}, {"content": "ignored"}],
        "start_time": str(start),
        "end_time": str(start + 0.25),
        "language_code": language,
    }


def test_mixed_transcript():
    segments = [{"start_time": "0", "end_time": "12", "transcript": "थोड़ा, Thoda sa"}]
    transcript = parse_transcript(
        {
            "results": {
                "items": [
                    pronunciation("थोड़ा", 1, "hi-IN"),
                    {"type": "punctuation", "alternatives": [{"content": ","}]},
                    pronunciation("Thoda", 6, "en-IN"),
                    pronunciation("sa", 6.5, "en-IN"),
                    pronunciation("घी", 11, "hi-IN"),
                    pronunciation("छोड", 11.5, "hi-IN"),
                ],
                "audio_segments": segments,
            }
        }
    )
    assert transcript.words[0] == Word("थोड़ा", 1, 1.25)
    assert transcript.audio_segments == segments
    assert transcript.languages_detected == ["hi-IN", "en-IN"]
    cues = detect_cues(transcript.words)
    assert cues == [Cue(1, "थोड़ा", 3), Cue(6, "Thoda sa", 3), Cue(11, "घी छोड", 3)]
    assert {f.matched_cue for f in plan_frames(cues, 60)} == {"Thoda sa", "घी छोड", "थोड़ा", None}


@pytest.mark.parametrize("variant", ["थोड़ा", "थोडा", "थोड़ा।"])
def test_normalization_preserves_devanagari_marks(variant):
    assert normalize(variant) == "थोडा"
    assert detect_cues([Word(variant, 0, 0.25)]) == [Cue(0, variant, 3)]


def test_only_exact_consecutive_words_match():
    text = (
        "ek add low high off next about some little enough mix ready change ghee "
        "घी roasted pinching orange jab aur tak ghee bhi chhod"
    )
    assert not detect_cues([Word(word, i, i + 1) for i, word in enumerate(text.split())])
    assert detect_cues([Word("JAB", 1, 2), Word("tak!", 2, 3)]) == [Cue(1, "JAB tak!", 1)]


def test_merge_retains_highest_weight_within_four_seconds():
    cues = [Cue(6, "golden", 3), Cue(2, "boil", 1), Cue(10.01, "roast", 1)]
    assert merge_cues(cues) == [cues[0], cues[2]]


def test_baselines_are_bucket_midpoints():
    assert plan_frames([], 180) == [PlannedFrame(t, None) for t in range(15, 180, 30)]


@pytest.mark.parametrize("duration", [60, 142.6, 300, 330])
def test_coverage_and_spacing_at_bucket_boundaries(duration):
    cues = [Cue(i * duration / 6 - 0.1, "golden", 3) for i in range(1, 7)]
    frames = plan_frames(cues, duration)
    times = [f.timestamp_sec for f in frames]
    assert len(frames) <= 20
    assert all(0 <= t <= duration - 0.1 for t in times)
    assert all(b - a >= 1.5 for a, b in pairwise(times))
    assert {int(t / (duration / 6)) for t in times} == set(range(6))
    assert times[-1] == duration - 0.1


def test_dense_cues_spend_spares_without_starving_later_buckets():
    cues = [Cue(t, "boil", 1) for t in range(0, 180, 5)]
    cues += [Cue(t, "golden", 3) for t in range(10, 180, 30)]
    frames = plan_frames(cues, 180)
    times = [f.timestamp_sec for f in frames]
    assert len(times) == 20
    assert all(b - a >= 1.5 for a, b in pairwise(times))
    for t in range(10, 180, 30):
        assert PlannedFrame(t + 0.5, "golden") in frames
        assert PlannedFrame(t + 2, "golden") in frames
    assert all(sum(i * 30 <= t < (i + 1) * 30 for t in times) >= 3 for i in range(6))


@pytest.mark.parametrize("duration", [0, -1, float("nan"), float("inf")])
def test_bad_duration(duration):
    with pytest.raises(ValueError, match="duration"):
        plan_frames([], duration)


def test_missing_jpeg_is_an_error(tmp_path, monkeypatch):
    monkeypatch.setattr(subprocess, "run", lambda *args, **kwargs: None)
    with pytest.raises(ValueError, match="No image"):
        extract_frames(tmp_path / "clip.mp4", tmp_path, "rec_test", [PlannedFrame(1, None)])


@pytest.mark.skipif(
    not shutil.which("ffmpeg") or not shutil.which("ffprobe"), reason="needs local FFmpeg"
)
def test_real_jpeg_extraction(tmp_path):
    video = tmp_path / "test clip.mp4"
    subprocess.run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-f",
            "lavfi",
            "-i",
            "testsrc2=s=320x180:d=2",
            "-c:v",
            "mpeg4",
            str(video),
        ],
        check=True,
    )
    manifest = extract_frames(video, tmp_path / "out", "rec_test", [PlannedFrame(1.25, "रंग")])
    assert [entry.model_dump() for entry in manifest] == [
        {
            "frame_id": "f_1250",
            "timestamp_sec": 1.25,
            "matched_cue": "रंग",
            "s3_key": "frames/rec_test/f_1250.jpg",
        }
    ]
    metadata = subprocess.check_output(
        [
            "ffprobe",
            "-v",
            "error",
            "-show_entries",
            "stream=codec_name,width,height",
            "-of",
            "csv=p=0",
            str(tmp_path / "out" / "f_1250.jpg"),
        ],
        text=True,
    )
    assert metadata.strip() == "mjpeg,640,360"


def test_cues_clustered_at_start_cannot_take_other_buckets_slots():
    cues = [Cue(t, "boil", 1) for t in range(0, 50, 5)]
    frames = plan_frames(cues, 300)
    assert sum(f.matched_cue is not None for f in frames) == 5
    assert [f.timestamp_sec for f in frames if f.matched_cue is None] == [75, 125, 175, 225, 275]


def test_highest_weight_leftovers_get_both_spares():
    cues = [Cue(t, "roast", 1) for t in range(0, 50, 5)]
    cues.extend(Cue(t, "thick", 3) for t in range(250, 270, 5))
    frames = plan_frames(cues, 300)
    assert PlannedFrame(260.5, "thick") in frames
    assert PlannedFrame(265.5, "thick") in frames


def test_no_cue_or_evidence_crosses_recording_cut():
    starts = [0, 10, 25]
    assert not detect_cues([Word("ghee", 9, 10), Word("chhod", 10, 11)], starts)
    frames = plan_frames([Cue(9.8, "golden", 3)], 90, starts)
    assert any(frame.matched_cue == "golden" for frame in frames)
    assert all(frame.timestamp_sec < 10 for frame in frames if frame.matched_cue == "golden")
    assert any(10 <= frame.timestamp_sec < 25 for frame in frames)


def test_fifteen_minute_batch_includes_short_clips():
    starts = [0, 300, 305, 310, 600, 895]
    frames = plan_frames([], 900, starts)
    assert len(frames) <= 20
    for left, right in pairwise([*starts, 900]):
        assert any(left <= frame.timestamp_sec < right for frame in frames)
