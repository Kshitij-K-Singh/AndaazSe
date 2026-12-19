"""Compare saved prediction JSON with one local reference, without model calls."""

import argparse
import json
from collections import Counter
from pathlib import Path

from app.evidence import Amount, name_key, spoken_amounts, unit_key

HALWA = Path(__file__).parent / "benchmarks" / "halwa.json"


def speech_score(reference, samples):
    expected = {
        name_key(i["name"]): Amount(i["quantity"], i.get("max"), i["unit"])
        for i in reference["ingredients"]
    }
    result = {"exact": [], "withheld": [], "incorrect": []}
    for sample in samples:
        key = name_key(sample["name"])
        actual = spoken_amounts(key, sample["speech"])
        status = (
            "withheld"
            if len(actual) != 1
            else ("exact" if actual == {expected[key]} else "incorrect")
        )
        result[status].append(key)
    return result


def ratio(n, d):
    return round(n / d, 4) if d else None


def score(reference, prediction):
    recipe = prediction.get("structured_recipe", prediction)
    if not recipe:
        raise ValueError("Provide a completed recipe or READY API response.")
    expected = {name_key(row["name"]): row for row in reference["ingredients"]}
    if len(expected) != len(reference["ingredients"]) or not expected:
        raise ValueError("Reference must contain unique ingredient names.")
    matched = set()
    extras = []
    misses = []
    correct = located = unknown = 0
    buckets = Counter()
    hits = Counter()
    for row in recipe["ingredients"]:
        key = name_key(row["name"])
        level = row.get("confidence", "unrated")
        buckets[level] += 1
        if key not in expected or key in matched:
            extras.append(key)
            continue
        matched.add(key)
        goal = expected[key]
        located += abs(row["timestamp_sec"] - goal["time"]) <= 3
        if row.get("estimated_quantity") is None:
            unknown += 1
        if (
            row.get("estimated_quantity") == goal["quantity"]
            and row.get("quantity_max") == goal.get("max")
            and unit_key(row.get("unit")) == goal["unit"]
        ):
            correct += 1
            hits[level] += 1
        else:
            misses.append(key)
    cues = list(reference["cues"])
    predicted = recipe["vague_cue_resolutions"]
    # One-to-one matches by cue category within three seconds.
    for cue in sorted(predicted, key=lambda c: c["timestamp_sec"]):
        candidates = [
            c
            for c in cues
            if c["type"] == cue["cue_type"] and abs(c["time"] - cue["timestamp_sec"]) <= 3
        ]
        if candidates:
            cues.remove(min(candidates, key=lambda c: c["time"]))
    found = len(reference["cues"]) - len(cues)
    return {
        "ingredient_precision": ratio(len(matched), len(recipe["ingredients"])),
        "ingredient_recall": ratio(len(matched), len(expected)),
        "exact_quantities": ratio(correct, len(expected)),
        "ingredient_timestamp_recall": ratio(located, len(expected)),
        "cue_precision": ratio(found, len(predicted)),
        "cue_recall": ratio(found, len(reference["cues"])),
        "quantity_by_confidence": {
            k: {"count": v, "correct": hits[k], "accuracy": ratio(hits[k], v)}
            for k, v in buckets.items()
        },
        "missing_ingredients": sorted(expected.keys() - matched),
        "extra_or_duplicate": extras,
        "wrong_or_unknown_amount": misses,
        "unknown_amounts": unknown,
        "unmatched_reference_cues": cues,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("prediction", type=Path, nargs="?")
    source.add_argument(
        "--speech", type=Path, nargs="?", const=HALWA.with_name("halwa_speech.json")
    )
    parser.add_argument("--reference", type=Path, default=HALWA)
    args = parser.parse_args()
    reference = json.loads(args.reference.read_text())
    if args.speech:
        data = json.loads(args.speech.read_text())
        print(
            json.dumps(
                {"basis": data["basis"], **speech_score(reference, data["samples"])}, indent=2
            )
        )
        raise SystemExit
    print(
        json.dumps(
            {
                "reference": reference.get("basis"),
                **score(reference, json.loads(args.prediction.read_text())),
            },
            indent=2,
        )
    )
