"""Conservative checks for common Hindi, Hinglish and English measurements."""

import re
import unicodedata
from bisect import bisect_right
from typing import NamedTuple

from .pipeline.cue_sampler import Transcript
from .schemas import FrameManifestEntry, StructuredRecipe

UNITS = {
    "tbsp": "tbsp|tbsps|tablespoons?|बड़े चम्मच|बड़ा चम्मच|bade chamach|bada chamach",
    "tsp": "tsp|tsps|teaspoons?|छोटे चम्मच|छोटा चम्मच|chote chamach|chota chamach",
    "kg": "kg|kgs|kilograms?|kilos?|किलो|किलोग्राम",
    "g": "g|gm|gms|grams?|ग्राम",
    "ml": "ml|millilit(?:er|re)s?|एमएल|मिलीलीटर",
    "l": "l|lit(?:er|re)s?|लीटर",
    "cup": "cups?|कप",
    "pinch": "pinch(?:es)?|चुटकी",
}
NAMES = {
    "carrot": "carrot carrots gajar गाजर",
    "sugar": "sugar चीनी cheeni chini शक्कर shakkar",
    "milk": "milk दूध doodh dudh",
    "ghee": "ghee घी ghi",
    "almond": "almond almonds badam बादाम",
    "cashew": "cashew cashews kaju काजू",
    "salt": "salt namak नमक",
    "oil": "oil tel तेल",
}
NUMBERS = {
    "one": 1,
    "एक": 1,
    "ek": 1,
    "two": 2,
    "दो": 2,
    "do": 2,
    "three": 3,
    "तीन": 3,
    "teen": 3,
    "four": 4,
    "चार": 4,
    "five": 5,
    "पाँच": 5,
    "half": 0.5,
    "आधा": 0.5,
    "डेढ़": 1.5,
    "डेढ": 1.5,
    "पच्चीस": 25,
    "दो सौ": 200,
    "तीन सौ": 300,
    "two hundred": 200,
    "three hundred": 300,
}
NUMBER = r"(?:\d+(?:\.\d+)?(?:/\d+)?|" + "|".join(sorted(NUMBERS, key=len, reverse=True)) + ")"
MEASURE = re.compile(
    rf"(?<![\w./])({NUMBER})(?:\s*(?:–|-|to|से|se)\s*({NUMBER}))?\s*("
    + "|".join(UNITS.values())
    + r")(?!\w)",
    re.I,
)


def name_key(name: str) -> str:
    name = name.strip().casefold()
    return next((k for k, v in NAMES.items() if name in v.split()), name)


def unit_key(unit: str | None) -> str | None:
    return next((k for k, v in UNITS.items() if re.fullmatch(v, (unit or "").strip(), re.I)), None)


class Amount(NamedTuple):
    low: float
    high: float | None
    unit: str


def number(value):
    value = value.casefold()
    if value in NUMBERS:
        return NUMBERS[value]
    n, _, d = value.partition("/")
    return float(n) / float(d or 1) if float(d or 1) else -1


def amount(match):
    lo, hi, u = match.groups()
    return Amount(number(lo), number(hi) if hi else None, unit_key(u))


def amounts(text):
    return {amount(m) for m in MEASURE.finditer(text)}


def display(a: Amount):
    return f"{a.low:g}" + (f"–{a.high:g}" if a.high else "") + f" {a.unit}"


def spoken_amounts(name, speech):
    # Require a nearby ingredient name. Never count the model's own quote as proof.
    key = name_key(name)
    aliases = NAMES[key].split() if key in NAMES else [key] if key else []
    if not aliases:
        return set()
    text = " ".join(unicodedata.normalize("NFC", speech.casefold()).split())
    names = "|".join(re.escape(a) for a in aliases)
    found = set()
    for m in MEASURE.finditer(text):
        before, after = text[: m.start()], text[m.end() :]
        if re.search(rf"(?<!\w)(?:{names})[ ,:]*$", before) or re.match(
            rf"[ ,:]*(?:of |का |की |के )?(?:{names})(?!\w)", after
        ):
            found.add(amount(m))
    return found


def supported(match, ingredients):
    """Check the named ingredient too, so a sugar amount cannot authorize a salt claim."""
    value = amount(match)
    adjacent = match.string[: match.start()].casefold()
    following = match.string[match.end() :].casefold()
    names = set()
    for name, aliases in NAMES.items():
        alternatives = "|".join(aliases.split())
        if re.match(rf"[ ,:]*(?:of |का |की |के )?(?:{alternatives})(?!\w)", following) or re.search(
            rf"(?<!\w)(?:{alternatives})[ ,:]*$", adjacent
        ):
            names.add(name)
    return any(
        (not names or name_key(i.name) in names)
        and i.quantity_source != "unknown"
        and i.estimated_quantity is not None
        and value == Amount(i.estimated_quantity, i.quantity_max, unit_key(i.unit))
        for i in ingredients
    )


def assess(
    recipe: StructuredRecipe,
    transcript: Transcript,
    frames: list[FrameManifestEntry],
    cuts: list[float],
) -> int:
    """Annotate a validated copy and return the count of unresolved items."""
    times = {f.frame_id: f.timestamp_sec for f in frames}

    def clip(t):
        return bisect_right(cuts, t)

    issues = 0
    for i in recipe.ingredients:
        speech = " ".join(
            w.text
            for w in transcript.words
            if abs(w.start_sec - i.timestamp_sec) <= 5
            and clip(w.start_sec) == clip(i.timestamp_sec)
        )
        spoken = spoken_amounts(i.name, speech)
        unit = unit_key(i.unit)
        candidate = (
            Amount(i.estimated_quantity, i.quantity_max, unit)
            if (
                i.estimated_quantity
                and unit
                and (not i.quantity_max or i.quantity_max > i.estimated_quantity)
            )
            else None
        )
        if candidate and spoken == {candidate}:
            i.quantity_source = "spoken"
            i.confidence = "high"
        elif (
            candidate
            and not spoken
            and not amounts(speech)
            and i.is_vague_estimate
            and i.confidence != "low"
            and (i.visual_evidence or "").strip()
            and i.frame_id in times
            and abs(times[i.frame_id] - i.timestamp_sec) <= 3
            and clip(times[i.frame_id]) == clip(i.timestamp_sec)
        ):
            i.quantity_source = "visual"
            i.confidence = "medium"
        else:
            i.quantity_source = "unknown"
            i.estimated_quantity = i.quantity_max = i.unit = None
            i.display_amount = "Confirm amount"
            i.confidence = "low"
            issues += 1
        i.is_vague_estimate = i.quantity_source != "spoken"
        if i.quantity_source != "unknown":
            i.unit = unit
            i.display_amount = display(candidate)

    # A rejected number must not reappear as an instruction in a different tab.
    def scrub(text):
        nonlocal issues

        def replace(m):
            nonlocal issues
            if supported(m, recipe.ingredients):
                return m.group()
            issues += 1
            return "[confirm amount]"

        return MEASURE.sub(replace, text) if text else text

    for i in recipe.ingredients:
        i.visual_evidence = scrub(i.visual_evidence)
        i.original_phrase = scrub(i.original_phrase)
    for step in recipe.steps:
        step.title = scrub(step.title)
        step.timer_label = scrub(step.timer_label)
        step.instruction = scrub(step.instruction)
        step.warning_tip = scrub(step.warning_tip)
        if step.sensory_checkpoint:
            cp = step.sensory_checkpoint
            cp.visual_cue = scrub(cp.visual_cue)
            cp.texture_or_aroma_cue = scrub(cp.texture_or_aroma_cue)
            cp.checkpoint_name = scrub(cp.checkpoint_name)
    for cue in recipe.vague_cue_resolutions:
        count = issues
        cue.spoken_cue = scrub(cue.spoken_cue)
        cue.resolved_meaning = scrub(cue.resolved_meaning)
        cue.visual_observation = scrub(cue.visual_observation)
        if issues > count or clip(times[cue.frame_id]) != clip(cue.timestamp_sec):
            cue.confidence = "low"
        if cue.confidence == "low":
            issues += 1
    return issues
