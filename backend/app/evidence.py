"""Conservative checks for common Hindi, Hinglish and English measurements."""

import re
import unicodedata
from bisect import bisect_right
from collections import Counter
from typing import NamedTuple

from .pipeline.cue_sampler import Transcript
from .schemas import FrameManifestEntry, StructuredRecipe

UNITS = {
    "tbsp": "tbsp|tbsps|tablespoons?|बड़े चम्मच|बड़ा चम्मच|bad[ae] cham{1,2}ach",
    "tsp": "tsp|tsps|teaspoons?|छोटे चम्मच|छोटा चम्मच|छोटी चम्मच|chh?ot[aei] cham{1,2}ach",
    "kg": "kg|kgs|kilograms?|kilos?|किलोग्राम|किलो",
    "g": "g|gm|gms|grams?|ग्राम",
    "ml": "ml|millilit(?:er|re)s?|एमएल|एम एल|मिलीलीटर|मिली लीटर",
    "l": "l|lit(?:er|re)s?|लीटर",
    "cup": "cups?|कप",
    "handful": "handfuls?|मुट्ठी|मुट्ठियाँ|mutthi",
    "glass": "glasses|glass|ग्लास|गिलास|gilas",
    "bowl": "bowls?|कटोरी|katori",
    "piece": "pieces?|pcs?|pods?|नग",
    "paav": "पाव|paav",
    "pinch": "pinch(?:es)?|चुटकी",
}
NAMES = {
    "carrot": ("carrot", "carrots", "gajar", "गाजर"),
    "sugar": ("sugar", "चीनी", "cheeni", "chini", "शक्कर", "shakkar"),
    "milk": ("milk", "दूध", "doodh", "dudh"),
    "ghee": ("ghee", "घी", "ghi"),
    "almond": ("almond", "almonds", "badam", "बादाम"),
    "cashew": ("cashew", "cashews", "kaju", "काजू"),
    "salt": ("salt", "namak", "नमक"),
    "flour": ("flour", "atta", "आटा"),
    "maida": ("maida", "मैदा", "मैदे", "all purpose flour", "all-purpose flour"),
    "rice": ("rice", "chawal", "चावल"),
    "water": ("water", "pani", "paani", "पानी"),
    "turmeric": ("turmeric", "haldi", "हल्दी"),
    "cumin": ("cumin", "jeera", "जीरा"),
    "oil": ("oil", "tel", "तेल"),
    "khoya": ("khoya", "khoa", "mawa", "खोया", "मावा"),
    "paneer": ("paneer", "पनीर"),
    "cardamom": ("cardamom", "cardamom pods", "इलायची", "इलाइची", "इलाइचियाँ", "elaichi"),
    "cardamom powder": ("cardamom powder", "इलायची का पाउडर", "इलाइची का पाउडर"),
    "baking powder": ("baking powder", "बेकिंग पाउडर"),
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
    "आधी": 0.5,
    "aadha": 0.5,
    "aadhi": 0.5,
    "quarter": 0.25,
    "एक चौथाई": 0.25,
    "दो चौथाई": 0.5,
    "तीन चौथाई": 0.75,
    "चौथाई": 0.25,
    "एक तिहाई": 1 / 3,
    "दो तिहाई": 2 / 3,
    "पौना": 0.75,
    "पौनी": 0.75,
    "pauna": 0.75,
    "सवा": 1.25,
    "sava": 1.25,
    "sawa": 1.25,
    "dedh": 1.5,
    "ढाई": 2.5,
    "dhai": 2.5,
    "do sau": 200,
    "teen sau": 300,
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
# Handle compound fractions before matching their final number alone.
for whole, word in enumerate(("एक", "दो", "तीन", "चार", "पाँच"), start=1):
    for prefix, offset in (("सवा", 0.25), ("साढ़े", 0.5), ("साढे", 0.5), ("पौने", -0.25)):
        NUMBERS[f"{prefix} {word}"] = whole + offset
        NUMBERS[f"{prefix} {whole}"] = whole + offset
NUMBER = r"(?:\d+(?:\.\d+)?(?:/\d+)?|" + "|".join(sorted(NUMBERS, key=len, reverse=True)) + ")"
# A spoken count can omit the unit when it names a whole cardamom pod.
# Keep the ingredient outside the match so replacing the amount preserves the noun.
COUNTED_CARDAMOM = (
    r"(?:कटी हुई )?(?:इलायची|इलाइची|इलाइचियाँ)(?!\w| (?:का )?पाउडर)"
)
MEASURE = re.compile(
    rf"(?<![\w./])({NUMBER})(?:\s*(?:–|-|to|से|se)\s*({NUMBER}))?\s*((?:"
    + "|".join(UNITS.values())
    + rf")(?!\w)|(?= {COUNTED_CARDAMOM}))",
    re.I,
)


def name_key(name: str) -> str:
    name = normalized(name)
    return next((key for key, aliases in NAMES.items() if name in aliases), name)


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
    return canonical(number(lo), number(hi) if hi else None, unit_key(u) if u else "piece")


def canonical(lo, hi, unit):
    if unit == "paav":
        return Amount(lo * 250, hi * 250 if hi else None, "g")
    return Amount(lo, hi, unit)


def amounts(text):
    return {amount(m) for m in MEASURE.finditer(text)}


def display(a: Amount):
    return f"{a.low:.12g}" + (f"–{a.high:.12g}" if a.high else "") + f" {a.unit}"


# Permit specific conversational links only. A free word window risks assigning
# the next ingredient's amount to the preceding one.
LINK = (
    r"(?:(?:हमें|hamein|humein) |(?:(?:मैंने|हमने|मैंने यहाँ|हमने यहाँ|maine|humne) )?"
    r"(?:लिया|ली|लिए|लिये|डाला|डाली|लेंगे|liya|li|liye|dala|dali|lenge)"
    r"(?: (?:है|हैं|hai|hain))?[ ,:]+)?"
)
EQUIVALENT = r"(?:(?:एक|ek|1) (?:ग्लास|गिलास|glass) (?:यानी|यानि|yaani|yani) )?"
SPOON = re.compile(
    rf"(?<![\w./])({NUMBER})(?:\s*(?:–|-|to|से|se)\s*({NUMBER}))?\s*"
    r"(?:चम्मच|chamach|chammach|spoons?)(?!\w)",
    re.I,
)
NEGATION = re.compile(r"^[ ,:]*(?:नहीं|नही|nahi|nahin|instead|not)(?!\w)")


def linked_names(match, extra=""):
    if match.re is MEASURE and not match[3]:
        return {"cardamom"}
    before = match.string[: match.start()].casefold()
    after = match.string[match.end() :].casefold()
    # In an unpunctuated list, the noun in "2 tbsp ghee 200 g sugar"
    # already belongs to the preceding amount. Exclude it from the next one.
    if match.re in (MEASURE, SPOON):
        preceding = list(MEASURE.finditer(before, max(0, len(before) - 80)))
        if (
            preceding
            and name_key(before[preceding[-1].end() :].strip(" ,:").removeprefix("of ")) in NAMES
        ):
            before = ""
    aliases = NAMES if not extra or extra in NAMES else {**NAMES, extra: (extra,)}
    before_names = {}
    after_names = {}
    for key, words in aliases.items():
        variants = "|".join(map(re.escape, sorted(words, key=len, reverse=True)))
        preceding = re.search(rf"(?<!\w)({variants})[ ,:]+{LINK}{EQUIVALENT}$", before)
        if preceding:
            before_names[key] = len(preceding[1])
        following = re.match(
            rf"[ ,:]*(?:ही |of |का |की |के )?(?:{variants})(?!\w| (?:का|की|के) [^ ]+ बनाने)", after
        )
        if following:
            after_names[key] = following.end()
    # "cardamom powder" is distinct from "cardamom", and "all purpose flour"
    # is distinct from "flour" when the complete name is available.
    def longest_names(matches):
        longest = max(matches.values(), default=0)
        return {key for key, length in matches.items() if length == longest}

    return longest_names(before_names) | longest_names(after_names)


def normalized(speech):
    return " ".join(unicodedata.normalize("NFC", speech.casefold()).split())


def spoken_amounts(name, speech):
    key = name_key(name)
    text = normalized(speech)
    found = set()
    for m in MEASURE.finditer(text):
        if key not in (linked := linked_names(m, key)):
            continue
        suffix = text[m.end() :]
        if not m[3]:
            suffix = re.sub(rf"^ {COUNTED_CARDAMOM}", "", suffix, count=1)
        if len(linked) != 1 or NEGATION.match(suffix):
            return set()
        # "one glass, i.e. 300 ml" gives a more precise equivalent. An
        # unintelligible unit after "i.e." is not proof of any ml amount.
        if unit_key(m[3]) == "glass" and re.match(r"^[ ,:]*(?:यानी|यानि|yaani|yani) ", suffix):
            continue
        found.add(amount(m))
    return found


MISHEARD_ML = re.compile(rf"(?<![\w./])({NUMBER})\s+(?:मूल|मूल्|mool)(?!\w)", re.I)


def millilitre_hint(name, speech):
    """Suggest a likely misheard unit only for a directly linked liquid."""
    key = name_key(name)
    if key not in ("milk", "water", "oil"):
        return None
    text = normalized(speech)
    matches = [m for m in MISHEARD_ML.finditer(text) if linked_names(m, key) == {key}]
    if len(matches) != 1 or re.search(r"नहीं|नही|\b(?:nahi|nahin|not)\b", text):
        return None
    if any(
        linked_names(m, key) == {key}
        and not (
            unit_key(m[3]) == "glass"
            and re.match(r"^[ ,:]*(?:यानी|यानि|yaani|yani) ", text[m.end() :])
        )
        for m in MEASURE.finditer(text)
    ):
        return None
    value = number(matches[0][1])
    return value if 0.01 <= value <= 100000 else None


def spoon_hint(name, speech):
    text = normalized(speech)
    key = name_key(name)
    matches = [m for m in SPOON.finditer(text) if linked_names(m, key) == {key}]
    if len(matches) == 1 and not NEGATION.match(text[matches[0].end() :]):
        m = matches[0]
        return number(m[1]), number(m[2]) if m[2] else None
    return None


def supported(match, ingredients):
    """A measurement must agree with the named ingredient if present."""
    value = amount(match)
    names = linked_names(match)
    if len(names) > 1:
        return False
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
    *,
    transcript_checked: frozenset[str] = frozenset(),
) -> int:
    """Annotate a validated copy and return the count of unresolved items."""
    times = {f.frame_id: f.timestamp_sec for f in frames}
    name_counts = Counter(name_key(item.name) for item in recipe.ingredients)

    def clip(t):
        return bisect_right(cuts, t)

    issues = 0
    for i in recipe.ingredients:
        if name_key(i.name) in transcript_checked:
            issues += i.quantity_source == "unknown"
            continue
        speech = " ".join(
            w.text
            for w in transcript.words
            if abs(w.start_sec - i.timestamp_sec) <= 5
            and clip(w.start_sec) == clip(i.timestamp_sec)
        )
        spoken = spoken_amounts(i.name, speech)
        unit = unit_key(i.unit)
        candidate = (
            canonical(i.estimated_quantity, i.quantity_max, unit)
            if (
                i.estimated_quantity
                and unit
                and (not i.quantity_max or i.quantity_max > i.estimated_quantity)
            )
            else None
        )
        # Recover a missing model quantity from a single direct transcript match.
        # A conflicting model amount or duplicated ingredient still needs review.
        if i.estimated_quantity is None and name_counts[name_key(i.name)] == 1 and len(spoken) == 1:
            (value,) = spoken
            if 0 < value.low <= 100000 and (
                value.high is None or value.low < value.high <= 100000
            ):
                candidate = value
        i.spoon_count = i.spoon_max = i.suggested_ml = None
        ml_hint = millilitre_hint(i.name, speech) if not spoken else None
        if candidate and spoken == {candidate}:
            i.quantity_source = "spoken"
            i.confidence = "high"
        elif (
            candidate
            and not spoken
            and ml_hint is None
            and not amounts(speech)
            and not SPOON.search(speech)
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
            if ml_hint and (candidate is None or candidate == Amount(ml_hint, None, "ml")):
                i.suggested_ml = ml_hint
            elif not spoken and (hint := spoon_hint(i.name, speech)):
                lo, hi = hint
                if 0 < lo <= 1000 and (hi is None or lo < hi <= 1000):
                    i.spoon_count, i.spoon_max = hint
            if (
                name_key(i.name) == "salt"
                and re.search(
                    r"(?:नमक|namak|salt) (?:स्वादानुसार|स्वाद अनुसार|swadanusar|to taste)",
                    normalized(speech),
                )
                and not amounts(speech)
                and not i.spoon_count
            ):
                i.display_amount = "To taste"
                i.quantity_source = "spoken"
                i.is_vague_estimate = True
                i.confidence = "medium"
                continue
            i.confidence = "low"
            issues += 1
        i.is_vague_estimate = i.quantity_source != "spoken"
        if i.quantity_source != "unknown":
            i.unit = candidate.unit
            i.estimated_quantity, i.quantity_max = candidate.low, candidate.high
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
        if name_key(i.name) not in transcript_checked:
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
