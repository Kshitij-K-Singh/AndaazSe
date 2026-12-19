"""Read a reviewed demo directly when model inference is unavailable."""

import re

from ..guardrails import ALLERGY, ALLERGY_NOTE, SAFETY_NOTE, unsafe
from ..schemas import CopilotOut, CopilotResponse, StructuredRecipe
from .copilot_agent import decline, grounded_response
from .tools import scale_ingredients, suggest_ingredient_substitution


def guided_reply(aws, item, request):
    recipe = StructuredRecipe.model_validate(item["structured_recipe"])
    q = request.message.casefold()
    if ALLERGY.search(
        " ".join([q, *(t.content for t in request.chat_history if t.role == "user")])
    ):
        return decline(ALLERGY_NOTE)
    if unsafe(q):
        return decline(SAFETY_NOTE)
    count = re.search(r"\b(\d{1,3})\s*(?:servings?|people|persons?|portions?)\b", q)
    lines = []
    tools = []
    if count and int(count[1]) > 0:
        servings = int(count[1])
        rows = scale_ingredients(recipe, servings)["ingredients"]
        tools.append("scale_ingredients")
        lines.append(
            f"For {servings} servings, "
            + ", ".join(f"{i['name']} — {i['display_amount']}" for i in rows)
            + "."
        )
    if any(word in q for word in ("substitute", "instead of", "swap", "replace")):
        names = [i.name.casefold() for i in recipe.ingredients] + ["khoya", "mawa"]
        name = next((n for n in names if n in q), "")
        result = suggest_ingredient_substitution(name, q)
        tools.append("suggest_ingredient_substitution")
        if result["known"]:
            lines.append(f"Possible substitute — {result['substitute']}. {result['dish_impact']}")
        else:
            lines.append("I can’t verify a suitable substitute.")
    if lines:
        return CopilotResponse(answer=" ".join(lines), citations=[], tools_used=tools)

    # Only route known topics to a stored step. Never invent a free-form answer.
    number = request.current_step_number if "step" in q or "timer" in q else None
    if match := re.search(r"\bstep\s+(\d{1,2})\b", q):
        number = int(match[1])
    elif "before" in q and "milk" in q:
        number = next(
            (
                s.step_number
                for s in recipe.steps
                if "before adding milk" in s.instruction.lower()
                or (
                    s.sensory_checkpoint
                    and "before adding milk" in s.sensory_checkpoint.visual_cue.lower()
                )
            ),
            None,
        )
    elif not number:
        words = set(re.findall(r"[a-z]{4,}", q)) - {
            "what",
            "should",
            "when",
            "does",
            "look",
            "like",
            "this",
            "with",
            "that",
            "have",
            "will",
            "before",
            "after",
            "long",
            "much",
            "many",
            "step",
            "timer",
            "adding",
        }
        scores = [
            (len(words.intersection(re.findall(r"[a-z]+", s.title.lower()))), s.step_number)
            for s in recipe.steps
        ]
        score, index = max(scores, default=(0, None))
        number = index if score else None
    if not number or not 1 <= number <= len(recipe.steps):
        return decline(
            "This guided demo covers the suggested questions, numbered steps and serving sizes."
        )
    step = recipe.steps[number - 1]
    cp = step.sensory_checkpoint
    answer = step.instruction + (" " + cp.visual_cue if cp else "")
    citation = dict(
        step_number=number,
        timestamp_sec=cp.timestamp_sec if cp else step.start_sec,
        frame_id=cp.frame_id if cp else step.primary_frame_id,
        excerpt=step.title,
    )
    timer = (
        dict(label=step.timer_label or step.title, seconds=step.duration_timer_sec)
        if step.duration_timer_sec
        else None
    )
    return grounded_response(
        aws,
        item,
        recipe,
        CopilotOut(answer=answer, citations=[citation], suggested_timer=timer),
        [],
    )
