"""Apply a cook's edits to a private copy. Never change the shared recipe or its index."""

import re
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from .evidence import MEASURE, NAMES, Amount, amount, display, linked_names, name_key
from .schemas import StructuredRecipe

Quantity = Annotated[float, Field(strict=True, ge=0.01, le=100000, allow_inf_nan=False)]


class Correction(BaseModel):
    model_config = ConfigDict(extra="forbid")
    index: int = Field(strict=True, ge=0)
    quantity: Quantity
    maximum: Quantity | None = None
    unit: Literal[
        "g", "kg", "ml", "l", "tsp", "tbsp", "cup", "pinch", "handful", "glass", "bowl", "piece"
    ]

    @model_validator(mode="after")
    def ordered(self):
        if self.maximum is not None and self.maximum <= self.quantity:
            raise ValueError("The upper amount must exceed the lower amount.")
        return self


PLACEHOLDER = re.compile(r"\[confirm amount\]", re.I)


def apply_amount(recipe, index, value, source):
    row = recipe.ingredients[index]
    key = name_key(row.name)
    unique = sum(name_key(i.name) == key for i in recipe.ingredients) == 1
    previous = Amount(row.estimated_quantity, row.quantity_max, row.unit)
    row.estimated_quantity, row.quantity_max, row.unit = value
    row.display_amount = display(value)
    row.is_vague_estimate = False
    row.quantity_source = source
    row.confidence = "high" if source == "confirmed" else "medium"
    row.spoon_count = row.spoon_max = row.suggested_ml = None
    replace_mentions(recipe, key, unique, previous, row.display_amount)


def replace_mentions(recipe, key, unique, previous, display_amount):
    if not unique:
        return

    # Only repair an explicitly named measurement. Never rewrite a quote or a timer.
    def update(text):
        if not text:
            return text

        def change(m):
            if linked_names(m, key) != {key}:
                return m.group()
            if m.re is MEASURE and amount(m) != previous:
                return m.group()
            return display_amount

        return PLACEHOLDER.sub(change, MEASURE.sub(change, text))

    for step in recipe.steps:
        step.instruction = update(step.instruction)
        step.warning_tip = update(step.warning_tip)
        if step.sensory_checkpoint:
            step.sensory_checkpoint.visual_cue = update(step.sensory_checkpoint.visual_cue)
    for cue in recipe.vague_cue_resolutions:
        cue.resolved_meaning = update(cue.resolved_meaning)


def corrected(raw, corrections):
    recipe = StructuredRecipe.model_validate(raw).model_copy(deep=True)
    seen = set()
    for edit in corrections:
        if edit.index >= len(recipe.ingredients) or edit.index in seen:
            raise ValueError("Invalid ingredient selection.")
        seen.add(edit.index)
        apply_amount(
            recipe, edit.index, Amount(edit.quantity, edit.maximum, edit.unit), "confirmed"
        )
    return recipe


def step_amounts(recipe, scaled):
    """Keep confirmed amounts visible even when the original instruction had no number."""
    for item, row in zip(recipe.ingredients, scaled, strict=True):
        if (
            item.estimated_quantity is None
            or not item.unit
            or item.display_amount == row["display_amount"]
        ):
            continue
        key = name_key(item.name)
        replace_mentions(
            recipe,
            key,
            sum(name_key(i.name) == key for i in recipe.ingredients) == 1,
            Amount(item.estimated_quantity, item.quantity_max, item.unit),
            row["display_amount"],
        )
    result = {}
    for step in recipe.steps:
        text = (step.title + " " + step.instruction).casefold()
        keys = {name_key(n) for n in step.key_ingredients}
        for row in scaled:
            if row["quantity_source"] not in ("confirmed", "audio"):
                continue
            key = name_key(row["name"])
            aliases = NAMES[key].split() if key in NAMES else [key]
            if key in keys or any(
                re.search(rf"(?<!\w){re.escape(n)}(?!\w)", text) for n in aliases
            ):
                result.setdefault(step.step_number, []).append(
                    f"{row['name']} · {row['display_amount']}"
                )
    return result
