"""Deterministic cooking operations and request-scoped Strands tools."""

import re

from strands import tool

from ..guardrails import ALLERGY
from ..pipeline.rag_indexer import embed, search
from ..schemas import StructuredRecipe

SEASONINGS = re.compile(
    r"\b(salt|namak|spices?|masala|chill?i(?:es)?|mirch|pepper|cumin|jeera|turmeric|haldi|"
    r"cardamom|elaichi|cinnamon|dalchini|cloves?|saffron|kesar|nutmeg|coriander|ajwain)\b"
    r"|नमक|मिर्च|मसाला|इलायची|जीरा|हल्दी|केसर|दालचीनी|लौंग",
    re.IGNORECASE,
)


def scale_ingredients(recipe: StructuredRecipe, target_servings: int) -> dict:
    if target_servings < 1:
        raise ValueError("Choose at least one serving.")
    ingredients = []
    for ingredient in recipe.ingredients:
        row = ingredient.model_dump()
        if ingredient.estimated_quantity is not None:
            amount = round(
                ingredient.estimated_quantity * target_servings / recipe.base_servings, 2
            )
            row["estimated_quantity"] = amount
            display = f"{amount:.2f}".rstrip("0").rstrip(".")
            if ingredient.quantity_max:
                upper = round(ingredient.quantity_max * target_servings / recipe.base_servings, 2)
                row["quantity_max"] = upper
                display += f"–{upper:g}"
            row["display_amount"] = f"{display} {ingredient.unit or ''}".strip()
        if SEASONINGS.search(ingredient.name):
            row["note"] = "taste and adjust"
        ingredients.append(row)
    return {"target_servings": target_servings, "ingredients": ingredients}


# Each entry includes the change a cook will notice in the finished dish.
SUBSTITUTIONS = {
    "khoya": ("milk powder + ghee", "Less caramelized. Stir in gradually to avoid lumps."),
    "gur": ("brown sugar", "Milder molasses flavor and less earthy sweetness."),
    "ghee": ("coconut oil", "Adds a coconut aroma and loses the toasted butter flavor."),
    "milk": ("unsweetened oat milk", "Lighter texture and less dairy richness."),
    "saffron": ("cardamom", "Adds floral warmth without the golden color."),
    "cashews": ("pumpkin seeds", "Crunchier topping with a less creamy bite."),
}
ALIASES = {
    "mawa": "khoya",
    "खोया": "khoya",
    "मावा": "khoya",
    "jaggery": "gur",
    "gud": "gur",
    "गुड़": "gur",
    "गुड़": "gur",
    "घी": "ghee",
    "doodh": "milk",
    "दूध": "milk",
    "kesar": "saffron",
    "केसर": "saffron",
    "kaju": "cashews",
    "काजू": "cashews",
}


def suggest_ingredient_substitution(ingredient_name: str, constraint: str) -> dict:
    name = ingredient_name.strip().casefold()
    name = ALIASES.get(name, name)
    if ALLERGY.search(constraint) or name not in SUBSTITUTIONS:
        return {"known": False}
    constraint = constraint.casefold()
    if name == "khoya" and re.search(r"vegan|dairy|lactose|milk|ghee", constraint):
        substitute, impact = "coconut cream", "Softer texture with a coconut flavor. Reduce slowly."
    else:
        substitute, impact = SUBSTITUTIONS[name]
    if any(word in constraint for word in substitute.split() if len(word) > 3):
        return {"known": False}
    return {"known": True, "substitute": substitute, "dish_impact": impact}


def recipe_tools(aws, recipe, matrix, chunks, used: list[str], results=None):
    """Bind each tool to just this request's validated recipe and index."""

    def record(name):
        if name not in used:
            used.append(name)

    @tool
    def search_recipe_memory(query: str, top_k: int = 4) -> list[dict]:
        """Search steps, sensory cues and transcript excerpts for a cooking question."""
        record("search_recipe_memory")
        if not query.strip() or len(query) > 1000:
            return []
        vector = embed(aws.embedder, aws.settings.embed_model_id, query)
        hits = search(matrix, chunks, vector, top_k)
        if not any(i.quantity_source in ("confirmed","audio") for i in recipe.ingredients):
            return hits
        # The immutable index predates the edits. Use its ranking but fetch
        # current step text instead of exposing stale amounts or old quotes.
        steps = {s.step_number: s for s in recipe.steps}
        ids = dict.fromkeys(hit.get("step_number") for hit in hits)
        return [steps[n].model_dump(exclude_none=True) for n in ids if n in steps]

    @tool
    def get_step_details(step_number: int) -> dict:
        """Read an exact numbered recipe step with its time, evidence and timer."""
        record("get_step_details")
        if 1 <= step_number <= len(recipe.steps):
            return recipe.steps[step_number - 1].model_dump(exclude_none=True)
        return {"error": "Unknown step"}

    @tool(name="scale_ingredients")
    def scale(target_servings: int) -> dict:
        """Scale ingredient amounts to a positive number of servings."""
        record("scale_ingredients")
        result = scale_ingredients(recipe, target_servings)
        if results is not None:
            results["scale"] = result
        return result

    @tool(name="suggest_ingredient_substitution")
    def substitute(ingredient_name: str, constraint: str) -> dict:
        """Look up a cooking substitution and its impact given the reason for the swap."""
        record("suggest_ingredient_substitution")
        result = suggest_ingredient_substitution(ingredient_name, constraint)
        if results is not None:
            results["swap"] = result
        return result

    return [search_recipe_memory, get_step_details, scale, substitute]
