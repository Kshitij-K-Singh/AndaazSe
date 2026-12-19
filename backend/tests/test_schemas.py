import pytest
from pydantic import ValidationError

from app.schemas import (
    CitationOut,
    CopilotOut,
    CopilotResponse,
    IngredientItem,
    RagCitation,
    RecipeStep,
    StructuredRecipe,
    SuggestedTimer,
)


def test_code_supplies_frame_urls_and_tool_names():
    model_output = CopilotOut(
        answer="Look for a deep red color.",
        citations=[dict(timestamp_sec=8, excerpt="laal", frame_id="f_8000", frame_url="fake")],
        tools_used=["fake"],
    )
    assert "tools_used" not in model_output.model_dump()
    assert "frame_url" not in model_output.citations[0].model_dump()
    response = CopilotResponse(
        answer=model_output.answer,
        citations=[RagCitation(**model_output.citations[0].model_dump(), frame_url="signed")],
        tools_used=["get_step_details"],
    )
    assert response.citations[0].frame_url == "signed"
    assert response.tools_used == ["get_step_details"]


@pytest.mark.parametrize("seconds", [0, 7201])
def test_invalid_timer(seconds):
    with pytest.raises(ValidationError):
        SuggestedTimer(label="Simmer", seconds=seconds)


def test_recipe_defaults_and_round_trip():
    recipe = StructuredRecipe(
        dish_name="Kadha",
        winter_context="Warm drink",
        total_estimated_minutes=10,
        ingredients=[],
        vague_cue_resolutions=[],
        steps=[
            RecipeStep(
                step_number=1,
                title="Boil",
                instruction="Boil the water",
                start_sec=0,
                end_sec=10,
            )
        ],
    )
    assert recipe.base_servings == 4
    assert recipe.steps[0].key_ingredients == []
    assert StructuredRecipe.model_validate_json(recipe.model_dump_json()) == recipe


def test_ingredient_requires_valid_confidence():
    with pytest.raises(ValidationError, match="confidence"):
        IngredientItem(
            name="Ghee",
            original_phrase="thoda",
            display_amount="a little",
            is_vague_estimate=True,
            confidence="guess",
            timestamp_sec=1,
        )


def test_citation_cannot_precede_video():
    with pytest.raises(ValidationError, match="timestamp_sec"):
        CitationOut(timestamp_sec=-1, excerpt="pinch")
