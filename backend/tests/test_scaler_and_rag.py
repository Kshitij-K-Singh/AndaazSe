from unittest.mock import Mock

import numpy as np
import pytest

from app.copilot import copilot_agent
from app.copilot.tools import recipe_tools, scale_ingredients, suggest_ingredient_substitution
from app.schemas import CopilotOut


def test_fixed_retrieval_and_tool_log(recipe, monkeypatch):
    used = []
    matrix = np.array([[1, 0], [0, 1]], dtype=np.float32)
    chunks = [{"start_sec": 1, "raw_quote": "ghee"}, {"start_sec": 15, "raw_quote": "laal"}]
    monkeypatch.setattr("app.copilot.tools.embed", lambda *args: np.array([0, 1]))
    memory, step, scale, swap = recipe_tools(Mock(), recipe, matrix, chunks, used)
    assert memory("what color?", 1) == [chunks[1]]
    assert step(1)["instruction"] == "Heat the ghee"
    assert "error" in step(0)
    assert scale(6) == scale_ingredients(recipe, 6)
    assert swap("mawa", "out of stock")["substitute"] == "milk powder + ghee"
    assert used == [
        "search_recipe_memory",
        "get_step_details",
        "scale_ingredients",
        "suggest_ingredient_substitution",
    ]


@pytest.mark.parametrize("name", ["salt", "chilli flakes", "Garam masala", "इलायची", "spices"])
def test_scale_preserves_evidence_and_notes(recipe, name):
    item = recipe.ingredients[0]
    item.name = name
    item.estimated_quantity = 1.25
    item.unit = "tsp"
    row = scale_ingredients(recipe, 6)["ingredients"][0]
    assert row["estimated_quantity"] == 1.88
    assert row["display_amount"] == "1.88 tsp"
    assert row["note"] == "taste and adjust"
    assert item.estimated_quantity == 1.25 and row["original_phrase"] == "thoda sa"


def test_substitutions():
    assert suggest_ingredient_substitution("Gur", "unavailable")["substitute"] == "brown sugar"
    assert suggest_ingredient_substitution("khoya", "vegan")["substitute"] == "coconut cream"
    assert suggest_ingredient_substitution("unlisted", "") == {"known": False}


def test_server_verifies_citation_pairs_and_sets_urls(recipe, manifest):
    aws = Mock()
    aws.signed_get.return_value = "server-url"
    item = {"frame_manifest": [f.model_dump() for f in manifest]}
    cite = dict(
        timestamp_sec=15, step_number=2, frame_id="f_15000", excerpt="Deep red", frame_url="fake"
    )
    output = CopilotOut(
        answer="Look for deep red.",
        tools_used=["fabricated"],
        citations=[
            cite,
            dict(cite, timestamp_sec=16),
            dict(cite, frame_id="f_1000"),
            dict(cite, frame_id="fake"),
            dict(cite, step_number=1),
            dict(cite, step_number=88),
        ],
    )
    result = copilot_agent.grounded_response(aws, item, recipe, output, ["get_step_details"])
    assert result.tools_used == ["get_step_details"]
    assert len(result.citations) == 1 and result.citations[0].frame_url == "server-url"
    aws.signed_get.assert_called_once_with(manifest[-1].s3_key)
