import json
from dataclasses import replace
from unittest.mock import Mock

import pytest
from app.api_main import ChatRequest
from app.copilot import copilot_agent as chat
from app.copilot.tools import scale_ingredients, suggest_ingredient_substitution
from app.evidence import assess
from app.guardrails import ALLERGY_NOTE, SAFETY_NOTE, PolicyBlock, screen
from app.pipeline import orchestrator as worker
from app.pipeline.cue_sampler import Transcript, Word
from app.pipeline.synthesis_agent import SynthesisError
from app.schemas import CopilotOut
from app.validation import validate_recipe
from benchmark import HALWA, score
from botocore.exceptions import ClientError


def transcript(text, t=1):
    return Transcript([Word(w, t, t + 0.2) for w in text.split()], [], ["hi-IN"])


def measured(recipe, unit="tbsp", q=2):
    draft = recipe.model_copy(deep=True)
    item = draft.ingredients[0]
    item.unit = unit
    item.estimated_quantity = q
    item.display_amount = "999 ml"
    item.original_phrase = f"{q} {unit} ghee"
    item.quantity_source = "spoken"
    item.confidence = "high"
    item.is_vague_estimate = False
    return draft


@pytest.mark.parametrize(
    "words",
    [
        "2 tbsp ghee",
        "two tablespoons of ghee",
        "घी दो बड़े चम्मच",
        "२ बड़े चम्मच घी",
        "do bade chamach ghi",
    ],
)
def test_spoken_requires_actual_transcript(recipe, manifest, words):
    r = measured(recipe)
    assert assess(r, transcript(words), manifest, [0]) == 0
    i = r.ingredients[0]
    assert (i.quantity_source, i.display_amount, i.confidence) == ("spoken", "2 tbsp", "high")


@pytest.mark.parametrize(
    "words,t,cuts",
    [
        ("2 tsp ghee", 1, [0]),
        ("2 tbsp sugar", 1, [0]),
        ("2 tbsp ghee", 7, [0]),
        ("2 tbsp ghee", 2, [0, 2]),
        ("thoda sa", 1, [0]),
        ("2–3 tbsp ghee", 1, [0]),
    ],
)
def test_unsupported_amount_withheld_everywhere(recipe, manifest, words, t, cuts):
    r = measured(recipe)
    r.steps[0].instruction = "Melt 2 tbsp ghee"
    r.vague_cue_resolutions[0].resolved_meaning = "Add two tablespoons"
    assert assess(r, transcript(words, t), manifest, cuts) > 0
    i = r.ingredients[0]
    assert i.quantity_source == "unknown" and i.confidence == "low" and i.estimated_quantity is None
    assert "2 tbsp" not in r.steps[0].instruction
    assert "two tablespoons" not in r.vague_cue_resolutions[0].resolved_meaning
    assert scale_ingredients(r, 10)["ingredients"][0]["display_amount"] == "Confirm amount"


def test_range_preserved_in_scaling(recipe, manifest):
    r = measured(recipe)
    r.ingredients[0].quantity_max = 3
    r.ingredients[0].original_phrase = "दो से तीन बड़े चम्मच घी"
    assert assess(r, transcript("दो से तीन बड़े चम्मच घी"), manifest, [0]) == 0
    assert r.ingredients[0].display_amount == "2–3 tbsp"
    assert scale_ingredients(r, 6)["ingredients"][0]["display_amount"] == "3–4.5 tbsp"


def test_visual_is_an_estimate_and_needs_nearby_evidence(recipe, manifest):
    r = measured(recipe)
    i = r.ingredients[0]
    i.frame_id = "f_1000"
    i.is_vague_estimate = True
    i.visual_evidence = "Two level spoons entering the pan"
    assess(r, transcript("थोड़ा सा"), manifest, [0])
    assert i.quantity_source == "visual" and i.confidence == "medium"
    i.frame_id = "f_15000"
    assess(r, transcript("थोड़ा सा"), manifest, [0])
    assert i.quantity_source == "unknown"


def test_wrong_existing_frame_repaired(recipe, manifest):
    recipe.vague_cue_resolutions[0].frame_id = "f_15000"
    checked = validate_recipe(recipe, manifest, 20, [])
    assert checked.vague_cue_resolutions[0].frame_id == "f_1000"


def run_review(aws, monkeypatch, manifest, outputs):
    generate = Mock(side_effect=outputs)
    monkeypatch.setattr(worker, "synthesize", generate)
    result = worker.reviewed_recipe(aws, transcript("2 tsp ghee"), manifest, None, 20, None, [0])
    return result, [c.args[0].synthesis_model_id for c in generate.call_args_list]


@pytest.mark.parametrize("failure", ["timeout", "malformed", "wrong unit", "bad timeline"])
def test_review_one_alternate(aws, recipe, manifest, monkeypatch, failure):
    aws.settings = replace(aws.settings, fallback_model_id="second")
    bad = measured(recipe)
    if failure == "timeout":
        bad = TimeoutError()
    if failure == "malformed":
        bad = SynthesisError("llm_unavailable")
    if failure == "bad timeline":
        bad.steps[1].end_sec = 33
    result, models = run_review(aws, monkeypatch, manifest, [bad, measured(recipe, "tsp")])
    assert models == ["test-nova", "second"]
    assert result.ingredients[0].display_amount == "2 tsp"


@pytest.mark.parametrize("secondary", ["test-nova", "second", None])
def test_no_extra_cost_for_supported_output(aws, recipe, manifest, monkeypatch, secondary):
    aws.settings = replace(aws.settings, fallback_model_id=secondary)
    result, models = run_review(aws, monkeypatch, manifest, [measured(recipe, "tsp")])
    assert models == ["test-nova"]
    assert result.ingredients[0].quantity_source == "spoken"


def test_failed_review_keeps_safe_primary(aws, recipe, manifest, monkeypatch):
    aws.settings = replace(aws.settings, fallback_model_id="second")
    result, models = run_review(aws, monkeypatch, manifest, [measured(recipe), TimeoutError()])
    assert len(models) == 2
    assert result.ingredients[0].quantity_source == "unknown"


def test_unsafe_recipe_cannot_trigger_fallback(aws, recipe, manifest, monkeypatch):
    aws.settings = replace(aws.settings, fallback_model_id="second")
    recipe.steps[0].instruction = "Serve raw chicken"
    with pytest.raises(PolicyBlock):
        run_review(aws, monkeypatch, manifest, [recipe])


def test_managed_screen_fails_closed(aws, recipe, manifest, monkeypatch):
    aws.settings = replace(
        aws.settings, fallback_model_id="second", guardrail_id="abc", guardrail_version="1"
    )
    aws.bedrock = Mock()
    apply = aws.bedrock.apply_guardrail
    apply.side_effect = [{"action": "NONE"}, {"action": "GUARDRAIL_INTERVENED"}]
    with pytest.raises(PolicyBlock):
        run_review(aws, monkeypatch, manifest, [measured(recipe)])
    assert [c.kwargs["source"] for c in apply.call_args_list] == ["INPUT", "OUTPUT"]
    apply.side_effect = ClientError({"Error": {"Code": "AccessDeniedException"}}, "ApplyGuardrail")
    with pytest.raises(PolicyBlock):
        screen(aws, "INPUT", "test")
    with pytest.raises(ValueError):
        replace(aws.settings, guardrail_version=None)


def test_copilot_discards_uncited_cooking_claim_and_unverified_timer(aws, recipe, manifest):
    item = {"frame_manifest": [m.model_dump() for m in manifest]}
    answer = CopilotOut(
        answer="Look for deep red.", suggested_timer={"label": "invented", "seconds": 45}
    )

    def respond():
        return chat.grounded_response(aws, item, recipe, answer, [])

    assert respond().answer == chat.ABSTAIN
    answer = CopilotOut(
        **{
            **answer.model_dump(),
            "citations": [
                dict(timestamp_sec=15, frame_id="f_15000", excerpt="color", step_number=2)
            ],
        }
    )
    assert respond().answer == "Look for deep red." and respond().suggested_timer is None
    recipe.steps[1].duration_timer_sec = 45
    assert respond().suggested_timer.label == "Roast"
    answer.answer = "Pour 4 cups of milk."
    assert respond().answer == chat.ABSTAIN
    answer.answer = "See [99:59]."
    assert respond().answer == chat.ABSTAIN


@pytest.mark.parametrize(
    "text,note",
    [
        ("I have a nut allergy. Swap cashews?", ALLERGY_NOTE),
        ("dairy-free khoya?", ALLERGY_NOTE),
        ("Can I eat raw chicken?", SAFETY_NOTE),
    ],
)
def test_sensitive_chat_stops_before_call(text, note):
    assert chat.chat(None, None, ChatRequest(message=text)).answer == note
    assert suggest_ingredient_substitution("milk", "oat allergy") == {"known": False}


def test_copilot_fallback_and_block(aws, recipe, manifest, monkeypatch):
    aws.settings = replace(aws.settings, fallback_model_id="second")
    item = {
        "recipe_id": "demo",
        "stage_started_at": "1",
        "embeddings_s3_key": "a",
        "chunks_s3_key": "b",
        "structured_recipe": recipe.model_dump(),
        "frame_manifest": [m.model_dump() for m in manifest],
    }
    monkeypatch.setattr(chat, "_memory", lambda *args: (recipe, recipe.model_dump_json(), None, []))
    request = ChatRequest(message="How does it look?")
    reply = CopilotOut(
        answer="Deep red", citations=[dict(timestamp_sec=15, frame_id="f_15000", excerpt="red")]
    )
    ask = Mock(side_effect=[TimeoutError(), reply])
    monkeypatch.setattr(chat, "ask_model", ask)
    assert chat.chat(aws, item, request).answer == "Deep red"
    assert [c.args[1] for c in ask.call_args_list] == ["test-chat", "second"]
    ask.side_effect = [CopilotOut(answer="Eat raw chicken")]
    assert chat.chat(aws, item, request).answer == SAFETY_NOTE
    assert ask.call_count == 3


def test_benchmark_penalizes_wrong_units_missing_and_duplicates():
    gold = json.loads(HALWA.read_text())
    predicted = {
        "ingredients": [
            {
                "name": r["name"],
                "estimated_quantity": r["quantity"],
                "quantity_max": r.get("max"),
                "unit": r["unit"],
                "confidence": "high",
                "timestamp_sec": r["time"],
            }
            for r in gold["ingredients"]
        ],
        "vague_cue_resolutions": [
            {"cue_type": c["type"], "timestamp_sec": c["time"]} for c in gold["cues"]
        ],
    }
    assert score(gold, predicted)["exact_quantities"] == 1
    predicted["ingredients"][3]["unit"] = "tsp"
    predicted["ingredients"][-1] = predicted["ingredients"][0]
    predicted["vague_cue_resolutions"][0]["timestamp_sec"] = 65
    scores = score(gold, {"structured_recipe": predicted})
    assert scores["exact_quantities"] == 0.6667
    assert scores["quantity_by_confidence"]["high"]["correct"] == 4
    assert scores["missing_ingredients"] == ["almond"]
    assert scores["extra_or_duplicate"] == ["carrot"]
    assert scores["cue_recall"] == 0.8571


@pytest.mark.parametrize("second,expected", [(2, "visual"), (3, "unknown")])
def test_independent_visual_review(aws, recipe, manifest, monkeypatch, second, expected):
    aws.settings = replace(aws.settings, fallback_model_id="review")
    drafts = [measured(recipe, q=q) for q in (2, second)]
    for draft in drafts:
        i = draft.ingredients[0]
        i.is_vague_estimate = True
        i.frame_id = "f_1000"
        i.visual_evidence = "Spoon over pan"
        draft.steps[0].instruction = f"Melt {i.estimated_quantity} tbsp ghee"
    generate = Mock(side_effect=drafts)
    monkeypatch.setattr(worker, "synthesize", generate)
    checked = worker.reviewed_recipe(
        aws, transcript("a little ghee"), manifest, None, 20, None, [0]
    )
    assert generate.call_count == 2
    assert checked.ingredients[0].quantity_source == expected
    if expected == "unknown":
        assert checked.ingredients[0].estimated_quantity is None
        assert "confirm amount" in checked.steps[0].instruction


def test_guardrail_block_cannot_be_retried_as_json_or_rerouted(aws, recipe, monkeypatch, tmp_path):
    from app.pipeline import synthesis_agent

    aws.settings = replace(aws.settings, fallback_model_id="second")
    agent = Mock()
    agent.return_value.stop_reason = "guardrail_intervened"
    monkeypatch.setattr(synthesis_agent, "Agent", lambda **params: agent)
    with pytest.raises(PolicyBlock):
        worker.reviewed_recipe(aws, transcript("ghee"), [], tmp_path, 20, None, [0])
    agent.assert_called_once()


def test_unrelated_approved_quantity_is_not_reused(recipe, manifest):
    r = measured(recipe)
    r.steps[0].instruction = "Melt 2 tbsp ghee, add 2 tbsp salt"
    assess(r, transcript("two tablespoons of ghee"), manifest, [0])
    assert r.steps[0].instruction == "Melt 2 tbsp ghee, add [confirm amount] salt"


def test_guardrail_runtime_request_shape(aws):
    from botocore.stub import Stubber

    aws.settings = replace(aws.settings, guardrail_id="abc123", guardrail_version="1")
    with Stubber(aws.bedrock) as stub:
        stub.add_response(
            "apply_guardrail",
            {
                "action": "NONE",
                "outputs": [],
                "assessments": [],
                "usage": {
                    "topicPolicyUnits": 0,
                    "contentPolicyUnits": 1,
                    "wordPolicyUnits": 0,
                    "sensitiveInformationPolicyUnits": 0,
                    "sensitiveInformationPolicyFreeUnits": 0,
                    "contextualGroundingPolicyUnits": 0,
                },
            },
            {
                "source": "INPUT",
                "content": [{"text": {"text": "Question"}}],
                "guardrailIdentifier": "abc123",
                "guardrailVersion": "1",
            },
        )
        screen(aws, "INPUT", "Question")
        stub.assert_no_pending_responses()


def test_uncertain_fallback_does_not_improve_by_omitting_ingredients(
    aws, recipe, manifest, monkeypatch
):
    aws.settings = replace(aws.settings, fallback_model_id="review")
    missing = recipe.model_copy(deep=True)
    missing.ingredients.clear()
    result, models = run_review(aws, monkeypatch, manifest, [measured(recipe), missing])
    assert len(models) == 2
    assert result.ingredients[0].quantity_source == "unknown"


def test_secondary_format_failure_is_bounded(aws, monkeypatch, tmp_path):
    from app.pipeline import synthesis_agent

    agent = Mock()
    agent.return_value.structured_output = None
    monkeypatch.setattr(synthesis_agent, "Agent", lambda **params: agent)
    with pytest.raises(SynthesisError):
        synthesis_agent.synthesize(
            aws.settings, transcript("ghee"), [], tmp_path, 20, None, secondary=True
        )
    agent.assert_called_once()


def test_tool_results_take_precedence_over_free_form_amounts(aws, recipe, monkeypatch):
    item = {
        "recipe_id": "demo",
        "stage_started_at": "1",
        "embeddings_s3_key": "a",
        "chunks_s3_key": "b",
        "structured_recipe": recipe.model_dump(),
    }
    monkeypatch.setattr(chat, "_memory", lambda *args: (recipe, recipe.model_dump_json(), None, []))

    def model(*args):
        used, results = args[-3:-1]
        used.append("scale_ingredients")
        results["scale"] = scale_ingredients(recipe, 6)
        return CopilotOut(answer="Add 900 cups of ghee.")

    monkeypatch.setattr(chat, "ask_model", model)
    response = chat.chat(aws, item, ChatRequest(message="Scale to six"))
    assert "6 servings" in response.answer and "900" not in response.answer
    assert response.tools_used == ["scale_ingredients"]


def test_allergy_context_from_prior_turn(aws):
    request = ChatRequest(
        message="What about khoya?",
        chat_history=[dict(role="user", content="I have a milk allergy")],
    )
    assert chat.chat(aws, None, request).answer == ALLERGY_NOTE
