import pytest

from app.validation import validate_recipe


def test_valid_recipe_overwrites_languages_and_preserves_optional_fields(recipe, manifest):
    checked = validate_recipe(recipe, manifest, 20, ["hi-IN"])
    assert checked.languages_detected == ["hi-IN"]
    assert checked.ingredients[0].frame_id is None
    assert checked.steps[1].end_sec == 20
    assert recipe.languages_detected == ["wrong"]


def test_repair_nearest_frames_including_boundary_and_warn(recipe, manifest, caplog):
    recipe.ingredients[0].frame_id = "missing"
    recipe.ingredients[0].timestamp_sec = 4
    recipe.vague_cue_resolutions[0].frame_id = "missing"
    recipe.vague_cue_resolutions[0].timestamp_sec = 8
    recipe.steps[0].primary_frame_id = "fake"
    recipe.steps[1].primary_frame_id = None
    recipe.steps[1].sensory_checkpoint.frame_id = "fake"
    checked = validate_recipe(recipe, manifest, 20, ["en-IN"])
    assert checked.ingredients[0].frame_id == "f_5000"
    assert checked.vague_cue_resolutions[0].frame_id == "f_5000"
    assert checked.steps[0].primary_frame_id == "f_1000"
    assert checked.steps[1].primary_frame_id == "f_15000"
    assert checked.steps[1].sensory_checkpoint.frame_id == "f_15000"
    assert "5 of 5" in caplog.text
    assert recipe.steps[0].primary_frame_id == "fake"


def test_exactly_twenty_percent_repaired_does_not_warn(recipe, manifest, caplog):
    recipe.steps[0].primary_frame_id = None
    checked = validate_recipe(recipe, manifest, 20, [])
    assert checked.steps[0].primary_frame_id == "f_1000"
    assert not caplog.records


def test_reject_frame_outside_snap_window(recipe, manifest):
    checkpoint = recipe.steps[1].sensory_checkpoint
    checkpoint.frame_id = "fake"
    checkpoint.timestamp_sec = 18.01
    with pytest.raises(ValueError, match="No matching frame"):
        validate_recipe(recipe, manifest, 20, [])


def test_omit_unlinked_visuals_keeps_speech_and_requires_step_frames(recipe, manifest):
    row = recipe.ingredients[0]
    row.timestamp_sec = 10
    row.frame_id = "f_1000"
    row.visual_evidence = "A spoon"
    recipe.vague_cue_resolutions[0].timestamp_sec = 10
    recipe.steps[1].sensory_checkpoint.timestamp_sec = 10
    checked = validate_recipe(recipe, manifest, 20, [], omit_unlinked_visuals=True)
    ingredient = checked.ingredients[0]
    assert ingredient.original_phrase == row.original_phrase
    assert ingredient.timestamp_sec == 10 and ingredient.frame_id is None
    assert ingredient.confidence == "low" and ingredient.visual_evidence is None
    assert not checked.vague_cue_resolutions
    assert checked.steps[1].sensory_checkpoint is None
    assert recipe.steps[1].sensory_checkpoint is not None
    recipe.steps[1].start_sec, recipe.steps[1].end_sec = 9, 11
    with pytest.raises(ValueError, match="No matching frame"):
        validate_recipe(recipe, manifest, 20, [], omit_unlinked_visuals=True)


@pytest.mark.parametrize("field", ["ingredient", "cue", "checkpoint", "frame", "start", "end"])
def test_reject_out_of_range_time(recipe, manifest, field):
    if field == "start":
        recipe.steps[0].start_sec = -1
    elif field == "end":
        recipe.steps[1].end_sec = 21
    else:
        item = {
            "ingredient": recipe.ingredients[0],
            "cue": recipe.vague_cue_resolutions[0],
            "checkpoint": recipe.steps[1].sensory_checkpoint,
            "frame": manifest[0],
        }[field]
        item.timestamp_sec = 20.01
    with pytest.raises(ValueError, match="outside"):
        validate_recipe(recipe, manifest, 20, [])


@pytest.mark.parametrize("number", [1, 3])
def test_reject_noncontiguous_steps(recipe, manifest, number):
    recipe.steps[1].step_number = number
    with pytest.raises(ValueError, match="contiguous"):
        validate_recipe(recipe, manifest, 20, [])


@pytest.mark.parametrize("end", [11, 12])
def test_reject_empty_or_reversed_interval(recipe, manifest, end):
    recipe.steps[1].end_sec = end
    with pytest.raises(ValueError, match="end after"):
        validate_recipe(recipe, manifest, 20, [])


def test_reject_unordered_steps(recipe, manifest):
    recipe.steps[0].start_sec = 5
    recipe.steps[1].start_sec = 4
    with pytest.raises(ValueError, match="ordered"):
        validate_recipe(recipe, manifest, 20, [])


def test_reject_empty_manifest(recipe):
    with pytest.raises(ValueError, match="Empty frame manifest"):
        validate_recipe(recipe, [], 20, [])


def test_reject_duplicate_frame_ids(recipe, manifest):
    manifest[1].frame_id = manifest[0].frame_id
    with pytest.raises(ValueError, match="Duplicate frame ID"):
        validate_recipe(recipe, manifest, 20, [])


def test_reject_empty_steps(recipe, manifest):
    recipe.steps.clear()
    with pytest.raises(ValueError, match="no steps"):
        validate_recipe(recipe, manifest, 20, [])
