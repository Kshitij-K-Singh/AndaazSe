import json
from dataclasses import replace
from unittest.mock import Mock

import pytest
from app.evidence import Amount, assess, spoken_amounts
from app.guardrails import PolicyBlock
from app.pipeline import audio_review
from app.pipeline.cue_sampler import Transcript, Word
from benchmark import HALWA, speech_score


def words(text):
    return Transcript([Word(w, 1, 1.1) for w in text.split()], [], ["hi-IN"])


def test_halva_baseline():
    samples = json.loads(HALWA.with_name("halwa_speech.json").read_text())["samples"]
    result = speech_score(json.loads(HALWA.read_text()), samples)
    assert result == dict(
        exact=["carrot", "sugar", "cashew", "almond"], withheld=["milk", "ghee"], incorrect=[]
    )


@pytest.mark.parametrize(
    "ingredient,phrase,value,unit",
    [
        ("sugar", "चीनी मैंने लिया है 200g", 200, "g"),
        ("sugar", "मैंने यहाँ 200 ग्राम चीनी ली है", 200, "g"),
        ("sugar", "cheeni maine li hai do sau gram", 200, "g"),
        ("milk", "दूध मैंने लिया है एक ग्लास यानी 300 एमएल", 300, "ml"),
        ("milk", "दूध मैंने लिया है एक ग्लास", 1, "glass"),
        ("milk", "पौना लीटर दूध", 0.75, "l"),
        ("flour", "सवा किलो आटा", 1.25, "kg"),
        ("rice", "सवा दो किलो चावल", 2.25, "kg"),
        ("rice", "साढ़े तीन किलो चावल", 3.5, "kg"),
        ("sugar", "2 tbsp ghee 200 g sugar", 200, "g"),
        ("rice", "ढाई कटोरी चावल", 2.5, "bowl"),
        ("rice", "आधा कप चावल", 0.5, "cup"),
        ("carrot", "डेढ़ किलो गाजर", 1.5, "kg"),
        ("sugar", "एक पाव चीनी", 250, "g"),
        ("cashew", "एक मुट्ठी काजू", 1, "handful"),
        ("ghee", "ghi maine liya hai 2 bade chamach", 2, "tbsp"),
    ],
)
def test_measurements(ingredient, phrase, value, unit):
    assert spoken_amounts(ingredient, phrase) == {Amount(value, None, unit)}


@pytest.mark.parametrize(
    "phrase",
    [
        "चीनी मैंने लिया है 200g नहीं",
        "चीनी मैंने लिया है 200g बादाम",
        "चीनी और 200g बादाम",
        "चीनी मैंने ली है थोड़ी सी",
        "चीनी मैंने ली है 2 चम्मच",
    ],
)
def test_unreliable_word_order(phrase):
    assert not spoken_amounts("sugar", phrase)


@pytest.mark.parametrize(
    "ingredient,phrase,expected",
    [
        ("Water", "तीन कप चीनी है तो पानी हमें दो कप इस्तेमाल करना है", Amount(2, None, "cup")),
        ("Cardamom", "2 से 3 कटी हुई इलायची और थोड़ा सा केसर", Amount(2, 3, "piece")),
        ("Khoya", "250 ग्राम खोया ले लेंगे खोया में हम डाल देंगे 100g पनीर", Amount(250, None, "g")),
        ("Paneer", "250 ग्राम खोया ले लेंगे खोया में हम डाल देंगे 100g पनीर", Amount(100, None, "g")),
        ("All Purpose Flour", "पहले दो चम्मच मैदा कुल एक चौथाई कप मैदे का इस्तेमाल", Amount(0.25, None, "cup")),
        ("Maida", "तीन चौथाई कप मैदा", Amount(0.75, None, "cup")),
        ("Baking Powder", "एक तिहाई छोटी चम्मच ही बेकिंग पाउडर डाला है", Amount(1 / 3, None, "tsp")),
    ],
)
def test_explicit_amount_recovers_missing_draft_quantity(recipe, manifest, ingredient, phrase, expected):
    row = recipe.ingredients[0]
    row.name = ingredient
    assert row.estimated_quantity is None
    assess(recipe, words(phrase), manifest, [0])
    assert Amount(row.estimated_quantity, row.quantity_max, row.unit) == expected
    assert row.quantity_source == "spoken"


@pytest.mark.parametrize(
    "ingredient,phrase",
    [
        ("Saffron", "2 से 3 कटी हुई इलायची और थोड़ा सा केसर"),
        ("Cardamom Powder", "2 से 3 कटी हुई इलायची और इलाइची का पाउडर"),
        ("Cardamom Powder", "2 इलायची का पाउडर"),
        ("Cardamom", "एक छोटी चम्मच इलायची का पाउडर"),
        ("Cardamom", "2 कटी हुई इलायची नहीं"),
        ("Baking Powder", "चुटकी भर बेकिंग सोदा"),
        ("Water", "पानी हमें दो कप पानी हमें तीन कप"),
    ],
)
def test_missing_draft_quantity_stays_unknown_with_no_unique_match(recipe, manifest, ingredient, phrase):
    row = recipe.ingredients[0]
    row.name = ingredient
    assess(recipe, words(phrase), manifest, [0])
    assert row.quantity_source == "unknown"
    assert row.estimated_quantity is None


def test_unspecified_spoon_count_is_not_a_unit(recipe, manifest):
    i = recipe.ingredients[0]
    i.unit = "tbsp"
    i.estimated_quantity = 2
    i.quantity_max = 3
    i.confidence = "medium"
    i.frame_id = "f_1000"
    i.visual_evidence = "Three spoons"
    assess(recipe, words("घी मैंने लिया है 2 से 3 चम्मच गाजर का हलवा बनाने में"), manifest, [0])
    assert (i.spoon_count, i.spoon_max) == (2, 3)
    assert i.quantity_source == "unknown" and i.estimated_quantity is None
    assert i.unit is None


def test_to_taste(recipe, manifest):
    i = recipe.ingredients[0]
    i.name = "Salt"
    assess(recipe, words("नमक स्वादानुसार"), manifest, [0])
    assert i.display_amount == "To taste" and i.estimated_quantity is None


@pytest.fixture
def audio(aws, recipe, manifest, monkeypatch):
    aws.settings = replace(aws.settings, llm_provider="gemini")
    i = recipe.ingredients[0]
    i.name = "milk"
    recipe.steps[0].instruction = "Add [confirm amount] of milk."
    speech = words("दूध मैंने लिया है एक ग्लास यानी 300 मूल")
    assess(recipe, speech, manifest, [0])
    extract = Mock(return_value=b"audio")
    listen = Mock(return_value="दूध मैंने लिया है 300 एमएल")
    monkeypatch.setattr(audio_review, "excerpt", extract)
    monkeypatch.setattr(audio_review, "listen", listen)

    def review(opt=True, transcript=speech):
        audio_review.review_audio(
            aws,
            dict(audio_review=opt, clip_start_seconds=[0, 0.5, 3]),
            recipe,
            transcript,
            "clip",
            30,
        )

    return review, extract, listen


def test_opt_in_and_clip_boundary(audio, recipe):
    review, extract, listen = audio
    review(False)
    extract.assert_not_called()
    review()
    extract.assert_called_once_with("clip", 0.5, 3)
    assert recipe.ingredients[0].quantity_source == "audio"
    assert recipe.ingredients[0].confidence == "medium"
    assert recipe.steps[0].instruction == "Add 300 ml of milk."


@pytest.mark.parametrize(
    "response", ["दूध 350 ml", "चीनी 300 g", "दूध 300 ml नहीं", "", TimeoutError()]
)
def test_audio_does_not_override_missing_evidence(audio, recipe, response):
    review, _, listen = audio
    if isinstance(response, Exception):
        listen.side_effect = response
    else:
        listen.return_value = response
    review()
    assert recipe.ingredients[0].quantity_source == "unknown"


def test_audio_cannot_borrow_number_or_override_block(audio):
    review, extract, listen = audio
    review(transcript=words("दूध थोड़ा सा चीनी 300 ग्राम"))
    extract.assert_not_called()
    listen.side_effect = PolicyBlock()
    with pytest.raises(PolicyBlock):
        review()


def test_audio_budget(audio, recipe):
    review, _, listen = audio
    recipe.ingredients = [recipe.ingredients[0].model_copy() for _ in range(6)]
    review()
    assert listen.call_count == 3


def test_audio_sdk_uses_wav_with_no_hint_or_video():
    import httpx
    from types import SimpleNamespace
    from google.genai import Client, types

    def handler(request):
        payload = json.loads(request.content)
        prompt, audio = payload["contents"][0]["parts"]
        assert "milk" not in prompt["text"] and "300" not in prompt["text"]
        blob = types.Blob.model_validate(audio["inlineData"])
        assert blob.mime_type == "audio/wav" and blob.data == b"audio"
        return httpx.Response(
            200,
            json={
                "candidates": [
                    {
                        "finishReason": "STOP",
                        "content": {"role": "model", "parts": [{"text": "दूध 300 ml"}]},
                    }
                ]
            },
        )

    options = types.HttpOptions(client_args={"transport": httpx.MockTransport(handler)})
    with Client(api_key="test-key", http_options=options) as client:
        aws = SimpleNamespace(
            gemini=client, settings=SimpleNamespace(synthesis_model_id="gemini-test")
        )
        assert audio_review.listen(aws, b"audio") == "दूध 300 ml"


@pytest.mark.parametrize(
    "phrase,unit",
    [
        ("घी एक छोटा चम्मच", "tsp"),
        ("घी एक बड़ा चम्मच", "tbsp"),
        ("ghee 1 chota chammach", "tsp"),
        ("1 chhota chamach ghee", "tsp"),
        ("ghee ek bada chammach", "tbsp"),
        ("ghee 1 bade chamach", "tbsp"),
    ],
)
def test_explicit_spoon_sizes(phrase, unit):
    assert spoken_amounts("ghee", phrase) == {Amount(1, None, unit)}


@pytest.mark.parametrize(
    "speech", ["दूध मैंने लिया है एक ग्लास यानी 300 मूल", "we will take milk 300 mool", "300 mool of milk"]
)
def test_unit_hint_requires_confirmation(recipe, manifest, speech):
    from app.copilot.tools import scale_ingredients
    from app.quantities import Correction, corrected

    i = recipe.ingredients[0]
    i.name = "Milk"
    i.estimated_quantity = 300
    i.unit = "ml"
    i.visual_evidence = "Glass of milk"
    i.frame_id = "f_1000"
    i.confidence = "medium"
    assess(recipe, words(speech), manifest, [0])
    assert i.suggested_ml == 300 and i.estimated_quantity is None
    assert i.quantity_source == "unknown"
    assert scale_ingredients(recipe, 6)["ingredients"][0]["display_amount"] == "Confirm amount"
    fixed = corrected(recipe, [Correction(index=0, quantity=300, unit="ml")])
    assert fixed.ingredients[0].suggested_ml is None
    assert scale_ingredients(fixed, 6)["ingredients"][0]["display_amount"] == "450 ml"


@pytest.mark.parametrize(
    "speech",
    [
        "चीनी 300 मूल",
        "milk and sugar 300 mool",
        "milk 300 mool nahi",
        "milk 200 ml milk 300 mool",
        "milk 300 mool milk 500 mool",
    ],
)
def test_no_unsupported_ml_hints(speech):
    from app.evidence import millilitre_hint

    assert millilitre_hint("milk", speech) is None
