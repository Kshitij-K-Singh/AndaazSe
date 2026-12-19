from unittest.mock import Mock

import pytest
from moto import mock_aws

from app import worker_main
from app.aws_clients import AwsClients
from app.config import Settings
from app.schemas import FrameManifestEntry, StructuredRecipe


@pytest.fixture
def aws(monkeypatch):
    with mock_aws():
        settings = Settings(
            "ap-south-1",
            "local-media",
            "local-table",
            "test-nova",
            "test-titan",
            "demo",
            copilot_model_id="test-chat",
            worker_name="test-worker",
        )
        api = AwsClients(settings)
        api.s3.create_bucket(
            Bucket=api.bucket, CreateBucketConfiguration={"LocationConstraint": settings.region}
        )
        api.session.resource("dynamodb").create_table(
            TableName=settings.table,
            BillingMode="PAY_PER_REQUEST",
            KeySchema=[
                {"AttributeName": "PK", "KeyType": "HASH"},
                {"AttributeName": "SK", "KeyType": "RANGE"},
            ],
            AttributeDefinitions=[{"AttributeName": k, "AttributeType": "S"} for k in ("PK", "SK")],
        )
        api.transcribe = Mock()
        api.transcribe.meta.region_name = settings.region
        monkeypatch.setattr(worker_main, "clients", lambda: api)
        yield api


@pytest.fixture
def manifest():
    return [
        FrameManifestEntry(
            frame_id=f"f_{t * 1000}", timestamp_sec=t, s3_key=f"frames/rec_test/f_{t * 1000}.jpg"
        )
        for t in (1, 5, 15)
    ]


@pytest.fixture
def recipe():
    return StructuredRecipe(
        dish_name="Gajar ka halwa",
        winter_context="Winter carrots",
        total_estimated_minutes=30,
        languages_detected=["wrong"],
        ingredients=[
            dict(
                name="Ghee",
                original_phrase="thoda sa",
                display_amount="a little",
                is_vague_estimate=True,
                confidence="low",
                timestamp_sec=1,
            )
        ],
        vague_cue_resolutions=[
            dict(
                spoken_cue="thoda sa",
                cue_type="quantity",
                resolved_meaning="a little",
                visual_observation="A small spoonful",
                confidence="medium",
                timestamp_sec=1,
                frame_id="f_1000",
            )
        ],
        steps=[
            dict(
                step_number=1,
                title="Heat",
                instruction="Heat the ghee",
                start_sec=0,
                end_sec=10,
                primary_frame_id="f_1000",
            ),
            dict(
                step_number=2,
                title="Roast",
                instruction="Roast the carrots",
                start_sec=12,
                end_sec=20,
                primary_frame_id="f_15000",
                sensory_checkpoint=dict(
                    checkpoint_name="Color",
                    visual_cue="Deep red",
                    heat_level="low",
                    timestamp_sec=15,
                    frame_id="f_15000",
                ),
            ),
        ],
    )
