"""HTTP API for uploading, viewing and cooking a recipe."""

from threading import local
from typing import Annotated, Literal
from uuid import UUID

from fastapi import Depends, FastAPI, Header, HTTPException
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from mangum import Mangum
from pydantic import BaseModel, ConfigDict, Field, model_validator
from starlette.exceptions import HTTPException as StarletteHTTPException

from . import quotas
from .aws_clients import MAX_BYTES, AwsClients
from .config import Settings
from .copilot import copilot_agent
from .copilot.guided import guided_reply
from .copilot.tools import scale_ingredients
from .pipeline.media import MAX_CLIPS
from .quantities import Correction, corrected, step_amounts
from .schemas import CopilotResponse, StructuredRecipe


class Input(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True, allow_inf_nan=False)


class Clip(Input):
    filename: str = Field(min_length=1)
    content_type: Literal["video/mp4", "video/webm"]
    file_size_bytes: int = Field(strict=True, ge=1, le=MAX_BYTES)


class Upload(Clip):
    dish_hint: str | None = None
    audio_review: bool = Field(default=False, strict=True)


class Batch(Input):
    clips: list[Clip] = Field(min_length=1, max_length=MAX_CLIPS)
    dish_hint: str | None = None
    audio_review: bool = Field(default=False, strict=True)

    @model_validator(mode="after")
    def check_size(self):
        if sum(c.file_size_bytes for c in self.clips) > MAX_BYTES:
            raise ValueError("The videos must total 100 MB or less.")
        return self


class Turn(Input):
    role: Literal["user", "assistant"]
    content: str = Field(min_length=1, max_length=2000)


class WithCorrections(Input):
    corrections: list[Correction] = Field(default_factory=list, max_length=100)
    revision: str | None = Field(default=None, max_length=64)


class ChatRequest(WithCorrections):
    message: str = Field(min_length=1, max_length=1000)
    chat_history: list[Turn] = Field(default_factory=list, max_length=6)
    current_step_number: int | None = Field(default=None, ge=1, strict=True)
    current_video_sec: float | None = Field(default=None, ge=0)


class ScaleRequest(WithCorrections):
    target_servings: int = Field(ge=1, strict=True)


app = FastAPI(docs_url=None, redoc_url=None, openapi_url=None)
_local = local()


def clients():
    # Boto3 DynamoDB resource objects must stay local to one request thread.
    if not hasattr(_local, "aws"):
        _local.aws = AwsClients(Settings.from_env())
    return _local.aws


AWS = Annotated[AwsClients, Depends(clients)]
Session = Annotated[UUID, Header(alias="X-Session-Id")]


def error(status, code, message):
    return JSONResponse(status_code=status, content={"error": code, "message": message})


@app.exception_handler(RequestValidationError)
async def validation_error(request, exc):
    if any(err["loc"][:1] == ("header",) for err in exc.errors()):
        return error(422, "invalid_session", "Send X-Session-Id as a UUID.")
    if request.url.path == "/recipes/upload-url":
        return error(
            422,
            "invalid_upload",
            f"Choose 1 to {MAX_CLIPS} MP4 or WebM files totaling up to 100 MB.",
        )
    if request.url.path.endswith("/chat"):
        return error(
            422,
            "invalid_chat",
            "Send a message up to 1,000 characters and at most six prior turns "
            "of up to 2,000 characters each.",
        )
    return error(422, "invalid_request", "Please check the request fields and try again.")


@app.exception_handler(StarletteHTTPException)
async def http_error(request, exc):
    codes = {400: "upload_failed", 404: "not_found", 405: "method_not_allowed", 409: "not_ready"}
    return error(exc.status_code, codes.get(exc.status_code, "request_failed"), exc.detail)


@app.exception_handler(quotas.QuotaExceeded)
async def quota_error(request, exc):
    return error(429, "quota_exceeded", str(exc))


@app.exception_handler(Exception)
async def unavailable(request, exc):
    return error(
        503, "service_unavailable", "The service is temporarily unavailable. Please retry."
    )


def owned(aws, rid, session, *, ready=False):
    if rid == "demo":
        rid = aws.settings.demo_recipe_id
    item = aws.get_recipe(rid)
    if not item or (rid != aws.settings.demo_recipe_id and item.get("session_id") != str(session)):
        raise HTTPException(404, "Recipe not found.")
    if ready and item["status"] != "READY":
        raise HTTPException(409, "This recipe isn't ready yet.")
    return item


def public_recipe(aws, item):
    ready = item["status"] == "READY"
    video = item.get("video_playback_key") or item.get("video_s3_key")
    return {
        "recipe_id": item["recipe_id"],
        "status": item["status"],
        "demo_credit": item.get("demo_credit"),
        "guided_demo": item.get("guided_demo", False),
        "status_detail": item.get("status_detail"),
        "stage_started_at": item["stage_started_at"],
        "video_playback_url": aws.signed_get(video) if ready and video else None,
        "clip_start_seconds": item.get("clip_start_seconds", []),
        "frame_urls_map": {
            f["frame_id"]: aws.signed_get(f["s3_key"]) for f in item.get("frame_manifest", [])
        }
        if ready
        else {},
        "structured_recipe": item.get("structured_recipe") if ready else None,
        "error_message": item.get("error_message"),
    }


@app.get("/health")
def health(aws: AWS):
    settings = aws.settings
    return {
        "status": "ok",
        "region": settings.region,
        "bedrock_model": settings.copilot_model_id,
        **({"audio_review": True} if settings.llm_provider == "gemini" else {}),
        "transcribe_ready": aws.transcribe.meta.region_name == settings.region,
        "demo_recipe_id": settings.demo_recipe_id,
    }


@app.post("/recipes/upload-url")
def upload(body: Upload | Batch, session: Session, aws: AWS):
    owner = str(session)
    if body.audio_review and aws.settings.llm_provider != "gemini":
        raise HTTPException(422, "Audio review is unavailable. Turn it off and retry.")
    quotas.consume(aws.table, owner, "uploads")
    if isinstance(body, Batch):
        return aws.create_batch_upload(
            owner,
            [clip.model_dump() for clip in body.clips],
            body.dish_hint,
            audio_review=body.audio_review,
        )
    return aws.create_upload(
        owner,
        body.content_type,
        body.file_size_bytes,
        body.dish_hint,
        audio_review=body.audio_review,
    )


@app.post("/recipes/{rid}/process", status_code=202)
def process(rid: str, session: Session, aws: AWS):
    if rid in ("demo", aws.settings.demo_recipe_id):
        raise HTTPException(409, "The demo is read-only.")
    try:
        result = aws.start_processing(rid, str(session))
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc
    if result is None:
        item = owned(aws, rid, session)
        if item["status"] in ("FAILED", "READY", "UPLOADING"):
            raise HTTPException(409, "This recipe cannot be processed again.")
        return {"recipe_id": rid, "status": item["status"]}
    return result


@app.get("/recipes/demo")
def demo(session: Session, aws: AWS):
    return public_recipe(aws, owned(aws, aws.settings.demo_recipe_id, session, ready=True))


@app.get("/recipes/{rid}")
def get_recipe(rid: str, session: Session, aws: AWS):
    return public_recipe(aws, owned(aws, rid, session))


def with_corrections(item, body):
    if not body.corrections:
        return item
    if body.revision != item["stage_started_at"]:
        raise HTTPException(409, "Recipe changed. Reload before editing.")
    try:
        recipe = corrected(item["structured_recipe"], body.corrections)
    except ValueError:
        raise HTTPException(422, "Check the selected ingredients.") from None
    return {
        **item,
        "structured_recipe": recipe.model_dump(),
        "_base_recipe": item["structured_recipe"],
    }


@app.post("/recipes/{rid}/chat", response_model=CopilotResponse)
def chat(rid: str, body: ChatRequest, session: Session, aws: AWS):
    item = owned(aws, rid, session, ready=True)
    item = with_corrections(item, body)
    quotas.consume(aws.table, str(session), "chats")
    if item["recipe_id"] == aws.settings.demo_recipe_id and item.get("guided_demo"):
        return guided_reply(aws, item, body)
    return copilot_agent.chat(aws, item, body)


@app.post("/recipes/{rid}/scale")
def scale(rid: str, body: ScaleRequest, session: Session, aws: AWS):
    item = owned(aws, rid, session, ready=True)
    item = with_corrections(item, body)
    recipe = StructuredRecipe.model_validate(item["structured_recipe"])
    result = scale_ingredients(recipe, body.target_servings)
    if (
        body.target_servings != recipe.base_servings
        or body.corrections
        or any(i.quantity_source == "audio" for i in recipe.ingredients)
    ):
        result["step_amounts"] = step_amounts(recipe, result["ingredients"])
        result["steps"] = recipe.steps
        result["cues"] = recipe.vague_cue_resolutions
    return result


def handler(event, context):
    """Only initialize the Lambda adapter when receiving API Gateway events."""
    return Mangum(app, lifespan="off")(event, context)
