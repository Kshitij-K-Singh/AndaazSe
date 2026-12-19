"""Recipe and copilot data contracts."""

from typing import Literal

from pydantic import BaseModel, Field

Conf = Literal["high", "medium", "low"]


class IngredientItem(BaseModel):
    name: str
    original_phrase: str
    estimated_quantity: float | None = Field(default=None, gt=0, allow_inf_nan=False)
    quantity_source: Literal["spoken", "visual", "unknown", "confirmed", "audio"] | None = None
    suggested_ml: float | None = Field(default=None, ge=0.01, le=100000)
    spoon_count: float | None = Field(default=None, gt=0, le=1000)
    spoon_max: float | None = Field(default=None, gt=0, le=1000)
    quantity_max: float | None = Field(default=None, gt=0, allow_inf_nan=False)
    unit: str | None = None
    display_amount: str
    is_vague_estimate: bool
    confidence: Conf
    visual_evidence: str | None = None
    timestamp_sec: float = Field(ge=0)
    frame_id: str | None = None


class VagueCueResolution(BaseModel):
    spoken_cue: str
    cue_type: Literal["quantity", "visual_doneness", "heat_or_timing", "technique"]
    resolved_meaning: str
    visual_observation: str
    confidence: Conf
    timestamp_sec: float = Field(ge=0)
    frame_id: str


class SensoryCheckpoint(BaseModel):
    checkpoint_name: str
    visual_cue: str
    texture_or_aroma_cue: str | None = None
    heat_level: Literal["low", "medium", "high", "off"]
    timestamp_sec: float = Field(ge=0)
    frame_id: str


class RecipeStep(BaseModel):
    step_number: int = Field(ge=1)
    title: str
    instruction: str
    start_sec: float = Field(ge=0)
    end_sec: float = Field(ge=0)
    duration_timer_sec: int | None = Field(default=None, ge=1, le=7200)
    timer_label: str | None = None
    key_ingredients: list[str] = Field(default_factory=list)
    sensory_checkpoint: SensoryCheckpoint | None = None
    primary_frame_id: str | None = None
    warning_tip: str | None = None


class StructuredRecipe(BaseModel):
    dish_name: str
    winter_context: str
    base_servings: int = Field(default=4, ge=1)
    total_estimated_minutes: int
    languages_detected: list[str] = Field(default_factory=lambda: ["hi-IN", "en-IN"])
    ingredients: list[IngredientItem]
    vague_cue_resolutions: list[VagueCueResolution]
    steps: list[RecipeStep]


class FrameManifestEntry(BaseModel):
    frame_id: str = Field(min_length=1)
    timestamp_sec: float = Field(ge=0, allow_inf_nan=False)
    s3_key: str
    matched_cue: str | None = None


# Copilot: the LLM fills only the *Out models. Code fills frame_url and tools_used.
class SuggestedTimer(BaseModel):
    label: str
    seconds: int = Field(ge=1, le=7200)


class CitationOut(BaseModel):
    step_number: int | None = None
    timestamp_sec: float = Field(ge=0)
    frame_id: str | None = None
    excerpt: str


class CopilotOut(BaseModel):
    answer: str
    citations: list[CitationOut] = Field(default_factory=list)
    suggested_timer: SuggestedTimer | None = None


class RagCitation(CitationOut):
    frame_url: str | None = None


class CopilotResponse(BaseModel):
    answer: str
    citations: list[RagCitation]
    tools_used: list[str]
    suggested_timer: SuggestedTimer | None = None
