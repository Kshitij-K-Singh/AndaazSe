import os
from dataclasses import dataclass


@dataclass(frozen=True)
class Settings:
    region: str
    bucket: str
    table: str
    synthesis_model_id: str
    embed_model_id: str
    demo_recipe_id: str
    copilot_model_id: str
    worker_name: str | None = None

    fallback_model_id: str | None = None
    guardrail_id: str | None = None
    guardrail_version: str | None = None
    llm_provider: str = "bedrock"
    gemini_api_key_secret_arn: str | None = None

    def __post_init__(self):
        if self.llm_provider not in ("bedrock", "gemini"):
            raise ValueError("LLM_PROVIDER must be 'bedrock' or 'gemini'.")
        if bool(self.guardrail_id) != bool(self.guardrail_version):
            raise ValueError("Configure both guardrail ID and version or neither.")
        if self.guardrail_version and not (
            self.guardrail_version.isdecimal() and int(self.guardrail_version) > 0
        ):
            raise ValueError("Pin a published guardrail version.")

    @classmethod
    def from_env(cls):
        return cls(
            region=os.environ["AWS_REGION"],
            bucket=os.environ["BUCKET"],
            table=os.environ["TABLE"],
            synthesis_model_id=os.environ["SYNTHESIS_MODEL_ID"],
            embed_model_id=os.environ["EMBED_MODEL_ID"],
            demo_recipe_id=os.environ["DEMO_RECIPE_ID"],
            fallback_model_id=os.getenv("FALLBACK_MODEL_ID") or None,
            guardrail_id=os.getenv("GUARDRAIL_ID") or None,
            guardrail_version=os.getenv("GUARDRAIL_VERSION") or None,
            worker_name=os.getenv("WORKER_FUNCTION_NAME"),
            copilot_model_id=os.environ["COPILOT_MODEL_ID"],
            llm_provider=os.getenv("LLM_PROVIDER", "bedrock").strip().lower(),
            gemini_api_key_secret_arn=os.getenv("GEMINI_API_KEY_SECRET_ARN") or None,
        )
