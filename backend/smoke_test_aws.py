"""Live-only infrastructure check. Uses fresh keys and removes its test data."""

import argparse
import json
import secrets
from urllib.request import urlopen
from uuid import uuid4

from app.aws_clients import AwsClients, key
from app.config import Settings
from app.pipeline.rag_indexer import embed


def check(aws: AwsClients, api_url: str):
    settings = aws.settings
    session = str(uuid4())
    rid = "rec_" + secrets.token_urlsafe(12)
    object_key = f"raw/{rid}/video.mp4"
    data = secrets.token_bytes(32)
    aws.s3.put_object(Bucket=aws.bucket, Key=object_key, Body=data, IfNoneMatch="*")
    try:
        with aws.s3.get_object(Bucket=aws.bucket, Key=object_key)["Body"] as stream:
            if stream.read() != data:
                raise RuntimeError("S3 round trip failed")
    finally:
        aws.s3.delete_object(Bucket=aws.bucket, Key=object_key)
    print("S3 read and write passed")

    upload = aws.create_upload(session, "video/mp4", 1)
    rid = upload["recipe_id"]
    try:
        first = aws.transition(
            rid, 0, "UPLOADING", "TRANSCRIBING", "Smoke test", session_id=session
        )
        duplicate = aws.transition(
            rid, 0, "UPLOADING", "TRANSCRIBING", "Smoke test", session_id=session
        )
        if not first or duplicate is not None:
            raise RuntimeError("Conditional update did not reject a duplicate")
    finally:
        aws.table.delete_item(Key=key(rid))
    print("DynamoDB conditional update passed")

    if settings.llm_provider == "gemini":
        from google.genai import types

        reply = aws.gemini.models.generate_content(
            model=settings.copilot_model_id,
            contents="Reply with OK.",
            config=types.GenerateContentConfig(max_output_tokens=64, temperature=0.0),
        )
        if not (reply.text or "").strip():
            raise RuntimeError("No text from the Gemini Copilot model")
        embed(aws.embedder, settings.embed_model_id, "Roast the carrots.")
        print("Gemini chat and 512-dimensional embeddings passed")
    else:
        result = aws.bedrock.converse(
            modelId=settings.copilot_model_id,
            messages=[{"role": "user", "content": [{"text": "Reply with OK."}]}],
            inferenceConfig={"maxTokens": 16, "temperature": 0.0},
        )
        if not any(block.get("text") for block in result["output"]["message"]["content"]):
            raise RuntimeError("No text from the Copilot model")
        embed(aws.embedder, settings.embed_model_id, "Roast the carrots.")
        print("Bedrock chat and 512-dimensional embeddings passed")

    with urlopen(api_url.rstrip("/") + "/health", timeout=25) as response:
        health = json.load(response)
    if not (
        health["status"] == "ok"
        and health["region"] == settings.region
        and health["bedrock_model"] == settings.copilot_model_id
        and health["transcribe_ready"]
        and health["demo_recipe_id"] == settings.demo_recipe_id
    ):
        raise RuntimeError("Health response does not match the expected configuration")
    print("API health passed")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("api_url", help="Deployed HTTP API base URL")
    args = parser.parse_args()
    check(AwsClients(Settings.from_env()), args.api_url)


if __name__ == "__main__":
    main()
