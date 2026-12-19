"""Compact recipe memory stored as aligned JSON rows and normalized vectors."""

import io
import json
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from ..aws_clients import AwsClients
from ..schemas import StructuredRecipe
from .cue_sampler import Transcript

MAX_VECTORS = 60


def build_chunks(recipe: StructuredRecipe, transcript: Transcript, duration: float) -> list[dict]:
    chunks = []

    def add(kind, text, start, step, frame, quote=None):
        chunks.append(
            dict(
                chunk_id=f"{kind}_{len(chunks)}",
                type=kind,
                search_text=text,
                start_sec=start,
                step_number=step,
                frame_id=frame,
                raw_quote=quote,
            )
        )

    def step_at(t):
        return next((s for s in reversed(recipe.steps) if s.start_sec <= t), recipe.steps[0])

    for step in recipe.steps:
        add(
            "step",
            f"{step.title}: {step.instruction}",
            step.start_sec,
            step.step_number,
            step.primary_frame_id,
        )
        cp = step.sensory_checkpoint
        if cp:
            sensory = cp.texture_or_aroma_cue or ""
            text = f"{cp.checkpoint_name}: {cp.visual_cue} {sensory} ({cp.heat_level})"
            add("sensory_checkpoint", text, cp.timestamp_sec, step.step_number, cp.frame_id)
    for cue in recipe.vague_cue_resolutions:
        text = f"{cue.spoken_cue}: {cue.resolved_meaning} {cue.visual_observation}"
        add(
            "vague_cue",
            text,
            cue.timestamp_sec,
            step_at(cue.timestamp_sec).step_number,
            cue.frame_id,
            cue.spoken_cue,
        )

    # Use word times for exact window boundaries, even when a segment straddles two windows.
    for start in range(0, int(np.ceil(duration)), 15):
        end = min(start + 20, duration)
        words = [w for w in transcript.words if w.start_sec < end and w.end_sec > start]
        if words:
            quote = " ".join(w.text for w in words)
            step = step_at(words[0].start_sec)
            add("transcript_window", quote, start, step.step_number, step.primary_frame_id, quote)
        if end == duration:
            break
    if len(chunks) > MAX_VECTORS:
        # The full recipe remains in DynamoDB. Sample across the video, preserving
        # at least one example of each kind even for unusually detailed recipes.
        chunks.sort(key=lambda chunk: chunk["start_sec"])
        first = {}
        for chunk in chunks:
            first.setdefault(chunk["type"], chunk)
        remaining = [c for c in chunks if c is not first[c["type"]]]
        indices = np.linspace(0, len(remaining) - 1, MAX_VECTORS - len(first), dtype=int)
        chunks = [*first.values(), *(remaining[i] for i in indices)]
    return chunks


def _normalize_vector(values) -> np.ndarray:
    vector = np.asarray(values, dtype=np.float32)
    if vector.shape != (512,) or not np.isfinite(vector).all():
        raise ValueError("Invalid embedding")
    norm = float(np.linalg.norm(vector))
    if norm <= 0:
        raise ValueError("Invalid embedding")
    return vector / norm


def _gemini_embed_batch(client, model_id: str, texts: list[str]) -> list[np.ndarray]:
    from google.genai import types

    vectors = []
    for start in range(0, len(texts), 100):
        batch = texts[start : start + 100]
        # Wrap each string as its own Content so multimodal models like gemini-embedding-2
        # return one vector per item rather than aggregating the list into one document.
        contents = [types.Content(parts=[types.Part(text=t)]) for t in batch]
        response = client.models.embed_content(
            model=model_id,
            contents=contents,
            config=types.EmbedContentConfig(output_dimensionality=512),
        )
        embeddings = response.embeddings or []
        if len(embeddings) != len(batch):
            raise ValueError("Invalid embedding")
        vectors.extend(_normalize_vector(item.values) for item in embeddings)
    return vectors


def embed(client, model_id: str, text: str) -> np.ndarray:
    if model_id.startswith("gemini-"):
        return _gemini_embed_batch(client, model_id, [text])[0]
    response = client.invoke_model(
        modelId=model_id,
        contentType="application/json",
        accept="application/json",
        body=json.dumps({"inputText": text, "dimensions": 512, "normalize": True}),
    )
    with response["body"] as stream:
        vector = np.asarray(json.load(stream)["embedding"], dtype=np.float32)
    if vector.shape != (512,) or not np.isfinite(vector).all():
        raise ValueError("Invalid embedding")
    return vector


def write_index(aws: AwsClients, rid: str, chunks: list[dict]) -> dict:
    client = aws.embedder
    if aws.settings.embed_model_id.startswith("gemini-"):
        vectors = _gemini_embed_batch(
            client, aws.settings.embed_model_id, [chunk["search_text"] for chunk in chunks]
        )
        matrix = np.stack(vectors)
    else:

        def vector(chunk):
            return embed(client, aws.settings.embed_model_id, chunk["search_text"])

        with ThreadPoolExecutor(max_workers=4) as pool:
            matrix = np.stack(list(pool.map(vector, chunks)))
    buffer = io.BytesIO()
    np.save(buffer, matrix, allow_pickle=False)
    prefix = f"indexes/{rid}/"
    aws.s3.put_object(
        Bucket=aws.bucket,
        Key=prefix + "embeddings.npy",
        Body=buffer.getvalue(),
        ContentType="application/octet-stream",
    )
    aws.s3.put_object(
        Bucket=aws.bucket,
        Key=prefix + "chunks.json",
        Body=json.dumps(chunks, ensure_ascii=False).encode(),
        ContentType="application/json",
    )
    return {"embeddings_s3_key": prefix + "embeddings.npy", "chunks_s3_key": prefix + "chunks.json"}


def read_index(aws: AwsClients, item: dict):
    def read(key):
        with aws.s3.get_object(Bucket=aws.bucket, Key=item[key])["Body"] as stream:
            return stream.read()

    chunks = json.loads(read("chunks_s3_key"))
    matrix = np.load(io.BytesIO(read("embeddings_s3_key")), allow_pickle=False)
    if matrix.shape != (len(chunks), 512) or matrix.dtype != np.float32:
        raise ValueError("Inconsistent recipe index")
    return matrix, chunks


def search(matrix, chunks, query_vector, top_k=4):
    scores = matrix @ query_vector
    return [chunks[i] for i in np.argsort(-scores)[: max(0, top_k)]]
