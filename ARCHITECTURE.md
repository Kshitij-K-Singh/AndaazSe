# Andaaz Se architecture

Andaaz Se turns cooking videos into timestamped recipes. The browser uploads the recordings to Amazon S3. An asynchronous worker turns speech and sampled frames into a recipe and a search index. The cooking studio uses those artifacts for playback, ingredient scaling, and Copilot answers tied to the video.

## System overview

```mermaid
flowchart LR
    Amplify["AWS Amplify Hosting"] -->|serves| Browser["React cooking studio"]
    Browser -->|reserve, start, poll, scale, chat| Gateway["API Gateway HTTP API"]
    Gateway --> API["API Lambda<br/>FastAPI and Mangum"]
    Browser <-->|presigned uploads and playback| S3["Private S3 bucket<br/>videos, transcripts, frames, index"]
    API -->|reserve uploads and read index| S3
    API -->|recipe records and quotas| DB["DynamoDB"]
    API -->|start single recording| Transcribe["Amazon Transcribe"]
    API -->|queue multiple recordings| Worker["Worker Lambda<br/>Python and FFmpeg"]
    Worker -->|start joined recording| Transcribe
    Transcribe <-->|read video and write transcript| S3
    Transcribe -->|terminal job event| Events["Amazon EventBridge"]
    Events --> Worker
    Worker <-->|read evidence and write artifacts| S3
    Worker -->|update status and save recipe| DB
    Worker -->|extraction and embeddings| Models["Configured model provider<br/>Gemini or Amazon Bedrock"]
    API -->|Copilot and query embeddings| Models
    Worker -->|failed asynchronous invocation| Queue["SQS failure destination"]
```

| Component | Responsibility | Source |
| --- | --- | --- |
| Web client | React and TypeScript app built with Vite. It handles clip selection, upload progress, processing status, and the cooking studio. | [App](frontend/src/App.tsx), [API client](frontend/src/api/client.ts), [Studio](frontend/src/components/Studio.tsx) |
| HTTP API | Reserves uploads, checks recipe access, starts processing, and serves recipe, scaling, and Copilot requests. | [FastAPI routes](backend/app/api_main.py), [AWS clients](backend/app/aws_clients.py) |
| Event worker | Joins recordings, handles terminal Transcribe events, and builds recipes and search indexes. | [Worker handler](backend/app/worker_main.py), [Pipeline orchestration](backend/app/pipeline/orchestrator.py) |
| Infrastructure | SAM defines the Lambda functions, HTTP API, media bucket, DynamoDB table, EventBridge rule, failure queue, and CloudWatch alarm. Amplify builds and hosts the web client. | [SAM template](infra/template.yaml), [Amplify build](amplify.yml) |

## Upload and processing

1. **Reserve and upload.** The browser calls `POST /recipes/upload-url` with one recording or an ordered list of up to ten MP4 or WebM clips. The total input limit is 100 MiB and 15 minutes. The API creates a DynamoDB recipe record and returns presigned S3 POST forms valid for 15 minutes. The browser sends video bytes directly to S3.
2. **Start processing.** The browser calls `POST /recipes/{id}/process` after the uploads complete. The API verifies the objects. For a single recording it starts Transcribe directly. For a batch it invokes the worker asynchronously. FFmpeg joins the clips into a single H.264/AAC video, pads silent clips, and records each clip's start time on the combined timeline.
3. **Transcribe and sample frames.** Amazon Transcribe identifies Hindi and Indian English and saves word timestamps to S3. EventBridge delivers `COMPLETED` and `FAILED` job events to the worker. For completed jobs, the worker probes the video and uses speech cues to choose up to 20 frames across the recording. It creates an H.264 playback copy when the source codec requires one.
4. **Generate and validate the recipe.** The worker sends the transcript and labeled frames to the configured synthesis model. With Gemini it first runs the text-only ingredient pass described below. Server-side validation checks the recipe schema, timestamp bounds, step order, and frame references. The transcript and frames share the same timeline, including for joined clips.
5. **Index and publish.** The worker embeds up to 60 chunks drawn from steps, sensory checkpoints, cues, and transcript windows. It writes aligned chunk JSON and 512-dimensional normalized vectors to S3, then saves the structured recipe in DynamoDB and marks it `READY`. The browser polls `GET /recipes/{id}` for status and receives the recipe and signed media URLs when the job is ready.

The single-recording path runs from `UPLOADING` through `TRANSCRIBING`, `EXTRACTING_FRAMES`, `SYNTHESIZING`, and `INDEXING` to `READY`. Batches add `QUEUED` and `JOINING` before transcription. A failure can transition a processing stage to `FAILED`. DynamoDB updates require the expected stage and attempt, so duplicate or stale events cannot advance a job twice. Transcribe job names carry the recipe ID and attempt. [State transitions](backend/app/aws_clients.py)

## Ingredient evidence

With Gemini, the worker sends timestamped speech to the configured Copilot model in a separate text-only request before the multimodal recipe request. It asks for the ingredient name, quantity or range, unit, and a verbatim quote. This lets the model identify names and phrasing outside the local vocabulary. The worker locates each quote in the original word stream, derives its timestamp from the source, and checks that the quote stays within one clip. It checks recognizable measurements directly and requires agreement from the separate video draft for other phrasing. A provider error or timeout on the transcript pass falls back to the video draft and local parser.

Verified speech, provisional visual estimates, and optional audio estimates have separate provenance labels. Vague or conflicting quantities stay out of serving calculations until confirmed. In Gemini mode, a cook can opt into a second listen that sends up to three short audio excerpts for unclear units. The browser stores manual corrections alongside the recipe revision and supplies them to scaling and Copilot requests. The API applies them to a request-scoped copy of the recipe. [Transcript extraction](backend/app/pipeline/transcript_ingredients.py), [Evidence checks](backend/app/evidence.py), [Audio review](backend/app/pipeline/audio_review.py), [Corrections](backend/app/quantities.py)

## Cooking studio and Copilot

The studio uses the recipe ID from the URL fragment. It loads the structured recipe and frame URLs, then uses the recorded timestamps to seek the video from a cue, ingredient, step, or Copilot citation. Serving arithmetic and manual corrections run through `POST /recipes/{id}/scale`. The demo is a shared, pre-seeded recipe. Vite's local preview can render a bundled sample without calling AWS. [Studio](frontend/src/components/Studio.tsx), [API routes](backend/app/api_main.py)

For `POST /recipes/{id}/chat`, the API loads the recipe and its S3 index. A request-scoped Strands agent can search the index, fetch step details, scale ingredients, and suggest substitutions. Search embeds the query and ranks the normalized vectors with NumPy. Before returning a model-generated answer, the API checks that cited timestamps, steps, and frames agree with the recipe, signs valid frame URLs, and checks cooking timers against the cited steps. The browser provides recent conversation history with each request. [Copilot](backend/app/copilot/copilot_agent.py), [Tools](backend/app/copilot/tools.py), [Indexing and search](backend/app/pipeline/rag_indexer.py)

## Storage and access

| Store | Contents |
| --- | --- |
| S3 `raw/`, `transcripts/`, and `frames/` | Uploaded clips, joined videos or playback copies, Transcribe JSON, and extracted JPEGs. |
| S3 `indexes/{recipe_id}/` | `chunks.json` and `embeddings.npy` for recipe-specific retrieval. |
| DynamoDB | Recipe state, session ID, timestamps, frame manifest, object keys, and the final structured recipe. The table also holds per-session daily quota counters. |
| Browser storage | Anonymous session UUID and the cook's ingredient corrections. |

Recipe routes require the browser's `X-Session-Id` UUID. The API compares it with the recipe's stored session ID, with an exception for the shared demo. This is anonymous session access. The app has no account sign-in. S3 blocks public access, and the browser reads media through short-lived presigned URLs. The SAM template ties browser CORS to the configured web origin. Uploaded recipe records and associated S3 objects have a 30-day retention policy. Separately seeded demo assets are outside the upload lifecycle rules. [Recipe access](backend/app/api_main.py), [Storage and CORS](infra/template.yaml)

## Deployment and failure handling

The API and worker use separate container images stored in Amazon ECR. The SAM stack gives the API a 29-second timeout and the worker a 15-minute timeout. The web build uses `VITE_API_URL` to reach the API. The backend selects its generation and embedding provider through environment settings. Gemini credentials are loaded server-side from AWS Secrets Manager in the deployed configuration.

The worker logs stage transitions and durations to CloudWatch. Expected processing failures set a user-facing `FAILED` status. Failed asynchronous Lambda invocations go to the SQS failure destination, which has a CloudWatch alarm. Automatic retries for those worker invocations are disabled in the template. For local startup, tests, and deployment smoke checks, see the [README](README.md).
