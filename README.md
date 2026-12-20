# Andaaz Se

See [Architecture](ARCHITECTURE.md) for the system diagram and the path from upload to the cooking studio.

Andaaz Se links spoken cooking cues to video frames. This repository includes the web app, ingestion pipeline, Copilot and ingredient verification tools. The offline tests run without AWS credentials.

## Run the web app locally

Use Node.js 22.12+ and FFmpeg with libx264 and AAC. From the repository root, run

```sh
cd frontend
npm ci
npm run dev -- --host 127.0.0.1
```

Open the local address printed by Vite and choose **Try the demo**. With `VITE_API_URL` unset, development mode uses [handwritten annotations and sample replies](frontend/src/api/sample.ts). The first run prepares a seekable copy of the supplied Kabita’s Kitchen clip and extracts the evidence frames from `gajarkahalwa.mp4` in the repository root. The timestamps are specific to that video. Keep it local. The original, preview copy and extracted frames are excluded from Git and the production build. The two landing page illustrations are AI-generated.

In the Decoder, click a thumbnail to jump to that moment or expand it to inspect the frame. Try the suggested Copilot question about adding milk, then click its citation. The Steps tab includes timers that run while the studio stays open. Ingredients can be checked off and scaled. File selection, validation and reordering work locally. Creating a new recipe needs the API.

For an API-backed session, set `VITE_API_URL` in `frontend/.env.local` to the API base URL without `/recipes` and restart Vite. The API and storage CORS settings must allow the exact frontend origin. The configured backend can make billable AWS requests. Production builds use the configured URL or same-origin routes and require a seeded recipe at `/recipes/demo`. Never put credentials in Vite variables.

From `frontend/`, run `npm run build` to produce `dist/`. Run `npm test` to build and run the Playwright suite with generated clips and mocked HTTP responses. The tests use `CHROMIUM_PATH`, `/usr/bin/chromium` or the Playwright browser installed with `npx playwright install chromium`.

## Run the tests

Use Python 3.12 and run these commands from the repository root.

```sh
python3.12 -m venv .venv
. .venv/bin/activate
python -m pip install -r backend/requirements-dev.txt
python -m pytest -q
```

Install `ffmpeg` and `ffprobe` with libx264 and libvpx on your PATH for the media tests. They generate temporary MP4 and WebM clips. Moto simulates S3 and DynamoDB. The tests supply Transcribe events and Bedrock responses locally. The Strands and HTTP integration tests need local socket pairs for Python's async event loop.

To build the worker and API locally and validate the templates with Docker, SAM CLI and cfn-lint, run

```sh
docker build -f backend/Dockerfile.worker -t andaaz-worker:local backend
docker build -f backend/Dockerfile.api -t andaaz-api:local backend
sam validate --lint --template-file infra/template.yaml --region ap-south-1
cfn-lint -t infra/budget.yaml
```

## Local processing

1. [The cue sampler](backend/app/pipeline/cue_sampler.py) reads Transcribe JSON, matches Hindi and Roman-script phrases, and plans up to 20 frames across six equal parts of the video. When two shots conflict, it favors the shot during the cue unless that would leave the time bucket. It writes JPEGs locally and returns a manifest with the intended S3 keys.
2. [The Pydantic models](backend/app/schemas.py) define the recipe, frame manifest, and Copilot contracts.
3. [Recipe validation](backend/app/validation.py) checks the timeline, step order, and frame references. It returns a copy with the detected languages and any repaired citations. A step uses its start time for the three-second repair window. An ingredient may have no frame.

## One recipe from several recordings

The uploader accepts a single video or up to 10 ordered MP4 / WebM clips of one recipe. Both paths allow **15 minutes and 100 MB total**. A batch needs at least one audio track with spoken instructions. Drag clips or use the arrow buttons to set the cooking order. If an upload fails, retrying reuses the successful files while the signed forms remain valid.

For batches, `AwsClients.create_batch_upload` reserves one recipe ID and returns a signed form per clip. After upload, `start_processing` checks the files and queues the worker. The worker preserves order, pads silent clips, joins the recordings into one H.264 / AAC video, then starts transcription. Playback, keyframes and recipe citations use the same timeline. The model receives cut times so it can flag gaps. Actual processing time for a 15-minute upload still needs a live benchmark.

## HTTP API and Copilot

The [FastAPI application](backend/app/api_main.py) runs under Mangum. Use a UUID in the `X-Session-Id` header for every recipe request. Each session can initialize three recipes and send 60 chat messages per UTC day. A batch counts as one recipe. The demo is readable by any session, and demo chat counts toward the chat limit. API errors have `error` and `message` fields.

| Route | Use |
| --- | --- |
| `GET /health` | Check configured region, model and demo ID. `transcribe_ready` reports client configuration only. |
| `POST /recipes/upload-url` | Send `filename`, `content_type`, `file_size_bytes` or an ordered `clips` array of those objects. Optional `dish_hint` applies to the whole recipe. |
| `POST /recipes/{id}/process` | Call once all S3 forms have succeeded. Append the video file last in each form. |
| `GET /recipes/{id}` | Poll for status and obtain fresh signed playback and frame URLs when ready. |
| `GET /recipes/demo` | Read the shared recipe once seeded in Pass 5. |
| `POST /recipes/{id}/scale` | Send a positive integer `target_servings`. Unknown quantities stay unknown. |
| `POST /recipes/{id}/chat` | Send `message` (up to 1,000 characters), optional `current_step_number`, `current_video_sec` and `chat_history`. |

Each of the six most recent chat entries can contain up to 2,000 characters in `content` and has a `role` of `user` or `assistant`. The server uses a fresh agent per request. It caches recipe data and vectors across warm invocations and keeps chat history out of DynamoDB. The [four tools](backend/app/copilot/tools.py) search recipe memory, return step details, scale amounts and suggest substitutions. Server code checks citations, signs frame URLs and records invoked tools.

Run `python -m pytest backend/tests/test_api.py -q` for offline HTTP tests. For development against configured infrastructure, run `python -m uvicorn app.api_main:app --app-dir backend` and provide the environment variables below. Local HTTP requests to that server use real AWS clients.

## Pass 5.5 ingredient review

In the development preview, open **Try the demo → Ingredients**. The walkthrough uses the halwa transcript as an example. Sugar has a verified amount of 200 g. Milk has a suggested 300 ml because the transcript says “300 मूल”. The app offers this interpretation only for a linked liquid and keeps it out of calculations until confirmed or independently verified. Ghee needs a spoon size. The parser recognizes छोटा चम्मच as tsp and बड़ा चम्मच as tbsp. Choose **Check video** to replay the moment. Select **Confirm amount** or the pencil to enter a value or range for the original serving count. **Reset amount** removes the edit. Try changing the serving count after an edit and checking the relevant step.

The browser saves corrections in local storage by recipe and revision. They survive a reload on that browser. The public demo, original transcript, uploaded recipe and stored search index remain unchanged. Anyone using the same browser profile can see those edits. In API mode the browser sends them to the server for scaling and Copilot requests. Changing a quantity starts a fresh conversation so earlier answers cannot override it.

For both `/scale` and `/chat`, send the recipe's `stage_started_at` as `revision` when supplying `corrections`. Use the zero-based ingredient index from the original recipe. For example, a scaling request with a private range could look like this.

```json
{"target_servings":6,"revision":"2026-12-19T00:00:00Z","corrections":[{"index":3,"quantity":2,"maximum":3,"unit":"tbsp"}]}
```

An outdated revision returns HTTP 409. The API rejects duplicate indexes, unsupported units, nonpositive amounts and reversed ranges. Where an amount is explicitly tied to a named ingredient, instructions can be updated directly. Step labels show the cook's quantities even if instructions omit a number. Cooking times and original speech stay unchanged.

### Optional second listen

With `LLM_PROVIDER=gemini`, the API advertises `audio_review` on `/health`. The upload checkbox defaults to off. Selecting it sends `audio_review: true` on that upload reservation. The worker can send up to three short WAV excerpts to Google Gemini, up to ten seconds each, clipped to the current recording. Processing may occur outside India and incur charges. Only opt in for audio you have permission to share.

The second transcript must identify the same ingredient and numeric endpoints. An explicitly conflicting quantity, unspecified spoon size or unavailable service leaves the amount for review. A policy intervention stops the job. The development walkthrough makes no provider calls.

### Speech benchmark

Run `python backend/benchmark.py --speech` to score the six saved halwa phrases against the manual reference. The previous parser matched three exactly. The current parser matches four and withholds milk and ghee. Neither guessed incorrectly. This small phrase-level test measures parsing only. It cannot establish accuracy on unseen household recordings, transcription quality or model performance. To test other phrases, provide `--speech samples.json --reference reference.json` with the same formats as the two files in `backend/benchmarks/`.

## Reliability checks

The [evidence checks](backend/app/evidence.py) run before indexing. They assign ingredient labels using these rules.

| Label | What the app checked |
| --- | --- |
| Spoken | Gemini extracts ingredients and amounts from a text-only transcript pass. The worker checks verbatim quotes against timestamped words. It checks recognized measurements directly and requires agreement from the video draft for other phrasing. The local parser can also verify known phrases and preserve qualitative salt instructions such as “to taste”. A spoken range keeps both endpoints when scaled. |
| Visual est. | The model supplied a visual explanation, a nearby frame in the same clip and at least medium confidence. The estimate remains provisional. |
| Audio estimate | A second transcription recovered a unit for a number tied to this ingredient. The cook can correct it. |
| Your amount | The cook entered the quantity for this browser. |
| Confirm amount | The amount is missing, disputed, low confidence or unsupported. The server removes the numeric value before scaling and the cook can jump to the video. |

The local parser uses a limited English, Hindi and Hinglish vocabulary. The AI pass can extract ingredients beyond that vocabulary, and its interpretation can still be wrong. The quote and timestamp let you check it against the video. The visual check verifies evidence references. It cannot measure volume from pixels. Confidence labels are rules of thumb, not measured probabilities.

The [worker](backend/app/pipeline/orchestrator.py) makes one text-only Gemini request for ingredients, followed by the recipe request with transcript and frames. If the text-only request times out or fails, the worker continues using the recipe draft and local parser. It omits optional visual claims without a frame within three seconds and keeps the spoken ingredient evidence. Each step still needs a matching frame. If the recipe response is incomplete, malformed or fails timeline validation, the worker asks once for a shorter recipe using the same schema and evidence. Bedrock retries once with a strict JSON prompt after a structured output failure.

An optional secondary model gets one additional extraction attempt after an eligible failure, low confidence, unsupported measurements or visual estimates. It reads the original evidence independently. Different visual amounts trigger confirmation. A failed second attempt preserves a validated first draft if available. A policy block stops processing even if a fallback is configured.

The [Copilot](backend/app/copilot/copilot_agent.py) withholds uncited recipe answers, filters citation pairs and checks timer lengths against cited steps. It renders scaling and substitution tool results directly. A secondary model can retry model failures or rejected citations if the first attempt took at most 12 seconds. Each model attempt can include several tool calls and SDK retries. This limits retry paths but does not cap spending.

The [local safety rules](backend/app/guardrails.py) screen for a limited set of risky instructions and decline allergy-sensitive substitution requests. They can miss hazards or flag harmless wording. They cannot establish whether a dish is safe for a particular person. See [FoodSafety.gov](https://www.foodsafety.gov/keep-food-safe/4-steps-to-food-safety) and the [FDA food allergy guidance](https://www.fda.gov/food/food-labeling-nutrition/food-allergies).

### Optional AWS controls

Leave all three parameters empty for local development. The template provisions no secondary model or managed guardrail. Configure an existing, approved APAC inference profile that supports images, tool use and structured output for `FallbackModelId`. Verify access in the intended region before deployment.

For managed text screening, set both `GuardrailId` and a published numeric `GuardrailVersion`. The app uses [ApplyGuardrail](https://docs.aws.amazon.com/boto3/latest/reference/services/bedrock-runtime/client/apply_guardrail.html) separately on transcript and dish hint text, recipe drafts, chat input including the recipe and history, and chat output. It rejects interventions and check failures. Coverage depends on the configured content, denied-topic, word and sensitive-information filters. Images and intermediate tool calls are outside these standalone checks. This integration uses neither Converse-wide `guardrailConfig` nor selected `guardContent` blocks. Keep invocation logging off for private data unless appropriate logging controls are in place. Guardrail checks and fallback inference can add latency and charges.

### Score saved recipe output offline

Run from the repository root with a local JSON file containing a completed recipe or the corresponding API response. Keep any file containing signed URLs private.

```sh
python backend/benchmark.py /path/to/halwa-prediction.json
python backend/benchmark.py /path/to/other-prediction.json --reference /path/to/other-reference.json
```

The [halwa reference](backend/benchmarks/halwa.json) contains six ingredient annotations and seven cue timestamps from the local walkthrough. Have another reviewer check it before reporting results. The scorer reports ingredient precision and recall, exact quantities including units and ranges, accuracy by confidence, and timestamp matches within three seconds. It pairs cues once by type and time. It does not assess prose meaning or culinary correctness. Test fixtures with deliberate errors verify the scorer itself. Only independent model predictions on reviewed clips can measure model accuracy.

## AWS pipeline

[`AwsClients`](backend/app/aws_clients.py) issues a 15-minute presigned upload form, verifies the uploaded object and starts a multilingual Transcribe job. Each state change checks the expected stage and attempt in DynamoDB. The [worker](backend/app/worker_main.py) receives terminal Transcribe events through EventBridge. It extracts frames, creates H.264 playback when needed, synthesizes a recipe with Strands, validates its citations and writes a Titan V2 index to S3. The index contains at most 60 normalized 512-dimensional vectors. The full validated recipe stays in DynamoDB.

Before the first deployment, create or verify the monthly cost alert. [The budget template](infra/budget.yaml) takes `AlertEmail` and defaults to USD 20. An alert does not cap spending. The [SAM template](infra/template.yaml) uses the following parameters for the planned Mumbai deployment.

| Parameter | Example or source |
| --- | --- |
| TableName | `AndaazRecipes` |
| WebOrigin | `http://localhost:5173` for development, then the exact Amplify origin |
| SynthesisModelId, CopilotModelId | `apac.amazon.nova-lite-v1:0` |
| FallbackModelId | Optional, exposed as `FALLBACK_MODEL_ID` |
| GuardrailId, GuardrailVersion | Optional pair, exposed as `GUARDRAIL_ID` and `GUARDRAIL_VERSION` |
| EmbedModelId | `amazon.titan-embed-text-v2:0` |
| DemoRecipeId | `demo` |

Lambda supplies `AWS_REGION`. The stack sets `BUCKET`, `TABLE`, `SYNTHESIS_MODEL_ID`, `COPILOT_MODEL_ID`, `EMBED_MODEL_ID` and `DEMO_RECIPE_ID`. The API also receives `WORKER_FUNCTION_NAME` for batch processing. The APAC inference profile can process video frames and speech outside India. Use a clip you have permission to share. Recipe data and associated objects have a 30-day expiration policy, with separate demo keys excluded.

Bedrock requests use up to three attempts. Unexpected worker failures mark the recipe failed and go to the SQS failure destination. Automatic Lambda retries are disabled because a duplicate event after a terminal transition would return success and hide the failure from the queue. A CloudWatch alarm monitors queue depth.

## Live verification after deployment

The SAM stack outputs `ApiUrl`, `BucketName`, `Table` and `WorkerName`. Once the environment points to the deployed resources, the following command makes billable AWS requests. It checks S3 read/write, a duplicate DynamoDB transition, Bedrock text generation and embeddings, and the API health response. The invoking identity needs permission to delete the temporary object and row it creates.

```sh
python backend/smoke_test_aws.py "$API_URL"
```

Run a separate clip through the pipeline to verify speech recognition and visual grounding.

## Project notes

The API uses anonymous session IDs and opaque recipe IDs. It has no user authentication. The design notes, build plan and local preview video are excluded from Git.

OpenAI Codex was used to implement and test Passes 1 through 4 from `PLAN.md` and the additional Pass 4.5 reliability checks.
