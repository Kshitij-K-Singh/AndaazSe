import { useEffect, useRef, useState } from "react";
import { Collapsible } from "radix-ui";
import {
  ArrowDown,
  ArrowUp,
  Check,
  CloudUpload,
  GripVertical,
  Minus,
  Plus,
  Upload as UploadIcon,
  X,
} from "lucide-react";
import { inspect, limits, validate, type Clip } from "../api/files";
import {
  ApiError,
  describe,
  preview,
  processRecipe,
  reserve,
  sendFile,
  supportsAudioReview,
} from "../api/client";
import { stamp } from "../api/types";

type Props = {
  onStart: (id: string, status: string) => void;
  demo: () => void;
};
type Batch = {
  id: string;
  forms: Awaited<ReturnType<typeof reserve>>["forms"];
  expires: number;
  sent: Set<number>;
};

export function Failure({
  error,
  retry,
  demo,
}: {
  error: unknown;
  retry: () => void;
  demo: () => void;
}) {
  const quota = error instanceof ApiError && error.status === 429;
  return (
    <div className={"alert " + (quota ? "quota" : "")} role="alert">
      {describe(error)}
      <div className="flex gap-4 flex-wrap mt-2">
        {!quota && <button onClick={retry}>Retry upload</button>}
        <button onClick={demo}>Open demo recipe</button>
      </div>
    </div>
  );
}
export function Upload({ onStart, demo }: Props) {
  const [available, setAvailable] = useState(false);
  const [review, setReview] = useState(false);
  const input = useRef<HTMLInputElement>(null);
  const [files, update] = useState<Clip[]>([]),
    [hint, setHint] = useState("");
  const [drag, setDrag] = useState(false),
    [showHint, show] = useState(false);
  const [error, setError] = useState<unknown>(),
    [busy, work] = useState("");
  const [selectionError, setSelectionError] = useState(false);
  const [progress, setProgress] = useState<Record<number, number>>({});
  const batch = useRef<Batch | null>(null);
  const controller = useRef<AbortController | null>(null);
  useEffect(() => () => controller.current?.abort(), []);
  const selected = files.length > 0;
  useEffect(() => {
    if (!selected) {
      setReview(false);
      return;
    }
    const ctrl = new AbortController();
    supportsAudioReview(ctrl.signal)
      .then(setAvailable)
      .catch(() => {});
    return () => ctrl.abort();
  }, [selected]);
  const duration = files.reduce((sum, c) => sum + c.duration, 0);
  function reset() {
    setProgress({});
    batch.current = null;
    setError(null);
  }
  async function add(selected: File[]) {
    if (!selected.length || busy) return;
    setSelectionError(true);
    setError(null);
    work("Checking videos…");
    try {
      validate([...files.map((c) => c.file), ...selected]);
      const clips: Clip[] = [];
      for (const file of selected) clips.push(await inspect(file));
      if (duration + clips.reduce((sum, c) => sum + c.duration, 0) > 900)
        throw Error("The combined video must be 15 minutes or less.");
      reset();
      setReview(false);
      update([...files, ...clips]);
    } catch (e) {
      setError(e);
    } finally {
      work("");
    }
  }
  function move(index: number, to: number) {
    if (
      busy ||
      !Number.isInteger(index) ||
      index < 0 ||
      index >= files.length ||
      to < 0 ||
      to >= files.length ||
      index === to
    )
      return;
    const next = [...files];
    next.splice(to, 0, ...next.splice(index, 1));
    reset();
    update(next);
  }
  async function submit() {
    if (busy || !files.length) return;
    setSelectionError(false);
    setError(null);
    work("Preparing upload…");
    const ctrl = new AbortController();
    controller.current = ctrl;
    try {
      if (!batch.current || Date.now() >= batch.current.expires) {
        reset();
        const expires = Date.now() + 895000;
        batch.current = {
          ...(await reserve(
            files.map((c) => c.file),
            hint,
            available && review,
            ctrl.signal,
          )),
          expires,
          sent: new Set(),
        };
      }
      const current = batch.current;
      work("Uploading…");
      // Keep successful uploads in the same reservation when another file fails.
      const results = await Promise.allSettled(
        files.map(async (c, i) => {
          if (current.sent.has(i)) return;
          await sendFile(
            c.file,
            current.forms[i],
            (value) => setProgress((p) => ({ ...p, [i]: value })),
            ctrl.signal,
          );
          current.sent.add(i);
        }),
      );
      const failure = results.find((r) => r.status === "rejected");
      if (failure?.status === "rejected") {
        if (failure.reason instanceof ApiError && failure.reason.status === 403)
          batch.current = null;
        throw failure.reason;
      }
      work("Starting recipe…");
      const result = await processRecipe(current.id, ctrl.signal);
      onStart(current.id, result.status);
    } catch (e) {
      if (e instanceof ApiError && [400, 404, 409].includes(e.status))
        batch.current = null;
      if (!ctrl.signal.aborted) setError(e);
    } finally {
      work("");
    }
  }
  function retry() {
    if (selectionError) {
      input.current?.click();
      return;
    }
    void submit();
  }
  return (
    <section
      id="upload"
      className={"paper upload " + (drag ? "drag" : "")}
      onDragOver={(e) => {
        e.preventDefault();
        if (e.dataTransfer.types.includes("Files")) setDrag(true);
      }}
      onDragLeave={(e) => {
        if (!e.currentTarget.contains(e.relatedTarget as Node)) setDrag(false);
      }}
      onDrop={(e) => {
        e.preventDefault();
        setDrag(false);
        void add(Array.from(e.dataTransfer.files));
      }}
    >
      <input
        ref={input}
        id="file-picker"
        hidden
        type="file"
        multiple
        disabled={!!busy}
        accept="video/mp4,video/webm"
        onChange={(e) => {
          void add(Array.from(e.target.files ?? []));
          e.target.value = "";
        }}
      />
      {!files.length ? (
        <button
          className="dropzone"
          disabled={!!busy}
          onClick={() => input.current?.click()}
        >
          <span className="upload-symbol">
            <CloudUpload size={29} />
          </span>
          <span className="drop-title">Drop your cooking videos here</span>
          <span className="muted">
            MP4 or WebM · One video or several clips
          </span>
          <span className="primary">
            <UploadIcon />
            {busy || "Choose videos"}
          </span>
          <span className="limits">{limits}</span>
        </button>
      ) : (
        <>
          <div className="flex items-center justify-between gap-2">
            <h2>
              {files.length} {files.length === 1 ? "video" : "clips"}
            </h2>
            <button
              className="outline"
              onClick={() => input.current?.click()}
              disabled={!!busy || files.length >= 10}
            >
              <Plus />
              Add clips
            </button>
          </div>
          {files.length > 1 && (
            <p className="muted">
              Arrange clips in cooking order. We’ll make one recipe.
            </p>
          )}
          <ol>
            {files.map((c, i) => (
              <li
                key={c.key}
                className="file"
                draggable={!busy}
                onDragStart={(e) =>
                  e.dataTransfer.setData("text/clip", String(i))
                }
                onDrop={(e) => {
                  const from = e.dataTransfer.getData("text/clip");
                  if (from) {
                    e.preventDefault();
                    e.stopPropagation();
                    move(Number(from), i);
                  }
                }}
              >
                {files.length > 1 && (
                  <>
                    <GripVertical size={14} />
                    <span className="mono">{i + 1}</span>
                  </>
                )}
                <img src={c.image} alt="" draggable={false} />
                <div className="flex-1 min-w-0">
                  <div className="truncate" title={c.file.name}>
                    {c.file.name}
                  </div>
                  <div className="mono flex gap-2">
                    {stamp(c.duration)}{" "}
                    {progress[i] !== undefined && <span>{progress[i]}%</span>}
                  </div>
                </div>
                {files.length > 1 && (
                  <>
                    <button
                      disabled={!!busy || i === 0}
                      aria-label={"Move clip " + (i + 1) + " up"}
                      onClick={() => move(i, i - 1)}
                    >
                      <ArrowUp />
                    </button>
                    <button
                      disabled={!!busy || i === files.length - 1}
                      aria-label={"Move clip " + (i + 1) + " down"}
                      onClick={() => move(i, i + 1)}
                    >
                      <ArrowDown />
                    </button>
                  </>
                )}
                <button
                  disabled={!!busy}
                  aria-label={"Remove clip " + (i + 1)}
                  onClick={() => {
                    reset();
                    setReview(false);
                    update(files.filter((f) => f !== c));
                  }}
                >
                  <X />
                </button>
              </li>
            ))}
          </ol>
          <span className="mono muted">
            {stamp(duration)} ·{" "}
            {(files.reduce((n, c) => n + c.file.size, 0) / 1048576).toFixed(1)}{" "}
            MB total
          </span>
        </>
      )}
      <Collapsible.Root open={showHint} onOpenChange={show}>
        <Collapsible.Trigger className="hint" disabled={!!busy}>
          {showHint ? <Minus /> : <Plus />}Add dish name (optional)
        </Collapsible.Trigger>
        <Collapsible.Content>
          <input
            type="text"
            placeholder="e.g. Gajar ka halwa"
            aria-label="Dish name"
            value={hint}
            disabled={!!busy}
            onChange={(e) => {
              reset();
              setHint(e.target.value);
            }}
          />
        </Collapsible.Content>
      </Collapsible.Root>
      {available && selected && (
        <label className="audio-consent">
          <input
            type="checkbox"
            checked={review}
            disabled={!!busy}
            onChange={(e) => {
              reset();
              setReview(e.target.checked);
            }}
          />
          <span>
            Recheck unclear amounts with Gemini
            <small>
              Send up to three audio excerpts of 10 seconds each to Google.
              Processing may occur outside India.
            </small>
          </span>
        </label>
      )}
      {import.meta.env.VITE_PROCESSING_NOTICE && (
        <p role="status" className="sample-note">
          {available && selected && (
            <label className="audio-consent">
              <input
                type="checkbox"
                checked={review}
                disabled={!!busy}
                onChange={(e) => {
                  reset();
                  setReview(e.target.checked);
                }}
              />
              <span>
                Recheck unclear amounts with Gemini
                <small>
                  Send up to three audio excerpts of 10 seconds each to Google.
                  Processing may occur outside India.
                </small>
              </span>
            </label>
          )}
          {import.meta.env.VITE_PROCESSING_NOTICE}
        </p>
      )}
      {preview && !!files.length && (
        <p className="sample-note">
          Local preview · Your clips stay on this device. Connect the recipe API
          to process them.
        </p>
      )}
      {!!files.length && (
        <button
          className="primary"
          disabled={!!busy || preview}
          onClick={submit}
        >
          {busy || "Create recipe"}
        </button>
      )}
      {!!error && <Failure error={error} retry={retry} demo={demo} />}
    </section>
  );
}

const stages = [
  "Uploaded",
  "Transcribing Hinglish",
  "Extracting cue keyframes",
  "Synthesizing steps",
  "Building index",
];
const indices: Record<string, number> = {
  UPLOADING: 0,
  QUEUED: 0,
  JOINING: 0,
  TRANSCRIBING: 1,
  EXTRACTING_FRAMES: 2,
  SYNTHESIZING: 3,
  INDEXING: 4,
};
export function Progress({
  status,
  detail,
  started,
}: {
  status: string;
  detail?: string;
  started: number;
}) {
  const [now, tick] = useState(Date.now());
  useEffect(() => {
    const t = setInterval(() => tick(Date.now()), 1000);
    return () => clearInterval(t);
  }, []);
  const active = indices[status] ?? 0;
  return (
    <section className="paper progress">
      <h2>Preparing your recipe</h2>
      <p>
        <span className="mono">{stamp((now - started) / 1000)}</span> ·
        Typically takes 2–4 minutes
      </p>
      <p className="muted">Longer videos can take more time.</p>
      <ol>
        {stages.map((s, i) => (
          <li className={i === active ? "active" : ""} key={s}>
            <span>{i < active ? <Check /> : i + 1}</span>
            {s}
          </li>
        ))}
      </ol>
      <p role="status">
        {detail ||
          (status === "QUEUED"
            ? "Preparing clips"
            : status === "JOINING"
              ? "Joining clips"
              : stages[active])}
      </p>
      <a href="#demo" target="_blank" rel="noreferrer">
        Explore the demo while this processes →
      </a>
    </section>
  );
}
