import type { Answer, Chat, Edits, Scaled, RecordData } from "./types";

const base = import.meta.env.VITE_API_URL?.replace(/\/$/, "") ?? "";
export const preview = import.meta.env.DEV && !base;
export class ApiError extends Error {
  status: number;
  constructor(message: string, status = 0) {
    super(message);
    this.status = status;
  }
}
export function describe(err: unknown) {
  if (err instanceof TypeError)
    return "Could not reach the recipe service. Check your connection and try again.";
  if (err instanceof DOMException && err.name === "TimeoutError")
    return "The recipe service took too long to respond. Please try again.";
  return err instanceof Error ? err.message : "Please try again.";
}

function session() {
  let id = localStorage.getItem("andaaz.session");
  if (!id) {
    id = crypto.randomUUID();
    localStorage.setItem("andaaz.session", id);
  }
  return id;
}
const sessionId = session();
async function call<T>(
  path: string,
  body?: unknown,
  signal?: AbortSignal,
): Promise<T> {
  const headers: Record<string, string> = { "X-Session-Id": sessionId };
  if (body !== undefined) headers["Content-Type"] = "application/json";
  const timeout = AbortSignal.timeout(30000);
  const response = await fetch(base + "/recipes/" + path, {
    headers,
    method: body === undefined ? "GET" : "POST",
    body: JSON.stringify(body),
    signal: signal ? AbortSignal.any([timeout, signal]) : timeout,
  });
  const data = await response.json().catch(() => null);
  if (response.status === 429)
    throw new ApiError(
      data?.error === "quota_exceeded"
        ? data.message
        : "Too many requests. Please wait a moment and try again.",
      429,
    );
  if (!response.ok || !data)
    throw new ApiError(
      data?.message ?? "The recipe service is unavailable. Please try again.",
      response.status,
    );
  return data;
}
export async function getRecipe(id: string, signal?: AbortSignal) {
  if (preview) {
    if (id !== "demo")
      throw new ApiError("Only the demo is available in local preview.");
    return (await import("./sample")).previewRecipe();
  }
  return call<RecordData>(encodeURIComponent(id), undefined, signal);
}
export async function scale(
  id: string,
  count: number,
  edits: Edits,
  signal?: AbortSignal,
): Promise<Scaled> {
  if (preview && id === "demo")
    return (await import("./sample")).sampleView(count, edits.corrections);
  return call<Scaled>(
    encodeURIComponent(id) + "/scale",
    { target_servings: count, ...edits },
    signal,
  );
}
export async function supportsAudioReview(signal: AbortSignal) {
  if (preview) return false;
  const res = await fetch(base + "/health", { signal });
  return res.ok && (await res.json()).audio_review === true;
}
export async function chat(id: string, body: Chat, signal: AbortSignal) {
  if (preview && id === "demo") return (await import("./sample")).reply(body);
  return call<Answer>(encodeURIComponent(id) + "/chat", body, signal);
}
export type Form = { url: string; fields: Record<string, string> };
type Upload = { upload: Form };
type Reservation = { recipe_id: string } & (Upload | { uploads: Upload[] });
export async function reserve(
  files: File[],
  hint: string,
  audioReview: boolean,
  signal: AbortSignal,
) {
  if (preview)
    throw new ApiError(
      "Local preview only. Connect the recipe API to process your clips, or open the demo.",
    );
  const clips = files.map((f) => ({
    filename: f.name,
    content_type: f.type,
    file_size_bytes: f.size,
  }));
  const data = await call<Reservation>(
    "upload-url",
    {
      ...(clips.length === 1 ? clips[0] : { clips }),
      ...(audioReview ? { audio_review: true } : {}),
      dish_hint: hint.trim() || undefined,
    },
    signal,
  );
  return {
    id: data.recipe_id,
    forms:
      "uploads" in data ? data.uploads.map((c) => c.upload) : [data.upload],
  };
}
export const processRecipe = (id: string, signal: AbortSignal) =>
  call<{ status: string }>(encodeURIComponent(id) + "/process", {}, signal);
export function sendFile(
  file: File,
  form: Form,
  progress: (percent: number) => void,
  signal: AbortSignal,
) {
  return new Promise<void>((resolve, reject) => {
    const xhr = new XMLHttpRequest();
    const fields = new FormData();
    for (const [key, value] of Object.entries(form.fields))
      fields.append(key, value);
    fields.append("file", file);
    xhr.open("POST", form.url);
    xhr.timeout = 15 * 60 * 1000;
    const abort = () => xhr.abort();
    signal.throwIfAborted();
    signal.addEventListener("abort", abort, { once: true });
    xhr.onloadend = () => signal.removeEventListener("abort", abort);
    xhr.upload.onprogress = (e) => {
      if (e.lengthComputable)
        progress(Math.min(99, Math.floor((e.loaded / e.total) * 100)));
    };
    const fail = () =>
      reject(
        new ApiError(
          "Upload failed for " + file.name + ". Please retry.",
          xhr.status,
        ),
      );
    xhr.onerror = xhr.ontimeout = xhr.onabort = fail;
    xhr.onload = () => {
      if (xhr.status >= 200 && xhr.status < 300) {
        progress(100);
        resolve();
      } else fail();
    };
    xhr.send(fields);
  });
}
