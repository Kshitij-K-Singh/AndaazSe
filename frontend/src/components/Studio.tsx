import { useEffect, useState, useRef } from "react";
import { Tabs, Tooltip } from "radix-ui";
import { motion } from "framer-motion";
import { Minus, Plus, Timer as Clock, UsersRound } from "lucide-react";
import { AmountEditor } from "./AmountEditor";
import {
  stamp,
  type Correction,
  type Scaled,
  type Ready,
  type Seek,
  type Timer,
} from "../api/types";
import { describe, preview, scale } from "../api/client";
import { Decoder, Frame } from "./Decoder";
import { useTimers } from "./Timers";
import { Copilot } from "./Copilot";

function Steps({
  data,
  amounts,
  time,
  seek,
  start,
}: {
  data: Ready;
  amounts?: Scaled["step_amounts"];
  time: number;
  seek: Seek;
  start: (timer: Timer) => void;
}) {
  return (
    <div className="stack">
      {data.structured_recipe.steps.map((s) => {
        const cp = s.sensory_checkpoint;
        return (
          <article
            key={s.step_number}
            className={
              "paper step " +
              (time >= s.start_sec && time < s.end_sec ? "current" : "")
            }
          >
            <div className="flex items-center flex-wrap gap-3">
              <span className="step-no mono">
                {String(s.step_number).padStart(2, "0")}
              </span>
              <h3>{s.title}</h3>
              <button
                className="chip ml-auto"
                onClick={() => seek(s.start_sec)}
              >
                {stamp(s.start_sec)} – {stamp(s.end_sec)}
              </button>
            </div>
            <p>{s.instruction}</p>
            {amounts?.[s.step_number]?.map((label, i) => (
              <span key={i} className="chip">
                {label}
              </span>
            ))}
            {s.duration_timer_sec && (
              <button
                className="outline"
                onClick={() =>
                  start({
                    label: s.timer_label || s.title,
                    seconds: s.duration_timer_sec!,
                  })
                }
              >
                <Clock />
                Start timer · {stamp(s.duration_timer_sec)}
              </button>
            )}
            {s.warning_tip && <p className="warning">{s.warning_tip}</p>}
            {cp && (
              <div className="checkpoint">
                <Frame
                  url={data.frame_urls_map[cp.frame_id]}
                  time={cp.timestamp_sec}
                  quote={cp.checkpoint_name}
                  observation={cp.visual_cue}
                  seek={seek}
                />
                <div>
                  <span className={"micro " + cp.heat_level}>
                    {cp.heat_level === "medium" ? "med" : cp.heat_level} heat
                  </span>
                  <p>
                    {cp.visual_cue} {cp.texture_or_aroma_cue}
                  </p>
                </div>
              </div>
            )}
          </article>
        );
      })}
    </div>
  );
}

function Ingredients({
  data,
  seek,
  onServings,
  edits,
  updateView,
}: {
  data: Ready;
  seek: Seek;
  onServings: (n: number) => void;
  edits: Correction[];
  updateView: (scaled: Scaled, edits: Correction[]) => void;
}) {
  const recipe = data.structured_recipe;
  const [n, change] = useState(recipe.base_servings);
  const [items, setItems] = useState(recipe.ingredients);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");
  const storageKey = "andaaz.amounts." + data.recipe_id;
  const revision = data.stage_started_at ?? "preview";
  const controller = useRef<AbortController | null>(null);
  async function apply(count: number, changes: Correction[], saving = false) {
    controller.current?.abort();
    const ctrl = new AbortController();
    controller.current = ctrl;
    if (!saving) setBusy(true);
    setError("");
    try {
      const scaled =
        !changes.length && count === recipe.base_servings
          ? { ingredients: recipe.ingredients }
          : await scale(
              data.recipe_id,
              count,
              changes.length ? { corrections: changes, revision } : {},
              ctrl.signal,
            );
      if (ctrl.signal.aborted) return;
      if (saving) {
        if (changes.length)
          localStorage.setItem(
            storageKey,
            JSON.stringify({ revision, changes }),
          );
        else localStorage.removeItem(storageKey);
      }
      setItems(scaled.ingredients);
      onServings(count);
      updateView(scaled, changes);
      change(count);
    } catch (e) {
      if (ctrl.signal.aborted) return;
      if (saving) throw Error(describe(e));
      setError(describe(e));
    } finally {
      if (!ctrl.signal.aborted) setBusy(false);
    }
  }
  useEffect(() => {
    let stored: Correction[] = [];
    try {
      const entry = JSON.parse(localStorage.getItem(storageKey) ?? "null");
      if (entry?.revision === revision && Array.isArray(entry.changes))
        stored = entry.changes;
    } catch {
      /* Ignore a malformed browser entry. */
    }
    if (stored.length) void apply(recipe.base_servings, stored);
    return () => controller.current?.abort();
  }, [storageKey, revision]);
  function save(index: number, edit?: Correction) {
    const changes = edits.filter((c) => c.index !== index);
    if (edit) changes.push(edit);
    return apply(n, changes, true);
  }
  return (
    <div className="paper ingredients">
      <div className="flex items-center gap-2">
        <UsersRound />
        <h3>Servings</h3>
        <div className="stepper ml-auto">
          <button
            disabled={busy || n <= 1}
            aria-label="Decrease servings"
            onClick={() => void apply(n - 1, edits)}
          >
            <Minus />
          </button>
          <span className="mono">{n}</span>
          <button
            aria-label="Increase servings"
            disabled={busy}
            onClick={() => void apply(n + 1, edits)}
          >
            <Plus />
          </button>
        </div>
      </div>
      {error && (
        <div role="alert" className="alert">
          {error}{" "}
          <button onClick={() => void apply(recipe.base_servings, edits)}>
            Reset servings
          </button>
        </div>
      )}
      <ul aria-busy={busy} className={busy ? "opacity-50" : ""}>
        {items.map((i, index) => (
          <li key={index}>
            <label>
              <input type="checkbox" />
              <span>{i.name}</span>
            </label>
            {i.note && (
              <span className="micro">
                {i.note === "taste and adjust" ? "Taste & adjust" : i.note}
              </span>
            )}
            {(i.is_vague_estimate || i.quantity_source) && (
              <button className="chip" onClick={() => seek(i.timestamp_sec)}>
                {i.quantity_source === "unknown"
                  ? "Check video"
                  : i.quantity_source === "confirmed"
                    ? "Your amount"
                    : i.quantity_source === "audio"
                      ? "Audio estimate"
                      : i.quantity_source === "spoken"
                        ? "Spoken"
                        : "Visual est."}{" "}
                · {stamp(i.timestamp_sec)}
              </button>
            )}
            {busy ? (
              <span className="mono ml-auto">—</span>
            ) : (
              <AmountEditor
                original={recipe.ingredients[index]}
                index={index}
                display={
                  i.quantity_source === "unknown"
                    ? "Confirm amount"
                    : i.display_amount
                }
                servings={recipe.base_servings}
                edit={edits.find((c) => c.index === index)}
                save={(edit) => save(index, edit)}
              />
            )}
          </li>
        ))}
      </ul>
    </div>
  );
}

function Rail({
  data,
  duration,
  time,
  seek,
}: {
  data: Ready;
  duration: number;
  time: number;
  seek: Seek;
}) {
  const recipe = data.structured_recipe;
  const events = [
    ...recipe.vague_cue_resolutions.map((c) => ({
      ...c,
      label: c.spoken_cue,
      kind: "cue",
    })),
    ...recipe.steps.flatMap((s) =>
      s.sensory_checkpoint
        ? [
            {
              ...s.sensory_checkpoint,
              label: s.sensory_checkpoint.visual_cue,
              kind: "check",
            },
          ]
        : [],
    ),
  ];
  const pos = (t: number) => Math.min(100, (t / duration) * 100) + "%";
  return (
    <Tooltip.Provider delayDuration={120}>
      <div className="rail" aria-label="Video markers">
        <div className="rail-base">
          <div style={{ width: pos(time) }} />
        </div>
        {events.map((e, i) => (
          <Tooltip.Root key={i}>
            <Tooltip.Trigger
              className={"tick " + e.kind}
              style={{ left: pos(e.timestamp_sec) }}
              aria-label={stamp(e.timestamp_sec) + " " + e.label}
              onClick={() => seek(e.timestamp_sec)}
            />
            <Tooltip.Portal>
              <Tooltip.Content
                sideOffset={6}
                className="tip"
                collisionPadding={10}
              >
                {data.frame_urls_map[e.frame_id] && (
                  <img src={data.frame_urls_map[e.frame_id]} alt="" />
                )}
                <span className="mono">{stamp(e.timestamp_sec)}</span> {e.label}
              </Tooltip.Content>
            </Tooltip.Portal>
          </Tooltip.Root>
        ))}
      </div>
      <div className="legend">
        <span className="mono">
          {stamp(time)} / {stamp(duration)}
        </span>
        <span className="ml-auto">Spoken cue</span>
        <span>Checkpoint</span>
      </div>
    </Tooltip.Provider>
  );
}
const tabs = ["Andaaz Se Decoder", "Steps & Checkpoints", "Ingredients"];
export function Studio({
  data,
  open,
  setOpen,
  onServings,
}: {
  data: Ready;
  open: boolean;
  setOpen: (v: boolean) => void;
  onServings: (n: number) => void;
}) {
  const recipe = data.structured_recipe;
  const [edits, setEdits] = useState<Correction[]>([]);
  const [view, setView] = useState<Scaled>();
  const displayData = view?.steps
    ? {
        ...data,
        structured_recipe: {
          ...recipe,
          steps: view.steps,
          vague_cue_resolutions: view.cues ?? recipe.vague_cue_resolutions,
        },
      }
    : data;
  const video = useRef<HTMLVideoElement>(null);
  const [time, setTime] = useState(0),
    [duration, setDuration] = useState(0),
    [failed, setFailed] = useState(false);
  const [tab, select] = useState(tabs[0]);
  const { start, dock } = useTimers();
  function seek(t: number) {
    if (video.current) video.current.currentTime = t;
    setTime(t);
  }
  const current = recipe.steps.find(
    (s) => time >= s.start_sec && time < s.end_sec,
  )?.step_number;
  return (
    <main className="studio">
      <h1 className="mobile-name">{recipe.dish_name}</h1>
      <aside>
        <div className="media">
          <video
            controls
            playsInline
            preload="metadata"
            ref={video}
            src={data.video_playback_url}
            poster={preview ? data.frame_urls_map["30"] : undefined}
            onError={() => setFailed(true)}
            onDurationChange={(e) => {
              if (Number.isFinite(e.currentTarget.duration))
                setDuration(e.currentTarget.duration);
            }}
            onTimeUpdate={(e) => setTime(e.currentTarget.currentTime)}
          />
          {failed && (
            <p role="alert" className="alert">
              {preview ? (
                "Local video unavailable. Check gajarkahalwa.mp4 in the project root and restart the preview."
              ) : (
                <>
                  Video unavailable.{" "}
                  <button onClick={() => location.reload()}>
                    Refresh video link
                  </button>
                </>
              )}
            </p>
          )}
          <Rail
            data={data}
            time={time}
            duration={duration || recipe.steps.at(-1)?.end_sec || 1}
            seek={seek}
          />
        </div>
        <div className="chapters">
          {data.clip_start_seconds?.map((t, i) => (
            <button key={i} className="chip" onClick={() => seek(t)}>
              Clip {i + 1} · {stamp(t)}
            </button>
          ))}
        </div>
        {dock}
        {data.demo_credit && (
          <p className="sample-note">
            {data.demo_credit}
            {data.guided_demo && " · Manually annotated"}
          </p>
        )}
        {preview && (
          <p className="sample-note">
            Local sample · Kabita’s Kitchen video · Manually annotated
          </p>
        )}
      </aside>
      <Tabs.Root value={tab} onValueChange={select} className="workspace">
        <Tabs.List aria-label="Recipe sections" className="tabs">
          {tabs.map((label) => (
            <Tabs.Trigger key={label} value={label}>
              {label}
              {tab === label && (
                <motion.span
                  layoutId="studio-tab-indicator"
                  transition={{ type: "spring", stiffness: 400, damping: 35 }}
                />
              )}
            </Tabs.Trigger>
          ))}
        </Tabs.List>
        <Tabs.Content value={tabs[0]}>
          <Decoder
            cues={displayData.structured_recipe.vague_cue_resolutions}
            frames={data.frame_urls_map}
            time={time}
            seek={seek}
          />
        </Tabs.Content>
        <Tabs.Content value={tabs[1]}>
          <Steps
            data={displayData}
            amounts={view?.step_amounts}
            time={time}
            start={start}
            seek={seek}
          />
        </Tabs.Content>
        <Tabs.Content value={tabs[2]} forceMount hidden={tab !== tabs[2]}>
          <Ingredients
            edits={edits}
            updateView={(scaled, changes) => {
              setView(scaled);
              setEdits(changes);
            }}
            data={data}
            seek={seek}
            onServings={onServings}
          />
        </Tabs.Content>
      </Tabs.Root>
      <Copilot
        key={JSON.stringify(edits)}
        edits={
          edits.length
            ? {
                corrections: edits,
                revision: data.stage_started_at ?? "preview",
              }
            : {}
        }
        id={data.recipe_id}
        guided={data.guided_demo}
        open={open}
        setOpen={setOpen}
        time={time}
        step={current}
        start={start}
        seek={seek}
      />
    </main>
  );
}
