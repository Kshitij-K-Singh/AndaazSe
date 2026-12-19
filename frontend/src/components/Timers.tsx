import { useState, useEffect, useRef } from "react";
import { Pause, Play, RotateCcw, Timer as Clock, X } from "lucide-react";
import { stamp, type Timer } from "../api/types";

type Running = Timer & { id: number; end: number | null; remaining: number };
export function useTimers() {
  const [timers, set] = useState<Running[]>([]);
  const audio = useRef<AudioContext | null>(null);
  const counter = useRef(0);
  function start(timer: Timer) {
    if (window.AudioContext) {
      audio.current ??= new AudioContext();
      void audio.current.resume();
    }
    const id = ++counter.current;
    set((list) => [
      ...list,
      {
        ...timer,
        id,
        remaining: timer.seconds,
        end: Date.now() + 1000 * timer.seconds,
      },
    ]);
  }
  useEffect(
    () => () => {
      void audio.current?.close();
    },
    [],
  );
  useEffect(() => {
    if (!timers.some((t) => t.end)) return;
    const interval = setInterval(() => {
      const now = Date.now();
      const next = timers.map((t) =>
        t.end
          ? {
              ...t,
              remaining: Math.max(0, Math.ceil((t.end - now) / 1000)),
              end: t.end <= now ? null : t.end,
            }
          : t,
      );
      const ctx = audio.current;
      if (ctx && next.some((t, i) => !t.remaining && timers[i].remaining)) {
        const note = ctx.createOscillator(),
          gain = ctx.createGain();
        note.frequency.value = 784;
        gain.gain.value = 0.14;
        gain.gain.exponentialRampToValueAtTime(0.001, ctx.currentTime + 1.4);
        note.connect(gain).connect(ctx.destination);
        note.start();
        note.stop(ctx.currentTime + 1.4);
      }
      if (next.some((t, i) => t.remaining !== timers[i].remaining)) set(next);
    }, 250);
    return () => clearInterval(interval);
  }, [timers]);
  function update(id: number, change: Partial<Running>) {
    set((list) => list.map((t) => (t.id === id ? { ...t, ...change } : t)));
  }
  const dock = timers.map((t) => (
    <div className="timer paper" key={t.id}>
      <Clock />
      <span className="flex-1">{t.label}</span>
      <b className="mono">{t.remaining ? stamp(t.remaining) : "Done"}</b>
      {t.remaining > 0 && (
        <button
          aria-label={t.end ? "Pause" : "Resume"}
          onClick={() =>
            update(t.id, {
              end: t.end ? null : Date.now() + t.remaining * 1000,
            })
          }
        >
          {t.end ? <Pause /> : <Play />}
        </button>
      )}
      <button
        aria-label="Reset timer"
        onClick={() => update(t.id, { remaining: t.seconds, end: null })}
      >
        <RotateCcw />
      </button>
      <button
        aria-label="Remove timer"
        onClick={() => set((list) => list.filter((x) => x.id !== t.id))}
      >
        <X />
      </button>
    </div>
  ));
  return { start, dock };
}
