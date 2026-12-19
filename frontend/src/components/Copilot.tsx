import { useState, useEffect, useRef } from "react";
import { Dialog } from "radix-ui";
import { motion } from "framer-motion";
import { ArrowUp, ArrowUpRight, Clock3, MessageSquare, X } from "lucide-react";
import { ApiError, chat, describe, preview } from "../api/client";
import {
  stamp,
  type Answer,
  type Edits,
  type Seek,
  type Timer,
  type Turn,
} from "../api/types";

type Props = {
  id: string;
  guided?: boolean;
  edits: Edits;
  open: boolean;
  setOpen: (v: boolean) => void;
  time: number;
  step?: number;
  start: (timer: Timer) => void;
  seek: Seek;
};
type Exchange = { question: string; reply: Answer };
function inline(text: string, seek: Seek) {
  return text.split(/(\[\d{2}:[0-5]\d\])/).map((part, i) => {
    if (i % 2 === 0) return part;
    const [minutes, seconds] = part.slice(1, -1).split(":").map(Number);
    return (
      <button
        key={i}
        className="chip"
        onClick={() => seek(minutes * 60 + seconds)}
      >
        {part}
      </button>
    );
  });
}
export function Copilot({
  id,
  guided,
  edits,
  open,
  setOpen,
  time,
  step,
  start,
  seek,
}: Props) {
  const [history, setHistory] = useState<Exchange[]>([]);
  const [draft, edit] = useState(""),
    [pending, send] = useState(""),
    [error, setError] = useState<unknown>();
  const [context, setContext] = useState(true);
  const controller = useRef<AbortController | null>(null);
  const scroll = useRef<HTMLDivElement>(null);
  const input = useRef<HTMLTextAreaElement>(null);
  useEffect(() => () => controller.current?.abort(), []);
  useEffect(() => {
    if (open)
      requestAnimationFrame(() => {
        if (scroll.current)
          scroll.current.scrollTop = scroll.current.scrollHeight;
      });
  }, [open, history, pending]);
  function jump(t: number) {
    seek(t);
    setOpen(false);
  }
  async function ask(text: string) {
    const question = text.trim();
    if (!question || pending) return;
    setError(undefined);
    edit("");
    send(question);
    const ctrl = new AbortController();
    controller.current = ctrl;
    const turns: Turn[] = history.slice(-3).flatMap((e) => [
      { role: "user" as const, content: e.question },
      { role: "assistant" as const, content: e.reply.answer.slice(0, 2000) },
    ]);
    try {
      const reply = await chat(
        id,
        {
          ...edits,
          message: question,
          chat_history: turns,
          ...(context
            ? { current_video_sec: time, current_step_number: step }
            : {}),
        },
        ctrl.signal,
      );
      setHistory((old) => [...old, { question, reply }]);
    } catch (e) {
      edit(question);
      setError(e);
    } finally {
      send("");
      requestAnimationFrame(() => input.current?.focus());
    }
  }
  const prompts =
    id === "demo"
      ? [
          "How should the carrots look before adding milk?",
          "Scale this for 6 people",
          "What can I use instead of khoya?",
        ]
      : [
          "What should I look for at this step?",
          "Scale this for 6 people",
          "Which step needs a timer?",
        ];
  return (
    <Dialog.Root open={open} onOpenChange={setOpen}>
      <Dialog.Portal>
        <Dialog.Overlay className="veil" />
        <Dialog.Content asChild aria-describedby={undefined}>
          <motion.section
            className="drawer"
            initial={{ x: "100%" }}
            animate={{ x: 0 }}
            transition={{ type: "spring", stiffness: 320, damping: 32 }}
          >
            <header className="flex items-center gap-3">
              <MessageSquare />
              <Dialog.Title>Cooking Copilot</Dialog.Title>
              <Dialog.Close aria-label="Close Copilot" className="ml-auto">
                <X />
              </Dialog.Close>
            </header>
            <div className="conversation" ref={scroll} aria-live="polite">
              {guided && (
                <p className="sample-note">
                  Guided demo · Answers come from the annotated recipe and
                  cooking tools. Try a suggested question or a step number.
                </p>
              )}
              {preview && (
                <p className="sample-note">Local preview · Sample answers</p>
              )}
              {!history.length && !pending && (
                <div className="starters">
                  <h3>What would you like to know?</h3>
                  {prompts.map((q) => (
                    <button key={q} onClick={() => ask(q)}>
                      {q}
                      <ArrowUpRight />
                    </button>
                  ))}
                </div>
              )}
              {history.map(({ question, reply }, index) => (
                <section key={index}>
                  <div className="question">
                    <span className="micro">You</span>
                    <p>{question}</p>
                  </div>
                  <div className="reply">
                    <p>{inline(reply.answer, jump)}</p>
                    {reply.citations.map((c, i) => (
                      <button
                        className="citation"
                        key={i}
                        onClick={() => jump(c.timestamp_sec)}
                      >
                        {c.frame_url && <img src={c.frame_url} alt="" />}
                        <span>
                          <b className="mono">[{stamp(c.timestamp_sec)}]</b>{" "}
                          {c.excerpt}
                        </span>
                      </button>
                    ))}
                    {reply.suggested_timer && (
                      <button
                        className="outline"
                        onClick={() => {
                          start(reply.suggested_timer!);
                          setOpen(false);
                        }}
                      >
                        <Clock3 /> Start timer · {reply.suggested_timer.label} (
                        {stamp(reply.suggested_timer.seconds)})
                      </button>
                    )}
                    {!!reply.tools_used.length && (
                      <div className="trace mono">
                        Tools · {reply.tools_used.join(", ")}
                      </div>
                    )}
                  </div>
                </section>
              ))}
              {pending && (
                <>
                  <div className="question">{pending}</div>
                  <p className="reply">Checking the recipe…</p>
                </>
              )}
              {!!error && (
                <p
                  className={
                    "alert " +
                    (error instanceof ApiError && error.status === 429
                      ? "quota"
                      : "")
                  }
                  role="alert"
                >
                  {describe(error)}
                </p>
              )}
            </div>
            <form
              onSubmit={(e) => {
                e.preventDefault();
                void ask(draft);
              }}
            >
              {context && (
                <button
                  type="button"
                  className="chip mb-3"
                  aria-label="Remove playback context"
                  onClick={() => setContext(false)}
                >
                  Viewing {step ? "step " + step + " · " : ""}
                  {stamp(time)} <X size={14} />
                </button>
              )}
              <div className="composer">
                <textarea
                  rows={1}
                  ref={input}
                  aria-label="Ask Copilot"
                  placeholder="Ask about this recipe…"
                  maxLength={1000}
                  value={draft}
                  disabled={!!pending}
                  onChange={(e) => edit(e.target.value)}
                  onKeyDown={(e) => {
                    if (
                      e.key === "Enter" &&
                      !e.shiftKey &&
                      !e.nativeEvent.isComposing
                    ) {
                      e.preventDefault();
                      void ask(draft);
                    }
                  }}
                />
                <button
                  className="primary"
                  disabled={!draft.trim() || !!pending}
                  aria-label="Send message"
                >
                  <ArrowUp />
                </button>
              </div>
            </form>
          </motion.section>
        </Dialog.Content>
      </Dialog.Portal>
    </Dialog.Root>
  );
}
