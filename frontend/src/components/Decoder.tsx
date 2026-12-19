import { Dialog } from "radix-ui";
import { ArrowUpRight, Maximize2, Play, X } from "lucide-react";
import { motion } from "framer-motion";
import { stamp, type Cue, type Seek } from "../api/types";

type FrameProps = {
  url?: string;
  time: number;
  quote: string;
  observation: string;
  seek: Seek;
};

export function Frame({ url, time, quote, observation, seek }: FrameProps) {
  return (
    <div className="frame">
      <button
        type="button"
        className="frame-image"
        onClick={() => seek(time)}
        aria-label={"Seek video to " + stamp(time)}
      >
        {url && <img src={url} alt={observation} />}
        <span className="stamp">
          <Play size={11} fill="currentColor" />
          {stamp(time)}
        </span>
      </button>
      {url && (
        <Dialog.Root>
          <Dialog.Trigger
            className="expand"
            aria-label={"Expand frame at " + stamp(time)}
          >
            <Maximize2 size={14} />
          </Dialog.Trigger>
          <Dialog.Portal>
            <Dialog.Overlay className="veil" />
            <Dialog.Content className="lightbox" asChild>
              <motion.section
                initial={{ scale: 0.97, opacity: 0 }}
                animate={{ scale: 1, opacity: 1 }}
              >
                <img src={url} alt={observation} />
                <div className="p-5 grid gap-3 justify-items-start">
                  <Dialog.Title className="text-xl">{quote}</Dialog.Title>
                  <Dialog.Description>{observation}</Dialog.Description>
                  <Dialog.Close className="primary" onClick={() => seek(time)}>
                    Seek video · {stamp(time)}
                    <ArrowUpRight />
                  </Dialog.Close>
                </div>
                <Dialog.Close className="expand" aria-label="Close image">
                  <X />
                </Dialog.Close>
              </motion.section>
            </Dialog.Content>
          </Dialog.Portal>
        </Dialog.Root>
      )}
    </div>
  );
}

const types: Record<string, string> = {
  quantity: "Quantity",
  visual_doneness: "Doneness",
  heat_or_timing: "Heat & timing",
  technique: "Technique",
};
export function Decoder({
  cues,
  frames,
  time,
  seek,
}: {
  cues: Cue[];
  frames: Record<string, string>;
  time: number;
  seek: Seek;
}) {
  const ordered = [...cues].sort((a, b) => a.timestamp_sec - b.timestamp_sec);
  if (!ordered.length)
    return (
      <p className="paper p-6">
        No vague cues were found. Check the steps for cooking instructions.
      </p>
    );
  return (
    <motion.div
      className="stack"
      initial="hidden"
      animate="show"
      variants={{ show: { transition: { staggerChildren: 0.04 } } }}
    >
      {ordered.map((cue, index) => {
        const t = cue.timestamp_sec;
        const active =
          time >= t && time < (ordered[index + 1]?.timestamp_sec ?? Infinity);
        return (
          <motion.article
            key={index}
            variants={{
              hidden: { opacity: 0, y: 6 },
              show: { opacity: 1, y: 0, transition: { duration: 0.18 } },
            }}
            className={
              "paper cue " + cue.confidence + (active ? " current" : "")
            }
          >
            <Frame
              url={frames[cue.frame_id]}
              time={t}
              quote={cue.spoken_cue}
              observation={cue.visual_observation}
              seek={seek}
            />
            <div className="grid gap-2">
              <div className="tags">
                <span>{types[cue.cue_type] ?? cue.cue_type}</span>
                <span className={"confidence " + cue.confidence}>
                  {cue.confidence === "medium" ? "med" : cue.confidence} conf
                  {cue.confidence === "low" ? " · Confirm by eye" : ""}
                </span>
              </div>
              <h3>{cue.resolved_meaning}</h3>
              <q className="quote">{cue.spoken_cue}</q>
              <p>{cue.visual_observation}</p>
            </div>
          </motion.article>
        );
      })}
    </motion.div>
  );
}
