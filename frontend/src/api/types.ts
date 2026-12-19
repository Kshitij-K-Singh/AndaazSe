export type Cue = {
  spoken_cue: string;
  cue_type: string;
  resolved_meaning: string;
  visual_observation: string;
  confidence: "high" | "medium" | "low";
  timestamp_sec: number;
  frame_id: string;
};
export type Checkpoint = {
  checkpoint_name: string;
  visual_cue: string;
  texture_or_aroma_cue?: string | null;
  heat_level: string;
  timestamp_sec: number;
  frame_id: string;
};
export type Step = {
  step_number: number;
  title: string;
  instruction: string;
  start_sec: number;
  end_sec: number;
  duration_timer_sec?: number | null;
  timer_label?: string | null;
  warning_tip?: string | null;
  sensory_checkpoint?: Checkpoint | null;
};
export type Ingredient = {
  name: string;
  display_amount: string;
  quantity_source?:
    "spoken" | "visual" | "audio" | "confirmed" | "unknown" | null;
  suggested_ml?: number | null;
  spoon_count?: number | null;
  spoon_max?: number | null;
  quantity_max?: number | null;
  confidence?: "high" | "medium" | "low";
  estimated_quantity?: number | null;
  unit?: string | null;
  is_vague_estimate: boolean;
  timestamp_sec: number;
  note?: string;
};
export type Recipe = {
  dish_name: string;
  base_servings: number;
  total_estimated_minutes: number;
  languages_detected: string[];
  ingredients: Ingredient[];
  steps: Step[];
  vague_cue_resolutions: Cue[];
};
export type RecordData = {
  recipe_id: string;
  stage_started_at?: string;
  demo_credit?: string | null;
  guided_demo?: boolean;
  status: string;
  status_detail?: string;
  error_message?: string;
  video_playback_url: string | null;
  clip_start_seconds?: number[];
  frame_urls_map: Record<string, string>;
  structured_recipe: Recipe | null;
};
export type Ready = RecordData & {
  structured_recipe: Recipe;
  video_playback_url: string;
};
export type Timer = { label: string; seconds: number };
export type Answer = {
  answer: string;
  citations: {
    timestamp_sec: number;
    frame_url?: string | null;
    excerpt: string;
  }[];
  suggested_timer?: Timer | null;
  tools_used: string[];
};
export type Turn = { role: "user" | "assistant"; content: string };
export type Correction = {
  index: number;
  quantity: number;
  maximum?: number;
  unit: string;
};
export type Edits = { corrections?: Correction[]; revision?: string };
export type Scaled = {
  ingredients: Ingredient[];
  steps?: Step[];
  cues?: Cue[];
  step_amounts?: Record<number, string[]>;
};
export type Chat = Edits & {
  message: string;
  chat_history: Turn[];
  current_step_number?: number;
  current_video_sec?: number;
};
export type Seek = (time: number) => void;
export function stamp(t: number) {
  const seconds = Math.max(0, Math.floor(t));
  return [Math.floor(seconds / 60), seconds % 60]
    .map((n) => String(n).padStart(2, "0"))
    .join(":");
}
