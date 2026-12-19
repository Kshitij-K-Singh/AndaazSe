// Development-only walkthrough for the supplied video. No model calls or cloud seed.
import type {
  Answer,
  Chat,
  Correction,
  Scaled,
  Cue,
  Ingredient,
  Ready,
  Step,
} from "./types";
const frame = (t: number) => "/.preview/" + t + ".jpg";
function cue(
  t: number,
  kind: string,
  quote: string,
  meaning: string,
  evidence: string,
  confidence: Cue["confidence"] = "high",
): Cue {
  return {
    timestamp_sec: t,
    frame_id: String(t),
    cue_type: kind,
    spoken_cue: quote,
    resolved_meaning: meaning,
    visual_observation: evidence,
    confidence,
  };
}
const cues = [
  cue(
    51,
    "quantity",
    "एक ग्लास यानी तीन सौ एमएल",
    "Use 300 ml of milk for one glass.",
    "The glass sits beside the grated carrots. The cook gives the exact volume.",
  ),
  cue(
    65,
    "quantity",
    "दो से तीन बड़े चम्मच",
    "Use 2–3 tablespoons of ghee.",
    "The small bowl holds the full amount. Start with two spoonfuls and check the coating.",
    "medium",
  ),
  cue(
    90,
    "technique",
    "घी को अच्छी तरह पिघल जाने दें",
    "Let the ghee melt completely before adding the carrots.",
    "The ghee forms a clear, golden pool across the base of the pan.",
  ),
  cue(
    116,
    "visual_doneness",
    "इसका कलर ऑरेंज होने लगा है",
    "Coat the shreds evenly until they turn orange.",
    "The spatula folds the bright carrots through the melted ghee.",
  ),
  cue(
    191,
    "visual_doneness",
    "गाजर है वो पूरा गल भी गए हैं",
    "Wait until the carrots are soft and reduced before adding milk.",
    "The shreds have collapsed into a smaller, deeper orange mound.",
  ),
  cue(
    258,
    "heat_or_timing",
    "अच्छी तरह दूध में पक गया है",
    "Check that the milk has cooked into the carrots.",
    "The mixture looks thick and moist, with no pool of milk around the edges.",
  ),
  cue(
    372,
    "visual_doneness",
    "अच्छे से बन चुका है",
    "Stop when the halwa holds together as you stir.",
    "The glossy mixture pulls away from the pan in soft clumps.",
    "medium",
  ),
];
function step(
  n: number,
  title: string,
  start: number,
  end: number,
  instruction: string,
  t: number,
  heat: string,
  visual: string,
  seconds?: number,
  warning?: string,
): Step {
  return {
    step_number: n,
    title,
    start_sec: start,
    end_sec: end,
    instruction,
    duration_timer_sec: seconds,
    timer_label: title,
    warning_tip: warning,
    sensory_checkpoint: {
      checkpoint_name: title,
      frame_id: String(t),
      timestamp_sec: t,
      heat_level: heat,
      visual_cue: visual,
    },
  };
}
const steps = [
  step(
    1,
    "Prepare the carrots and nuts",
    34,
    66,
    "Grate 1½ kg of carrots. Break the cashews and slice the almonds lengthwise.",
    65,
    "off",
    "Keep the shreds fine and even.",
  ),
  step(
    2,
    "Melt the ghee",
    66,
    94,
    "Heat a wide pan, lower the flame to medium and add 2–3 tablespoons of ghee.",
    90,
    "medium",
    cues[2].visual_observation,
  ),
  step(
    3,
    "Roast the carrots",
    94,
    198,
    "Fold the grated carrots into the ghee. Cook on medium for 20–25 minutes, then turn up the heat for 8–10 minutes while stirring.",
    191,
    "high",
    cues[4].visual_observation,
    1200,
    "Stir frequently so the carrots do not catch on the base.",
  ),
  step(
    4,
    "Simmer with milk",
    198,
    263,
    "Reduce the heat, stir in 300 ml of milk and cover. Cook for 20 minutes, checking and stirring between intervals.",
    258,
    "low",
    cues[5].visual_observation,
    1200,
  ),
  step(
    5,
    "Fold in sugar and nuts",
    263,
    325,
    "Mix in 200 g of sugar, then add the chopped cashews and almonds. Stir thoroughly and cover.",
    296,
    "low",
    "The mixture loosens as the sugar dissolves.",
  ),
  step(
    6,
    "Finish and serve",
    325,
    449,
    "Stir over medium heat for another 2–3 minutes. Serve warm with a few reserved nuts.",
    372,
    "medium",
    cues[6].visual_observation,
    150,
  ),
];
function amount(name: string, n: number, unit: string, t: number): Ingredient {
  return {
    name,
    estimated_quantity: n,
    unit,
    display_amount: n + " " + unit,
    is_vague_estimate: false,
    quantity_source: "spoken",
    timestamp_sec: t,
  };
}
const ingredients = [
  amount("Carrots", 1.5, "kg", 35),
  amount("Milk", 300, "ml", 51),
  amount("Sugar", 200, "g", 42),
  {
    ...amount("Ghee", 2, "tbsp", 65),
    quantity_max: 3,
    display_amount: "2–3 tbsp",
  },
  amount("Cashews", 25, "g", 54),
  amount("Almonds", 25, "g", 59),
];
export const demo: Ready = {
  recipe_id: "demo",
  status: "READY",
  video_playback_url: "/.preview/playback.mp4",
  frame_urls_map: Object.fromEntries(
    [30, 51, 65, 90, 116, 150, 191, 204, 258, 296, 346, 372, 430].map((t) => [
      t,
      frame(t),
    ]),
  ),
  structured_recipe: {
    dish_name: "Dadi’s Gajar Ka Halwa",
    base_servings: 4,
    total_estimated_minutes: 60,
    languages_detected: ["hi-IN", "en-IN"],
    ingredients,
    steps,
    vague_cue_resolutions: cues,
  },
};
export function scaleSample(n: number) {
  const scaled = (v: number) => Math.round(((v * n) / 4) * 100) / 100;
  return ingredients.map((i) => ({
    ...i,
    display_amount:
      (i.name === "Ghee"
        ? scaled(2) + "–" + scaled(3)
        : scaled(i.estimated_quantity!)) +
      " " +
      i.unit,
  }));
}
export function sampleView(n: number, edits: Correction[] = []): Scaled {
  const rows: Ingredient[] = scaleSample(n);
  const updated = structuredClone(steps);
  const adjusted = structuredClone(cues);
  // Reproduce the two ambiguous phrases in the halwa transcript benchmark.
  for (const index of [1, 3]) {
    rows[index] = {
      ...rows[index],
      estimated_quantity: null,
      quantity_max: null,
      unit: null,
      quantity_source: "unknown",
      confidence: "low",
      display_amount: "Confirm amount",
      ...(index === 3
        ? { spoon_count: 2, spoon_max: 3 }
        : { suggested_ml: 300 }),
    };
  }
  for (const edit of edits) {
    const row = rows[edit.index];
    if (!row) continue;
    const format = (q: number) => Number(((q * n) / 4).toFixed(2));
    const display =
      format(edit.quantity) +
      (edit.maximum ? "–" + format(edit.maximum) : "") +
      " " +
      edit.unit;
    rows[edit.index] = {
      ...row,
      display_amount: display,
      estimated_quantity: format(edit.quantity),
      quantity_max: edit.maximum ? format(edit.maximum) : null,
      unit: edit.unit,
      quantity_source: "confirmed",
    };
  }
  const [carrots, milk, sugar, ghee, cashews, almonds] = rows.map((i) =>
    i.quantity_source === "unknown" ? "[confirm amount]" : i.display_amount,
  );
  updated[0].instruction = updated[0].instruction.replace("1½ kg", carrots);
  updated[1].instruction = updated[1].instruction.replace(
    "2–3 tablespoons",
    ghee,
  );
  updated[3].instruction = updated[3].instruction.replace("300 ml", milk);
  updated[4].instruction = updated[4].instruction
    .replace("200 g", sugar)
    .replace(
      "the chopped cashews and almonds",
      cashews + " of chopped cashews and " + almonds + " of almonds",
    );
  adjusted[0] = {
    ...adjusted[0],
    spoken_cue: "दूध मैंने लिया है एक ग्लास",
    resolved_meaning:
      rows[1].quantity_source === "unknown"
        ? "Confirm how much milk the glass holds."
        : "Use " + milk + " of milk.",
    visual_observation: "The cook holds up a glass of milk.",
    confidence: rows[1].quantity_source === "unknown" ? "low" : "high",
  };
  adjusted[1] = {
    ...adjusted[1],
    spoken_cue: "घी मैंने लिया है 2 से 3 चम्मच",
    resolved_meaning:
      rows[3].quantity_source === "unknown"
        ? "Confirm the size of the spoon."
        : "Use " + ghee + " of ghee.",
    visual_observation: "The cook holds a small bowl of ghee.",
    confidence: rows[3].quantity_source === "unknown" ? "low" : "high",
  };
  return { ingredients: rows, steps: updated, cues: adjusted };
}

export function previewRecipe(): Ready {
  const view = sampleView(4);
  return {
    ...demo,
    stage_started_at: "preview",
    structured_recipe: {
      ...demo.structured_recipe,
      ingredients: view.ingredients,
      steps: view.steps!,
      vague_cue_resolutions: view.cues!,
    },
  };
}
export function reply({
  corrections,
  message,
  current_step_number,
  chat_history,
}: Chat): Answer {
  const steps = sampleView(4, corrections).steps!;
  const q = message.toLowerCase();
  const n = Number(q.match(/\d+/)?.[0] || 6);
  const response: Answer = { answer: "", citations: [], tools_used: [] };
  if (
    /allerg|allergy|एलर्जी|intoleran|nut[- ]free|dairy[- ]free/i.test(
      [
        message,
        ...chat_history.filter((t) => t.role === "user").map((t) => t.content),
      ].join(" "),
    )
  )
    return {
      ...response,
      answer:
        "I can’t verify allergy safety or cross-contact from this video. Check labels and preparation with the cook.",
    };
  if (/scale|servings|people/.test(q) && n > 0) {
    response.answer =
      "For " +
      n +
      " servings, use " +
      sampleView(n, corrections)
        .ingredients.map((i) => i.display_amount + " " + i.name.toLowerCase())
        .join(", ") +
      ".";
    response.tools_used = ["scale_ingredients"];
  } else if (/khoya|mawa/.test(q)) {
    response.answer =
      "This version uses milk and skips khoya. In a recipe that calls for it, milk powder with ghee gives a similar richness but less caramel flavor.";
    response.tools_used = ["suggest_ingredient_substitution"];
  } else {
    const step = /ghee/.test(q)
      ? steps[1]
      : /before|carrot|roast/.test(q)
        ? steps[2]
        : /milk/.test(q)
          ? steps[3]
          : /sugar|nuts/.test(q)
            ? steps[4]
            : /finish|done/.test(q)
              ? steps[5]
              : /step|timer/.test(q)
                ? steps[(current_step_number ?? 1) - 1]
                : undefined;
    if (!step)
      return {
        ...response,
        answer:
          "This local preview covers the suggested questions, cooking steps and serving sizes. Open a step to see its evidence.",
      };
    const cp = step.sensory_checkpoint!;
    response.answer = cp.visual_cue + " " + step.instruction;
    response.citations = [
      {
        timestamp_sec: cp.timestamp_sec,
        frame_url: frame(cp.timestamp_sec),
        excerpt: step.title,
      },
    ];
    response.tools_used = ["get_step_details"];
    if (step.duration_timer_sec)
      response.suggested_timer = {
        label: step.title,
        seconds: step.duration_timer_sec,
      };
  }
  return response;
}
