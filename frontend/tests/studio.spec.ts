import { expect, test, type Page, type TestInfo } from "@playwright/test";
import { execFileSync } from "node:child_process";
import { readFileSync } from "node:fs";
import { demo, scaleSample } from "../src/api/sample";
import { validate } from "../src/api/files";
import type { Chat } from "../src/api/types";

function clip(info: TestInfo, seconds = 12) {
  const path = info.outputPath("video.mp4");
  execFileSync("ffmpeg", [
    "-v",
    "error",
    "-f",
    "lavfi",
    "-i",
    "color=orange:s=160x90:r=2:d=" + seconds,
    "-c:v",
    "libx264",
    "-movflags",
    "+faststart",
    "-y",
    path,
  ]);
  return path;
}

function ready(id = "demo") {
  const recipe = structuredClone(demo);
  recipe.recipe_id = id;
  recipe.video_playback_url = "/video.mp4";
  recipe.clip_start_seconds = [0, 116];
  recipe.structured_recipe.vague_cue_resolutions[0].confidence = "low";
  recipe.structured_recipe.ingredients[0].is_vague_estimate = true;
  recipe.structured_recipe.ingredients[0].quantity_source = "visual";
  recipe.structured_recipe.ingredients[2].quantity_source = "unknown";
  for (const key of Object.keys(recipe.frame_urls_map))
    recipe.frame_urls_map[key] = "/halwa.webp";
  return recipe;
}

async function media(page: Page, info: TestInfo) {
  const bytes = readFileSync(clip(info, 452));
  // Seeking with metadata-only preload requires range responses.
  await page.route("**/video.mp4", (route) => {
    const range = route
      .request()
      .headers()
      .range?.match(/^bytes=(\d+)-(\d*)$/);
    if (!range) return route.fulfill({ body: bytes, contentType: "video/mp4" });
    const start = Number(range[1]),
      end = Math.min(Number(range[2] || bytes.length - 1), bytes.length - 1);
    return route.fulfill({
      status: 206,
      body: bytes.subarray(start, end + 1),
      contentType: "video/mp4",
      headers: {
        "accept-ranges": "bytes",
        "content-range": "bytes " + start + "-" + end + "/" + bytes.length,
      },
    });
  });
}

async function checkSeek(page: Page, seconds: number) {
  await expect
    .poll(() =>
      page
        .locator("video")
        .evaluate((v) => (v as HTMLVideoElement).currentTime),
    )
    .toBe(seconds);
}

test.beforeEach(async ({ page, baseURL }) => {
  // Only allow requests to the local test server or more specific mocked routes.
  await page.route("**/*", (route) =>
    route
      .request()
      .url()
      .startsWith(baseURL + "/")
      ? route.continue()
      : route.abort(),
  );
});

test("Decoder proof, clip chapters, step timers and serving adjustments", async ({
  page,
}, info) => {
  await media(page, info);
  await page.route("**/recipes/demo", (r) => r.fulfill({ json: ready() }));
  await page.route("**/recipes/demo/scale", (r) => {
    expect(r.request().postDataJSON()).toEqual({ target_servings: 5 });
    return r.fulfill({ json: { ingredients: scaleSample(5) } });
  });
  await page.goto("/");
  await page.getByRole("button", { name: /Try Demo/ }).click();
  await expect(
    page.getByRole("tab", { name: "Andaaz Se Decoder" }),
  ).toHaveAttribute("aria-selected", "true");
  await expect(page.getByText(/Confirm by eye/)).toBeVisible();
  await expect(page.getByRole("checkbox")).toHaveCount(0);
  await expect
    .poll(() =>
      page.locator("video").evaluate((v) => (v as HTMLVideoElement).duration),
    )
    .toBe(452);
  await page.getByLabel("Expand frame at 01:30").click();
  await page
    .getByRole("dialog")
    .getByText(/Seek video/)
    .click();
  await checkSeek(page, 90);
  await expect(page.locator("article.current")).toContainText(
    "Let the ghee melt",
  );
  await page.getByText(/Clip 2 ·/).click();
  await checkSeek(page, 116);
  await page.getByRole("tab", { name: /Steps/ }).click();
  await expect(page.locator("article.current")).toContainText(
    "Roast the carrots",
  );
  await page
    .getByRole("button", { name: /Start timer/ })
    .first()
    .click();
  await page.getByLabel("Pause", { exact: true }).click();
  await page.getByLabel("Reset timer").click();
  await expect(page.locator(".timer")).toContainText("20:00");
  await page.getByLabel("Remove timer").click();
  await page.getByRole("tab", { name: "Ingredients" }).click();
  await expect(page.getByText("Confirm amount")).toBeVisible();
  await expect(page.getByText("200 g")).toHaveCount(0);
  await page.getByText(/Spoken · 00:51/).click();
  await checkSeek(page, 51);
  await page.getByText(/Visual est/).click();
  await checkSeek(page, 35);
  await page.getByLabel("Carrots", { exact: true }).check();
  await page.getByLabel("Increase servings").click();
  await expect(page.getByText("375 ml")).toBeVisible();
  await page.getByRole("tab", { name: /Decoder/ }).click();
  await page.getByRole("tab", { name: "Ingredients" }).click();
  await expect(page.getByLabel("Carrots", { exact: true })).toBeChecked();
  await page.getByLabel("Decrease servings").click();
  await expect(page.getByText("300 ml")).toBeVisible();
});

test("mobile Copilot keeps history, dismisses context and links to playback", async ({
  page,
}, info) => {
  await page.setViewportSize({ width: 390, height: 844 });
  await media(page, info);
  await page.route("**/recipes/demo", (r) => r.fulfill({ json: ready() }));
  const requests: Chat[] = [];
  await page.route("**/recipes/demo/chat", (r) => {
    requests.push(r.request().postDataJSON());
    return r.fulfill({
      json: {
        answer: "Look at [01:56]",
        tools_used: ["get_step_details"],
        citations: [
          {
            timestamp_sec: 191,
            excerpt: "Reduced carrots",
            frame_url: "/halwa.webp",
          },
        ],
        suggested_timer: { seconds: 120, label: "Stir" },
      },
    });
  });
  await page.goto("/#demo");
  await page.getByLabel("Seek video to 01:30").click();
  await checkSeek(page, 90);
  const open = page.getByRole("button", { name: "Copilot", exact: true });
  await open.click();
  await page.getByText(/How should the carrots/).click();
  await expect(page.getByText(/get_step_details/)).toBeVisible();
  expect(requests[0]).toMatchObject({
    current_video_sec: 90,
    current_step_number: 2,
    chat_history: [],
  });
  await page.getByRole("button", { name: "[01:56]" }).click();
  await checkSeek(page, 116);
  await open.click();
  await page.getByText("Reduced carrots").click();
  await checkSeek(page, 191);
  await open.click();
  await page.getByLabel("Remove playback context").click();
  await page.getByLabel("Ask Copilot").fill("How long?");
  await page.getByLabel("Send message").click();
  await expect(page.getByText(/get_step_details/)).toHaveCount(2);
  expect(requests[1]).toEqual({
    message: "How long?",
    chat_history: [
      { role: "user", content: requests[0].message },
      { role: "assistant", content: "Look at [01:56]" },
    ],
  });
  await page
    .getByText(/Start timer/)
    .last()
    .click();
  await expect(page.locator(".timer")).toContainText("Stir");
  expect(await page.evaluate(() => document.documentElement.scrollWidth)).toBe(
    390,
  );
});

test("batch respects chosen order, retries just the failed file and polls until ready", async ({
  page,
  baseURL,
}, info) => {
  await media(page, info);
  const sessionIds = new Set();
  const sent: string[] = [];
  let reserved = 0,
    processed = 0,
    polls = 0;
  await page.route("**/recipes/**", (r) => {
    const req = r.request();
    sessionIds.add(req.headers()["x-session-id"]);
    if (req.url().endsWith("/upload-url")) {
      reserved++;
      const { clips, dish_hint } = req.postDataJSON();
      expect(dish_hint).toBe("Halwa");
      expect(clips.map((c: { filename: string }) => c.filename)).toEqual([
        "roast.mp4",
        "milk.mp4",
      ]);
      return r.fulfill({
        json: {
          recipe_id: "batch",
          uploads: [0, 1].map((i) => ({
            upload: {
              url: baseURL + "/form/" + i,
              fields: { key: "clip" + i, policy: "policy" },
            },
          })),
        },
      });
    }
    if (req.url().endsWith("/process")) {
      processed++;
      return r.fulfill({ status: 202, json: { status: "QUEUED" } });
    }
    return r.fulfill({
      json: ++polls === 1 ? { status: "JOINING" } : ready("batch"),
    });
  });
  await page.route("**/form/*", (r) => {
    const req = r.request();
    expect(req.headers()["x-session-id"]).toBeUndefined();
    const body = req.postDataBuffer()!.toString("latin1");
    expect(body.match(/name="(key|policy|file)"/g)).toEqual([
      'name="key"',
      'name="policy"',
      'name="file"',
    ]);
    const name = body.match(/filename="([^"]+)"/)![1];
    expect(name).toBe(req.url().endsWith("/0") ? "roast.mp4" : "milk.mp4");
    sent.push(name);
    return r.fulfill({
      status:
        name === "milk.mp4" && sent.filter((n) => n === name).length === 1
          ? 500
          : 204,
    });
  });
  await page.goto("/");
  const buffer = readFileSync(clip(info));
  await page.locator("#file-picker").setInputFiles(
    ["milk.mp4", "roast.mp4", "extra.mp4"].map((name) => ({
      name,
      mimeType: "video/mp4",
      buffer,
    })),
  );
  await page.getByLabel("Remove clip 3").click();
  await page.getByLabel("Move clip 2 up").click();
  await page.getByText("Add dish name").click();
  await page.getByRole("textbox", { name: "Dish name" }).fill("Halwa");
  await page.getByText("Create recipe").click();
  await expect(page.getByRole("alert")).toContainText("milk.mp4");
  expect(processed).toBe(0);
  await page.getByText("Retry upload").click();
  await expect(page.getByRole("status")).toHaveText("Joining clips");
  await expect(page.getByRole("tab", { name: /Decoder/ })).toBeVisible({
    timeout: 7000,
  });
  expect(sent.sort()).toEqual(["milk.mp4", "milk.mp4", "roast.mp4"]);
  expect([reserved, processed, polls]).toEqual([1, 1, 2]);
  expect([...sessionIds]).toEqual([
    await page.evaluate(() => localStorage.getItem("andaaz.session")),
  ]);
  await expect(page).toHaveURL(/#batch$/);
});

test("rejects invalid selections before reserving, handles single-file quota", async ({
  page,
}, info) => {
  expect(() =>
    validate([{ type: "video/mp4", size: 104857601 } as File]),
  ).toThrow("100 MB");
  let count = 0;
  await page.route("**/recipes/upload-url", (r) => {
    count++;
    expect(r.request().postDataJSON()).toMatchObject({
      filename: "video.mp4",
      content_type: "video/mp4",
    });
    expect(r.request().postDataJSON()).not.toHaveProperty("clips");
    return r.fulfill({
      status: 429,
      json: {
        error: "quota_exceeded",
        message: "Please try again after midnight UTC.",
      },
    });
  });
  await page.goto("/");
  const files = page.locator("#file-picker");
  const alert = page.getByRole("alert");
  await files.setInputFiles({
    name: "text.txt",
    mimeType: "text/plain",
    buffer: Buffer.from("invalid"),
  });
  await expect(alert).toContainText("MP4 or WebM");
  const path = clip(info, 451);
  await files.setInputFiles(Array(11).fill(path));
  await expect(alert).toContainText("10 clips");
  await files.setInputFiles([path, path]);
  await expect(alert).toContainText("15 minutes");
  expect(count).toBe(0);
  await files.setInputFiles(path);
  await page.getByText("Create recipe").click();
  await expect(alert).toContainText("midnight UTC");
  await expect(alert.getByText("Open demo recipe")).toBeVisible();
  expect(count).toBe(1);
});

test("shows processing errors and supports rechecking status", async ({
  page,
}) => {
  let count = 0;
  await page.route("**/recipes/failed", (r) =>
    r.fulfill({
      json:
        count++ === 0
          ? { status: "FAILED", error_message: "Missing audio track." }
          : { status: "TRANSCRIBING" },
    }),
  );
  await page.goto("/#failed");
  await expect(page.getByRole("alert")).toContainText("Missing audio track.");
  await page.getByText("Check status again").click();
  await expect(page.getByRole("status")).toHaveText("Transcribing Hinglish");
});

test("stops polling after ten minutes", async ({ page }) => {
  await page.clock.install();
  let polls = 0;
  await page.route("**/recipes/slow", (r) => {
    polls++;
    return r.fulfill({ json: { status: "INDEXING" } });
  });
  await page.goto("/#slow");
  await expect(page.getByRole("status")).toHaveText("Building index");
  await page.clock.fastForward(600001);
  await expect(page.getByRole("alert")).toContainText("10 minutes");
  const finished = polls;
  await page.clock.fastForward(60000);
  expect(polls).toBe(finished);
});

test("polls at three seconds and backs off after the first minute", async ({
  page,
}) => {
  await page.clock.install({ time: new Date("2026-01-01T00:00:00Z") });
  await page.clock.pauseAt(new Date("2026-01-01T00:00:05Z"));
  let polls = 0;
  await page.route("**/recipes/wait", (r) =>
    r.fulfill({
      json: { status: "TRANSCRIBING", status_detail: "Poll " + ++polls },
    }),
  );
  await page.goto("/#wait");
  const detail = page.getByRole("status");
  await expect(detail).toHaveText("Poll 1");
  await page.clock.fastForward(2999);
  expect(polls).toBe(1);
  await page.clock.fastForward(1);
  await expect(detail).toHaveText("Poll 2");
  await page.clock.fastForward(57000);
  await expect(detail).toHaveText("Poll 3");
  await page.clock.fastForward(5999);
  expect(polls).toBe(3);
  await page.clock.fastForward(1);
  await expect(detail).toHaveText("Poll 4");
});

test("private spoon range edit persists and reaches steps, scale and Copilot", async ({
  page,
}, info) => {
  await page.setViewportSize({ width: 375, height: 750 });
  await media(page, info);
  const data = ready();
  data.stage_started_at = "revision-1";
  const ghee = data.structured_recipe.ingredients[3];
  Object.assign(ghee, {
    quantity_source: "unknown",
    spoon_count: 2,
    spoon_max: 3,
    display_amount: "Confirm amount",
  });
  const edit = { index: 3, quantity: 2, maximum: 3, unit: "tsp" };
  await page.route("**/recipes/demo", (r) => r.fulfill({ json: data }));
  await page.route("**/recipes/demo/scale", (r) => {
    const body = r.request().postDataJSON();
    expect(body.corrections).toEqual([edit]);
    expect(body.revision).toBe("revision-1");
    const rows = scaleSample(body.target_servings);
    const display = body.target_servings === 4 ? "2–3 tsp" : "2.5–3.75 tsp";
    Object.assign(rows[3], {
      display_amount: display,
      quantity_source: "confirmed",
    });
    const steps = structuredClone(data.structured_recipe.steps);
    steps[1].instruction = "Heat " + display + " of ghee.";
    return r.fulfill({ json: { ingredients: rows, steps } });
  });
  await page.route("**/recipes/demo/chat", (r) => {
    expect(r.request().postDataJSON().corrections).toEqual([edit]);
    return r.fulfill({
      json: {
        answer: "Use your confirmed ghee.",
        citations: [],
        tools_used: [],
      },
    });
  });
  await page.goto("/#demo");
  const ingredients = page.getByRole("tab", { name: "Ingredients" });
  await ingredients.click();
  const trigger = page.getByRole("button", { name: "Confirm amount for Ghee" });
  await trigger.click();
  const dialog = page.getByRole("dialog");
  await expect(dialog.getByLabel("Amount", { exact: true })).toHaveValue("2");
  await expect(dialog.getByLabel("Up to (optional)")).toHaveValue("3");
  expect(
    await dialog.evaluate((el) => el.scrollWidth <= el.clientWidth),
  ).toBeTruthy();
  await dialog.getByRole("button", { name: "Teaspoon", exact: true }).click();
  await dialog.getByLabel("Up to (optional)").fill("1");
  await dialog.getByText("Save amount").click();
  await expect(dialog.getByRole("alert")).toContainText("larger");
  await dialog.getByLabel("Up to (optional)").fill("3");
  await dialog.getByText("Save amount").click();
  await expect(page.getByText("2–3 tsp", { exact: true })).toBeVisible();
  await page.reload();
  await ingredients.click();
  await expect(page.getByText("2–3 tsp", { exact: true })).toBeVisible();
  await page.getByLabel("Increase servings").click();
  await expect(page.getByText("2.5–3.75 tsp")).toBeVisible();
  await page.getByRole("tab", { name: /Steps/ }).click();
  await expect(page.getByText("Heat 2.5–3.75 tsp of ghee.")).toBeVisible();
  await page.getByRole("button", { name: "Copilot", exact: true }).click();
  await page.getByText(/How should the carrots/).click();
  await expect(page.getByText("Use your confirmed ghee.")).toBeVisible();
  await page.keyboard.press("Escape");
  await ingredients.click();
  await page.getByLabel("Decrease servings").click();
  await page.getByRole("button", { name: /Edit amount for Ghee/ }).click();
  await dialog.getByText("Reset amount").click();
  await expect(trigger).toBeVisible();
});

test("audio review requires an explicit choice for the selected upload", async ({
  page,
}, info) => {
  const file = clip(info);
  await page.route("**/health", (r) =>
    r.fulfill({ json: { audio_review: true } }),
  );
  await page.route("**/recipes/upload-url", (r) =>
    r.fulfill({
      status: 429,
      json: { error: "quota_exceeded", message: "Limit reached" },
    }),
  );
  await page.goto("/");
  await page.locator("#file-picker").setInputFiles(file);
  const consent = page.getByRole("checkbox", { name: /Recheck unclear/ });
  await expect(consent).not.toBeChecked();
  await consent.check();
  const reserved = page.waitForRequest((r) => r.url().endsWith("/upload-url"));
  await page.getByText("Create recipe").click();
  expect((await reserved).postDataJSON().audio_review).toBe(true);
});

test("liquid suggestion stays unconfirmed until saved", async ({
  page,
}, info) => {
  await media(page, info);
  const data = ready();
  Object.assign(data.structured_recipe.ingredients[1], {
    quantity_source: "unknown",
    display_amount: "Confirm amount",
    estimated_quantity: null,
    unit: null,
    suggested_ml: 300,
  });
  await page.route("**/recipes/demo", (r) => r.fulfill({ json: data }));
  await page.goto("/#demo");
  await page.getByRole("tab", { name: "Ingredients" }).click();
  await page.getByText("Confirm 300 ml?").click();
  const dialog = page.getByRole("dialog");
  await expect(dialog.getByLabel("Amount", { exact: true })).toHaveValue("300");
  await expect(dialog.getByLabel("Unit")).toHaveValue("ml");
  await page.keyboard.press("Escape");
  await expect(page.getByText("Confirm 300 ml?")).toBeVisible();
});
