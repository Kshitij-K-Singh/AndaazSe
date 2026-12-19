import { existsSync, mkdirSync, renameSync, statSync } from "node:fs";
import { execFileSync } from "node:child_process";
import { loadEnv } from "vite";

const source = "../gajarkahalwa.mp4";
if (existsSync(source) && !loadEnv("development", process.cwd()).VITE_API_URL) {
  mkdirSync(".preview", { recursive: true });
  function prepare(name, options) {
    const output = ".preview/" + name;
    if (
      existsSync(output) &&
      statSync(output).mtimeMs >= statSync(source).mtimeMs
    )
      return;
    const temp = ".preview/partial-" + name;
    execFileSync("ffmpeg", ["-v", "error", "-y", ...options, temp], {
      stdio: "inherit",
    });
    renameSync(temp, output);
  }

  // Regular keyframes keep the player seekable on clips with unreliable seek points.
  if (!existsSync(".preview/playback.mp4"))
    console.log("Preparing the local video preview with FFmpeg…");
  prepare("playback.mp4", [
    "-i",
    source,
    "-vf",
    "scale=960:-2",
    "-c:v",
    "libx264",
    "-threads",
    "8",
    "-preset",
    "veryfast",
    "-crf",
    "23",
    "-g",
    "60",
    "-pix_fmt",
    "yuv420p",
    "-c:a",
    "aac",
    "-b:a",
    "96k",
    "-movflags",
    "+faststart",
  ]);
  for (const time of [
    30, 51, 65, 90, 116, 150, 191, 204, 258, 296, 346, 372, 430,
  ]) {
    prepare(time + ".jpg", [
      "-ss",
      String(time),
      "-i",
      source,
      "-frames:v",
      "1",
      "-vf",
      "scale=640:-2",
      "-q:v",
      "4",
    ]);
  }
}
