export type Clip = { key: string; file: File; duration: number; image: string };
export const limits = "Up to 10 clips · 15 min · 100 MB total";
export function validate(files: File[]) {
  if (files.length > 10) throw Error("Choose up to 10 clips for one recipe.");
  if (
    files.some((f) => !["video/mp4", "video/webm"].includes(f.type) || !f.size)
  )
    throw Error("Choose non-empty MP4 or WebM videos.");
  if (files.reduce((n, f) => n + f.size, 0) > 104857600)
    throw Error("Choose videos totaling 100 MB or less.");
}
export function inspect(file: File) {
  return new Promise<Clip>((resolve, reject) => {
    const url = URL.createObjectURL(file),
      video = document.createElement("video");
    video.muted = true;
    video.playsInline = true;
    video.preload = "auto";
    const stop = () => {
      clearTimeout(timer);
      video.onloadedmetadata = video.onseeked = video.onerror = null;
      video.removeAttribute("src");
      video.load();
      URL.revokeObjectURL(url);
    };
    const fail = () => {
      stop();
      reject(
        Error(
          "Cannot read " +
            file.name +
            ". Please choose a playable MP4 or WebM.",
        ),
      );
    };
    const timer = setTimeout(fail, 15000);
    video.onerror = fail;
    video.onloadedmetadata = () => {
      if (!isFinite(video.duration)) {
        video.currentTime = 1e9;
        return;
      }
      if (video.duration <= 0) {
        fail();
        return;
      }
      video.currentTime = Math.min(0.4, video.duration / 2);
    };
    video.onseeked = () => {
      if (!isFinite(video.duration) || video.duration <= 0) {
        fail();
        return;
      }
      const canvas = document.createElement("canvas");
      canvas.width = 144;
      canvas.height = 82;
      const ctx = canvas.getContext("2d")!;
      const factor = Math.max(144 / video.videoWidth, 82 / video.videoHeight);
      const w = video.videoWidth * factor,
        h = video.videoHeight * factor;
      ctx.drawImage(video, (144 - w) / 2, (82 - h) / 2, w, h);
      resolve({
        key: crypto.randomUUID(),
        file,
        duration: video.duration,
        image: canvas.toDataURL("image/jpeg"),
      });
      stop();
    };
    video.src = url;
  });
}
