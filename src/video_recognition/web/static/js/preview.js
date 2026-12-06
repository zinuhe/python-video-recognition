// Hovering a thumbnail plays the clip muted from its interesting moment. It
// starts after a short pause, so sweeping the mouse across the grid loads
// nothing, and only one clip plays at a time; leaving the tile unloads it.
const DELAY_MS = 300;
let timer;
let current;

function stop() {
  clearTimeout(timer);
  if (!current) return;
  current.pause();
  current.removeAttribute("src");
  current.load(); // drop the connection to the file
  current.remove();
  current = null;
}

function start(thumb) {
  stop();
  const video = document.createElement("video");
  video.className = "preview";
  video.muted = true;
  video.playsInline = true;
  video.preload = "auto";
  video.setAttribute("aria-hidden", "true");
  const from = Number(thumb.dataset.start) || 0;
  video.src = `${thumb.dataset.preview}#t=${from}`;
  video.addEventListener("ended", () => {
    video.currentTime = from; // loop the interesting part, not the whole clip
    video.play().catch(() => {});
  });
  thumb.append(video);
  current = video;
  video.play().catch(() => {});
}

for (const thumb of document.querySelectorAll(".thumb[data-preview]")) {
  thumb.addEventListener("mouseenter", () => {
    clearTimeout(timer);
    timer = setTimeout(() => start(thumb), DELAY_MS);
  });
  thumb.addEventListener("mouseleave", stop);
}
