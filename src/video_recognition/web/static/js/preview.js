// Hovering a thumbnail plays the clip muted from its interesting moment. It
// starts after a short pause, so sweeping the mouse across the grid loads
// nothing, and only one clip plays at a time; leaving the tile unloads it.
//
// Hovering the detection bar under a tile scrubs instead: the thumbnail shows
// the frame under the mouse, a line marks the spot on the bar, the corner
// badge shows its time, and a click anywhere on the bar opens the video there.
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

// --- scrubbing along the detection bar ------------------------------------

let scrub; // {bar, thumb, video, line, badge, label, want}

function clock(seconds) {
  const s = Math.floor(seconds);
  return `${Math.floor(s / 60)}:${String(s % 60).padStart(2, "0")}`;
}

function timeAt(bar, event) {
  const box = bar.querySelector("svg").getBoundingClientRect();
  const fraction = Math.min(1, Math.max(0, (event.clientX - box.left) / box.width));
  return { fraction, seconds: fraction * Number(bar.dataset.duration), box };
}

function seek() {
  // One seek at a time: the next one starts when this frame is shown.
  const { video, want } = scrub;
  if (want == null || video.seeking || video.readyState < 1) return;
  scrub.want = null;
  video.currentTime = want;
}

function startScrub(bar) {
  stop();
  const thumb = bar.closest(".tile")?.querySelector(".thumb[data-preview]");
  if (!thumb) return;
  const video = document.createElement("video");
  video.className = "preview";
  video.muted = true;
  video.preload = "auto";
  video.setAttribute("aria-hidden", "true");
  video.src = thumb.dataset.preview;
  video.addEventListener("loadedmetadata", seek);
  video.addEventListener("seeked", () => scrub?.video === video && seek());
  thumb.append(video);
  const line = document.createElement("span");
  line.className = "scrub-line";
  bar.append(line);
  const badge = thumb.querySelector(".at");
  scrub = { bar, thumb, video, line, badge, label: badge?.textContent, want: null };
}

function moveScrub(event) {
  const bar = event.currentTarget;
  if (scrub?.bar !== bar) startScrub(bar);
  if (!scrub) return;
  const { seconds, box } = timeAt(bar, event);
  scrub.line.style.left = `${event.clientX - bar.getBoundingClientRect().left}px`;
  scrub.line.style.top = `${box.top - bar.getBoundingClientRect().top}px`;
  if (scrub.badge) scrub.badge.textContent = clock(seconds);
  scrub.want = seconds;
  seek();
}

function stopScrub() {
  if (!scrub) return;
  const { video, line, badge, label } = scrub;
  video.removeAttribute("src");
  video.load();
  video.remove();
  line.remove();
  if (badge) badge.textContent = label;
  scrub = null;
}

for (const bar of document.querySelectorAll(".tile .dots[data-duration]")) {
  bar.addEventListener("mousemove", moveScrub);
  bar.addEventListener("mouseleave", stopScrub);
  bar.addEventListener("click", (event) => {
    if (event.target.closest("a")) return; // a dot or line opens where it starts
    const { seconds } = timeAt(bar, event);
    window.location.href = `${bar.dataset.href}?t=${seconds.toFixed(1)}`;
  });
}
