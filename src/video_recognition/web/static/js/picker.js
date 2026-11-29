// Folder picker: a <dialog> that browses folders through /api/folders and
// writes the chosen path into the form field. Without JS the field is a
// plain text input, so pasting a path still works.
const input = document.getElementById("folder");
const dialog = document.getElementById("picker");
const pathBox = document.getElementById("picker-path");
const list = dialog.querySelector("[data-folders]");
const shortcutsNav = dialog.querySelector("[data-shortcuts]");
const countLabel = dialog.querySelector("[data-count]");
const errorBox = dialog.querySelector("[data-error]");
const sortButtons = dialog.querySelectorAll("[data-sort]");
let current = null; // last listing shown

// Sort order: "name" (A→Z, 2 before 10) or "videos" (most first). The
// choice is remembered; storage may be unavailable, so it is optional.
const SORT_KEY = "picker-sort";
let sortBy = "name";
try {
  sortBy = localStorage.getItem(SORT_KEY) === "videos" ? "videos" : "name";
} catch {}
const byName = (a, b) => a.name.localeCompare(b.name, undefined, { numeric: true, sensitivity: "base" });
// An early-stopped count means "at least n", so it ranks just above n.
const videos = (f) => f.video_count + (f.video_count_capped ? 0.5 : 0);
const SORTS = { name: byName, videos: (a, b) => videos(b) - videos(a) || byName(a, b) };

function button(text, onClick, className = "") {
  const b = document.createElement("button");
  b.type = "button";
  b.textContent = text;
  if (className) b.className = className;
  b.addEventListener("click", onClick);
  return b;
}

// Counts stop early in huge folders (video_count_capped): then they mean
// "at least this many", and an early-stopped 0 means "unknown".
function countText({ video_count: n, video_count_capped: capped }) {
  if (capped) return n ? `${n}+` : "?";
  return String(n);
}

// Analysis state: "all" (every video found was analyzed: green check),
// "some" (orange check) or "none". A count that stopped early cannot
// promise "all".
function analysis({ video_count: n, video_count_capped: capped, analyzed_count: done }) {
  if (!done) return "none";
  return done >= n && !capped ? "all" : "some";
}

const ANALYSIS_TEXT = {
  all: () => "todos analizados",
  some: (f) => `${f.analyzed_count} de ${countText(f)} analizados`,
  none: () => "",
};

function videoCount(listing) {
  if (listing.video_count_capped && !listing.video_count) return "Demasiadas subcarpetas para contar los videos";
  if (listing.video_count === 0) return "Sin videos aquí";
  const plural = listing.video_count === 1 && !listing.video_count_capped ? "" : "s";
  const where = listing.analyzed_count ? "" : " aquí y en sus subcarpetas";
  const done = listing.analyzed_count ? ` · ${listing.analyzed_count} ya analizados` : "";
  return `${countText(listing)} video${plural}${where}${done}`;
}

async function show(path) {
  let response;
  try {
    response = await fetch(`/api/folders?path=${encodeURIComponent(path)}`, {
      headers: { Accept: "application/json" },
    });
  } catch {
    errorBox.textContent = "No se pudo contactar con el servidor.";
    errorBox.hidden = false;
    return;
  }
  if (!response.ok) {
    const body = await response.json().catch(() => ({}));
    errorBox.textContent = body.detail ?? "No se pudo abrir esa carpeta.";
    errorBox.hidden = false;
    return;
  }
  errorBox.hidden = true;
  current = await response.json();
  pathBox.value = current.path;
  countLabel.textContent = videoCount(current);
  shortcutsNav.replaceChildren(...current.shortcuts.map((s) => button(s.name, () => show(s.path))));
  render();
  list.scrollTop = 0;
  list.querySelector("button")?.focus();
}

function render() {
  for (const b of sortButtons) b.setAttribute("aria-pressed", String(b.dataset.sort === sortBy));
  const items = [];
  if (current.parent) items.push(button("↑ Subir", () => show(current.parent), "up"));
  for (const folder of [...current.folders].sort(SORTS[sortBy])) {
    const b = button(folder.name, () => show(folder.path));
    const badge = document.createElement("span");
    badge.className = folder.video_count ? "count" : "count none";
    badge.textContent = countText(folder);
    badge.title = "Videos en esta carpeta y dos niveles de subcarpetas";
    const state = analysis(folder);
    const mark = document.createElement("span");
    mark.className = `done ${state}`;
    mark.textContent = state === "none" ? "" : "✓";
    mark.title = ANALYSIS_TEXT[state](folder);
    b.append(mark, badge);
    const label = [`${folder.name}, ${countText(folder)} videos`, ANALYSIS_TEXT[state](folder)];
    b.setAttribute("aria-label", label.filter(Boolean).join(", "));
    items.push(b);
  }
  if (!current.folders.length) {
    const empty = document.createElement("span");
    empty.className = "muted";
    empty.textContent = "No tiene subcarpetas.";
    items.push(empty);
  }
  list.replaceChildren(
    ...items.map((item) => {
      const li = document.createElement("li");
      li.append(item);
      return li;
    }),
  );
}

for (const b of sortButtons) {
  b.addEventListener("click", () => {
    sortBy = b.dataset.sort;
    try {
      localStorage.setItem(SORT_KEY, sortBy);
    } catch {}
    if (current) render();
  });
}

function open() {
  dialog.showModal();
  show(input.value.trim() || input.dataset.start || "~");
}

document.querySelector("[data-open-picker]").addEventListener("click", open);
// Clicking the empty field opens the picker; with a path in it, the user is
// probably editing it, so leave it alone.
input.addEventListener("click", () => {
  if (!input.value.trim()) open();
});

dialog.querySelector("[data-go]").addEventListener("click", () => show(pathBox.value));
pathBox.addEventListener("keydown", (event) => {
  if (event.key === "Enter") {
    event.preventDefault(); // do not submit the dialog form
    show(pathBox.value);
  }
});

dialog.querySelector("[data-choose]").addEventListener("click", () => {
  if (!current) return;
  input.value = current.path;
  input.removeAttribute("aria-invalid");
  dialog.close();
  input.focus();
});
