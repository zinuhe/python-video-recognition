// Folder picker: a <dialog> that browses folders through /api/folders and
// writes the chosen path into the form field. Folders can also be checked,
// across several listings, to queue one scan per folder: the field then gets
// one path per line. Without JS the field is a plain textarea, so pasting
// paths still works.
const input = document.getElementById("folder");
const dialog = document.getElementById("picker");
const pathBox = document.getElementById("picker-path");
const list = dialog.querySelector("[data-folders]");
const shortcutsNav = dialog.querySelector("[data-shortcuts]");
const countLabel = dialog.querySelector("[data-count]");
const errorBox = dialog.querySelector("[data-error]");
const sortButtons = dialog.querySelectorAll("[data-sort]");
const chooseButton = dialog.querySelector("[data-choose]");
const clearButton = dialog.querySelector("[data-clear]");
let current = null; // last listing shown
// Checked folders: path → listing entry (null when it came from the field
// and has not been listed yet, so its count is unknown).
const picked = new Map();

// Sort: a key ("name" or "videos") and a direction. Picking a key starts
// with its natural direction (A→Z, most videos first); clicking it again
// flips it. The choice is remembered; storage may be unavailable.
const SORT_KEY = "picker-sort";
const DEFAULT_DIR = { name: "asc", videos: "desc" };
let sort = { by: "name", dir: "asc" };
try {
  const [by, dir] = (localStorage.getItem(SORT_KEY) ?? "").split(":");
  if (by in DEFAULT_DIR && (dir === "asc" || dir === "desc")) sort = { by, dir };
} catch {}
const byName = (a, b) => a.name.localeCompare(b.name, undefined, { numeric: true, sensitivity: "base" });
// An early-stopped count means "at least n", so it ranks just above n.
const videos = (f) => f.video_count + (f.video_count_capped ? 0.5 : 0);
const ASCENDING = { name: byName, videos: (a, b) => videos(a) - videos(b) || byName(a, b) };
const SORT_LABELS = {
  "name:asc": "de la A a la Z", "name:desc": "de la Z a la A",
  "videos:desc": "más videos primero", "videos:asc": "menos videos primero",
};

function compare(a, b) {
  const order = ASCENDING[sort.by](a, b);
  return sort.dir === "asc" ? order : -order;
}

function showSort() {
  for (const b of sortButtons) {
    const active = b.dataset.sort === sort.by;
    b.setAttribute("aria-pressed", String(active));
    b.querySelector("[data-arrow]").textContent = active ? (sort.dir === "asc" ? " ↑" : " ↓") : "";
    const name = b.firstChild.textContent;
    const label = SORT_LABELS[`${sort.by}:${sort.dir}`];
    b.setAttribute("aria-label", active ? `${name}, ${label}` : name);
    b.title = active ? `Ordenado ${label} · clic para invertir` : "";
  }
}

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

const fieldPaths = () => input.value.split("\n").map((p) => p.trim()).filter(Boolean);

function setField(paths) {
  input.value = paths.join("\n");
  input.rows = Math.max(1, paths.length);
  input.removeAttribute("aria-invalid");
}

// Footer: the current folder's count, or what is checked.
function showFooter() {
  clearButton.hidden = !picked.size;
  if (!picked.size) {
    countLabel.textContent = current ? videoCount(current) : "";
    chooseButton.textContent = "Usar esta carpeta";
    return;
  }
  const n = picked.size;
  const entries = [...picked.values()];
  let text = `${n} carpeta${n === 1 ? "" : "s"} marcada${n === 1 ? "" : "s"}`;
  if (entries.every(Boolean)) {
    const total = entries.reduce((sum, f) => sum + f.video_count, 0);
    const capped = entries.some((f) => f.video_count_capped);
    text += ` · ${total}${capped ? "+" : ""} videos`;
  }
  countLabel.textContent = text;
  chooseButton.textContent = `Usar ${n} carpeta${n === 1 ? "" : "s"}`;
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
  for (const folder of current.folders) if (picked.has(folder.path)) picked.set(folder.path, folder);
  showFooter();
  shortcutsNav.replaceChildren(...current.shortcuts.map((s) => button(s.name, () => show(s.path))));
  render();
  list.scrollTop = 0;
  list.querySelector("button")?.focus();
}

function render() {
  showSort();
  const items = [];
  if (current.parent) {
    const spacer = document.createElement("span");
    spacer.className = "no-pick";
    items.push([spacer, button("↑ Subir", () => show(current.parent), "up")]);
  }
  for (const folder of [...current.folders].sort(compare)) {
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
    const plural = folder.video_count === 1 && !folder.video_count_capped ? "" : "s";
    const label = [`${folder.name}, ${countText(folder)} video${plural}`, ANALYSIS_TEXT[state](folder)];
    b.setAttribute("aria-label", label.filter(Boolean).join(", "));
    const check = document.createElement("input");
    check.type = "checkbox";
    check.checked = picked.has(folder.path);
    check.disabled = !folder.video_count && !folder.video_count_capped;
    check.setAttribute("aria-label", `Marcar ${folder.name}`);
    check.title = check.disabled ? "Sin videos" : "Marcar para analizar";
    check.addEventListener("change", () => {
      if (check.checked) picked.set(folder.path, folder);
      else picked.delete(folder.path);
      check.parentElement.classList.toggle("picked", check.checked);
      showFooter();
    });
    items.push([check, b]);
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
      li.append(...[item].flat());
      li.classList.toggle("picked", Boolean(li.querySelector("input:checked")));
      return li;
    }),
  );
}

for (const b of sortButtons) {
  b.addEventListener("click", () => {
    const by = b.dataset.sort;
    const flipped = sort.dir === "asc" ? "desc" : "asc";
    sort = { by, dir: by === sort.by ? flipped : DEFAULT_DIR[by] };
    try {
      localStorage.setItem(SORT_KEY, `${sort.by}:${sort.dir}`);
    } catch {}
    if (current) render();
    else showSort();
  });
}

function open() {
  // Several paths in the field: they come back checked, and browsing starts
  // next to the first one.
  const paths = fieldPaths();
  picked.clear();
  if (paths.length > 1) for (const p of paths) picked.set(p, null);
  dialog.showModal();
  const start = paths.length > 1 ? paths[0].replace(/\/[^/]+\/?$/, "") || "/" : paths[0];
  show(start || input.dataset.start || "~");
}

document.querySelector("[data-open-picker]").addEventListener("click", open);
// Clicking the empty field opens the picker; with a path in it, the user is
// probably editing it, so leave it alone.
input.addEventListener("click", () => {
  if (!fieldPaths().length) open();
});

dialog.querySelector("[data-go]").addEventListener("click", () => show(pathBox.value));
pathBox.addEventListener("keydown", (event) => {
  if (event.key === "Enter") {
    event.preventDefault(); // do not submit the dialog form
    show(pathBox.value);
  }
});

chooseButton.addEventListener("click", () => {
  if (picked.size) {
    const byPath = (a, b) => a.localeCompare(b, undefined, { numeric: true, sensitivity: "base" });
    setField([...picked.keys()].sort(byPath));
  } else if (current) setField([current.path]);
  else return;
  dialog.close();
  input.focus();
});

clearButton.addEventListener("click", () => {
  picked.clear();
  if (current) render();
  showFooter();
});

showSort();
