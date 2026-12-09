// Moving videos to the Trash.
//
// Several at once (a job's Descartados tab, a statistics list): the tiles'
// boxes join the bottom bar's form (form="bulk-trash"). "Seleccionar todos"
// sits above the grid; Shift+click on a box sets every box since the last one
// clicked to the same state. The bar stays at the bottom of the window and
// shows only while something is checked, with how many and how big. One
// confirmation, then the API moves them and their tiles go away in place
// (tiles.js), so the page keeps its place. Without JS the bar is a plain form
// and the page reloads.
//
// The video page's button asks first when the video is not discarded
// (data-confirm). The tiles' own icons (data-inplace) are inplace.js's.
import { dropTiles, formatSize, say } from "./tiles.js";

const bar = document.querySelector("[data-bulk-trash]");
if (bar) {
  // Read each time: tiles leave the grid without a reload.
  const allBoxes = () => [...document.querySelectorAll('input[name="video_ids"][form="bulk-trash"]')];
  const selected = () => allBoxes().filter((box) => box.checked);
  const selectAll = document.querySelector("[data-select-all]");
  const submit = bar.querySelector("[data-bulk-submit]");
  const clear = bar.querySelector("[data-clear]");
  const countLabel = bar.querySelector("[data-selected-count]");
  const bytesOf = (boxes) => boxes.reduce((sum, box) => sum + Number(box.dataset.size || 0), 0);
  let last = null;

  const refresh = () => {
    const boxes = allBoxes();
    const chosen = selected();
    bar.hidden = chosen.length === 0;
    clear.hidden = false;
    submit.disabled = chosen.length === 0;
    // The count in the button too (without JS it says "seleccionados").
    if (chosen.length) {
      submit.textContent = `🗑 Mover ${chosen.length} video${chosen.length === 1 ? "" : "s"} a la papelera`;
    }
    const bytes = bytesOf(chosen); // 0 when the files are already gone from disk
    countLabel.textContent = chosen.length
      ? `${chosen.length} seleccionado${chosen.length === 1 ? "" : "s"}${bytes ? ` · ${formatSize(bytes)}` : ""}`
      : "";
    if (selectAll) {
      selectAll.checked = boxes.length > 0 && chosen.length === boxes.length;
      selectAll.indeterminate = chosen.length > 0 && chosen.length < boxes.length;
    }
    for (const box of boxes) box.closest(".tile")?.classList.toggle("picked", box.checked);
  };

  selectAll?.addEventListener("change", () => {
    for (const box of allBoxes()) box.checked = selectAll.checked;
    refresh();
  });
  clear.addEventListener("click", () => {
    for (const box of allBoxes()) box.checked = false;
    last = null;
    refresh();
  });
  for (const box of allBoxes()) {
    box.addEventListener("click", (event) => {
      const boxes = allBoxes();
      if (event.shiftKey && last?.isConnected && last !== box) {
        const [from, to] = [boxes.indexOf(last), boxes.indexOf(box)].sort((a, b) => a - b);
        for (const other of boxes.slice(from, to + 1)) other.checked = box.checked;
      }
      last = box;
      refresh();
    });
  }
  document.addEventListener("tiles-changed", refresh);

  bar.addEventListener("submit", async (event) => {
    event.preventDefault();
    const chosen = selected();
    if (!chosen.length) return;
    const n = chosen.length;
    const warn = bar.dataset.warn ? `\n${bar.dataset.warn}` : "";
    const question =
      `¿Mover ${n} video${n === 1 ? "" : "s"} (${formatSize(bytesOf(chosen))}) a la papelera?${warn}\n` +
      "Se pueden recuperar desde la Papelera del Finder.";
    if (!confirm(question)) return;
    submit.disabled = true;
    let result = null;
    try {
      const response = await fetch("/api/videos/trash", {
        method: "POST",
        headers: { "Content-Type": "application/json", Accept: "application/json" },
        body: JSON.stringify({
          video_ids: chosen.map((box) => Number(box.value)),
          any_verdict: bar.elements.any_verdict?.value === "true",
        }),
      });
      if (response.ok) result = await response.json();
    } catch {
      result = null;
    }
    submit.disabled = false;
    if (!result) {
      say("No se pudieron mover los videos a la papelera.", true);
      return;
    }
    const moved = new Set(result.moved);
    const tiles = chosen.filter((box) => moved.has(Number(box.value))).map((box) => box.closest(".tile"));
    const skipped = Object.keys(result.skipped).length;
    let message = `${tiles.length} video${tiles.length === 1 ? "" : "s"} movido${tiles.length === 1 ? "" : "s"} a la papelera.`;
    message += skipped
      ? ` ${skipped} no se ${skipped === 1 ? "pudo" : "pudieron"} mover.`
      : " Se pueden recuperar desde la Papelera del Finder.";
    last = null;
    dropTiles(tiles, message, { failed: skipped > 0 });
  });
  refresh();
}

for (const form of document.querySelectorAll("form.trash[data-confirm]:not([data-inplace])")) {
  form.addEventListener("submit", (event) => {
    if (!confirm(form.dataset.confirm)) event.preventDefault();
  });
}
