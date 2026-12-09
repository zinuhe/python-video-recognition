// Moving videos to the Trash: the select-all box, the live count on the bulk
// button, a confirmation for several videos at once, and one for a video that
// is not discarded (the video page's button, `data-confirm`). The forms work
// without JS too (no confirmation then: the Trash can be emptied later). The
// statistics lists' icons (`data-inplace`) are inplace.js's.
function formatSize(bytes) {
  const units = ["B", "KB", "MB", "GB", "TB"];
  let i = 0;
  while (bytes >= 1000 && i < units.length - 1) {
    bytes /= 1000;
    i += 1;
  }
  return `${bytes.toFixed(i ? 1 : 0)} ${units[i]}`;
}

const bulkForm = document.querySelector("[data-bulk-trash]");
if (bulkForm) {
  // Read each time: inplace.js removes tiles (and their boxes) from the grid.
  const allBoxes = () => [...document.querySelectorAll('input[name="video_ids"][form="bulk-trash"]')];
  const selectAll = bulkForm.querySelector("[data-select-all]");
  const submit = bulkForm.querySelector("[data-bulk-submit]");
  const countLabel = bulkForm.querySelector("[data-selected-count]");

  const selected = () => allBoxes().filter((box) => box.checked);
  const refresh = () => {
    const boxes = allBoxes();
    const chosen = selected();
    submit.disabled = chosen.length === 0;
    countLabel.textContent = chosen.length ? `(${chosen.length})` : "";
    selectAll.checked = chosen.length === boxes.length;
    selectAll.indeterminate = chosen.length > 0 && chosen.length < boxes.length;
    for (const box of boxes) box.closest(".tile")?.classList.toggle("picked", box.checked);
  };

  selectAll.addEventListener("change", () => {
    for (const box of allBoxes()) box.checked = selectAll.checked;
    refresh();
  });
  for (const box of allBoxes()) box.addEventListener("change", refresh);
  document.addEventListener("tiles-changed", refresh);
  bulkForm.addEventListener("submit", (event) => {
    const chosen = selected();
    const bytes = chosen.reduce((sum, box) => sum + Number(box.dataset.size || 0), 0);
    const message =
      `¿Mover ${chosen.length} video${chosen.length === 1 ? "" : "s"} (${formatSize(bytes)}) a la papelera?\n` +
      "Se pueden recuperar desde la Papelera del Finder.";
    if (!chosen.length || !confirm(message)) event.preventDefault();
  });
  refresh();
}

for (const form of document.querySelectorAll("form.trash[data-confirm]:not([data-inplace])")) {
  form.addEventListener("submit", (event) => {
    if (!confirm(form.dataset.confirm)) event.preventDefault();
  });
}
