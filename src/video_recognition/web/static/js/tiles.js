// Shared by inplace.js and trash.js: grids whose tiles change without a
// reload, so the page keeps its place. No side effects on import (a page
// script loads with a cache-busting ?v=, and imports here are relative, so
// this module must be safe to share).
//
// The grid's data-keeps is the verdict its tiles have (a job tab: "white" or
// "discarded"; a statistics list: "white"); [data-count="<verdict>"] are the
// counts to keep right (tab labels, the list's heading, with data-plural).

let toast;
let toastTimer;

// A short note at the bottom of the window (red when something failed).
export function say(text, failed = false) {
  if (!toast) {
    toast = document.createElement("p");
    toast.className = "toast";
    toast.setAttribute("role", "status");
    document.body.append(toast);
  }
  toast.textContent = text;
  toast.classList.toggle("failed", failed);
  toast.hidden = false;
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => (toast.hidden = true), failed ? 8000 : 4000);
}

function addTo(verdict, step) {
  for (const count of document.querySelectorAll(`[data-count="${verdict}"]`)) {
    const n = Number(count.textContent) + step;
    count.textContent = n;
    const plural = document.querySelector(`[data-plural="${verdict}"]`);
    if (plural) plural.textContent = n === 1 ? "" : "s";
  }
}

// Videos that left the grid (to verdict `to`, or to the Trash): the next tile
// takes their place, and the focus; the counts move.
export function dropTiles(tiles, message, { to = null, failed = false } = {}) {
  if (!tiles.length) {
    say(message, failed);
    return;
  }
  const gone = new Set(tiles);
  const grid = tiles[0].closest("[data-keeps]");
  let after = tiles.at(-1).nextElementSibling;
  while (after && gone.has(after)) after = after.nextElementSibling;
  after ??= [...grid.children].find((tile) => !gone.has(tile));
  for (const tile of tiles) tile.remove();
  addTo(grid.dataset.keeps, -tiles.length);
  if (to) addTo(to, tiles.length);
  document.dispatchEvent(new Event("tiles-changed")); // trash.js: the selection
  say(message, failed);
  if (after) after.querySelector(".name")?.focus({ preventScroll: true });
  else window.location.reload(); // the grid is empty: show the page's own message
}

export function formatSize(bytes) {
  const units = ["B", "KB", "MB", "GB", "TB"];
  let i = 0;
  while (bytes >= 1000 && i < units.length - 1) {
    bytes /= 1000;
    i += 1;
  }
  return `${bytes.toFixed(i ? 1 : 0)} ${units[i]}`;
}
