// On a job's tabs and on a statistics list the tile buttons (review and
// trash) are sent in the background, so the page keeps its place: going down
// a long grid is what those pages are for. Without JS each form still works
// and reloads the page. Success is the route's redirect back (an
// "opaqueredirect" with redirect: "manual"); anything else is an error and the
// tile stays as it was. A short note at the bottom of the window says what
// happened.
//
// The grid's data-keeps is the verdict its tiles have (a job tab: "white" or
// "discarded"; a statistics list: "white"). A video whose verdict changes, or
// that goes to the Trash, leaves the grid; [data-count="<verdict>"] are the
// counts to keep right (tab labels, the list's heading).

const HINTS = {
  white: "Hay una persona o un animal: va a White",
  discarded: "No hay ni persona ni animal: va a Descartados",
};
const ANSWERS = { white: "«Sí hay»", discarded: "«No hay»" };
const PLACES = { white: "White", discarded: "Descartados" };
let toast;
let toastTimer;

function say(text, failed = false) {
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

// `body` is read before the buttons are disabled: a disabled button's value
// is not sent.
async function send(form, body) {
  try {
    const response = await fetch(form.action, { method: "POST", body, redirect: "manual" });
    return response.type === "opaqueredirect";
  } catch {
    return false;
  }
}

function addTo(verdict, step) {
  for (const count of document.querySelectorAll(`[data-count="${verdict}"]`)) {
    const n = Number(count.textContent) + step;
    count.textContent = n;
    const plural = document.querySelector(`[data-plural="${verdict}"]`);
    if (plural) plural.textContent = n === 1 ? "" : "s";
  }
}

// The video left the grid (to `to`, another verdict, or the Trash): the next
// tile takes its place, and the focus.
function drop(tile, message, to = null) {
  const grid = tile.closest("[data-keeps]");
  const after = tile.nextElementSibling || tile.previousElementSibling;
  tile.remove();
  addTo(grid.dataset.keeps, -1);
  if (to) addTo(to, 1);
  document.dispatchEvent(new Event("tiles-changed")); // trash.js: the bulk selection
  say(message);
  if (after) after.querySelector(".name")?.focus({ preventScroll: true });
  else window.location.reload(); // the grid is empty: show the page's own message
}

const nameOf = (tile) => tile.querySelector(".name").textContent;

for (const form of document.querySelectorAll("[data-keeps] .tile form.trash[data-inplace]")) {
  form.addEventListener("submit", async (event) => {
    event.preventDefault();
    if (form.dataset.confirm && !confirm(form.dataset.confirm)) return;
    const tile = form.closest(".tile");
    const button = form.querySelector("button");
    const body = new FormData(form);
    button.disabled = true;
    if (!(await send(form, body))) {
      button.disabled = false;
      say(`No se pudo mover ${nameOf(tile)} a la papelera.`, true);
      return;
    }
    drop(tile, `${nameOf(tile)} movido a la papelera. Se puede recuperar desde la Papelera del Finder.`);
  });
}

// Redraw the buttons and the note as the page would after `review` (null: none).
function redraw(form, tile, review) {
  for (const button of form.querySelectorAll("button")) {
    const kind = button.classList.contains("white") ? "white" : "discarded";
    const on = kind === review;
    button.value = on ? "clear" : kind;
    button.setAttribute("aria-pressed", String(on));
    button.title = HINTS[kind] + (on ? " (pulsa otra vez para quitarlo)" : "");
  }
  tile.querySelector(".meta .note")?.remove();
  if (review) {
    const auto = form.dataset.auto;
    const note = document.createElement("span");
    note.className = review === auto ? "note confirmed" : "note corrected";
    note.textContent =
      review === auto
        ? "confirmado a mano"
        : `corregido a mano · el sistema dijo ${auto === "white" ? "white" : "descartado"}`;
    tile.querySelector(".meta").append(note);
    tile.dataset.review = review;
  } else {
    delete tile.dataset.review;
  }
}

for (const form of document.querySelectorAll("[data-keeps] .tile form.review[data-inplace]")) {
  form.addEventListener("submit", async (event) => {
    event.preventDefault();
    const button = event.submitter;
    if (!button) return;
    const tile = form.closest(".tile");
    const keeps = tile.closest("[data-keeps]").dataset.keeps;
    const buttons = [...form.querySelectorAll("button")];
    const body = new FormData(form, button);
    for (const b of buttons) b.disabled = true;
    const ok = await send(form, body);
    for (const b of buttons) b.disabled = false;
    if (!ok) {
      say(`No se pudo guardar la revisión de ${nameOf(tile)}.`, true);
      return;
    }
    const review = button.value === "clear" ? null : button.value;
    const verdict = review ?? form.dataset.auto;
    if (verdict !== keeps) {
      const why = review ? ANSWERS[review] : "Revisión quitada";
      drop(tile, `${nameOf(tile)}: ${why}. Pasa a ${PLACES[verdict]}.`, verdict);
      return;
    }
    redraw(form, tile, review);
    say(review ? `${nameOf(tile)}: confirmado ${ANSWERS[review]}.` : `${nameOf(tile)}: revisión quitada.`);
  });
}
