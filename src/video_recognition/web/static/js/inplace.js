// On a statistics list the tile buttons (review and trash) are sent in the
// background, so the page keeps its place: going down a long list is what
// that page is for. Without JS each form still works and reloads the list.
// Success is the route's redirect back (an "opaqueredirect" with
// redirect: "manual"); anything else is an error and the tile stays as it was.
// A short note at the bottom of the window says what happened.

const HINTS = {
  white: "Hay una persona o un animal: va a White",
  discarded: "No hay ni persona ni animal: va a Descartados",
};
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

function countDown() {
  const count = document.querySelector("[data-count]");
  if (!count) return;
  const left = Number(count.textContent) - 1;
  count.textContent = left;
  const plural = document.querySelector("[data-plural]");
  if (plural) plural.textContent = left === 1 ? "" : "s";
}

// The video left the list: the next tile takes its place (and the focus).
function drop(tile, message) {
  const after = tile.nextElementSibling || tile.previousElementSibling;
  tile.remove();
  countDown();
  say(message);
  if (after) after.querySelector(".name")?.focus({ preventScroll: true });
  else window.location.reload(); // the list is empty: show its own message
}

const nameOf = (tile) => tile.querySelector(".name").textContent;

for (const form of document.querySelectorAll(".tile form.trash[data-inplace]")) {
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

// The list holds videos with a person or an animal: a review that makes the
// verdict "no" takes the video out; one that keeps it in redraws the buttons
// and the note as the page would.
for (const form of document.querySelectorAll(".tile form.review[data-inplace]")) {
  form.addEventListener("submit", async (event) => {
    event.preventDefault();
    const button = event.submitter;
    if (!button) return;
    const tile = form.closest(".tile");
    const buttons = [...form.querySelectorAll("button")];
    const body = new FormData(form, button);
    for (const b of buttons) b.disabled = true;
    const ok = await send(form, body);
    for (const b of buttons) b.disabled = false;
    if (!ok) {
      say(`No se pudo guardar la revisión de ${nameOf(tile)}.`, true);
      return;
    }
    const value = button.value;
    const verdict = value === "clear" ? form.dataset.auto : value;
    if (verdict !== "white") {
      drop(
        tile,
        value === "clear"
          ? `${nameOf(tile)}: revisión quitada. El sistema lo había descartado, así que sale de la lista.`
          : `${nameOf(tile)}: «No hay». Pasa a Descartados y sale de la lista.`,
      );
      return;
    }
    const on = value === "white";
    const yes = form.querySelector("button.white");
    yes.value = on ? "clear" : "white";
    yes.setAttribute("aria-pressed", String(on));
    yes.title = HINTS.white + (on ? " (pulsa otra vez para quitarlo)" : "");
    tile.querySelector(".meta .note")?.remove();
    if (on) {
      const note = document.createElement("span");
      note.className = "note confirmed";
      note.textContent = "confirmado a mano";
      tile.querySelector(".meta").append(note);
      tile.dataset.review = "white";
    } else {
      delete tile.dataset.review;
    }
    say(on ? `${nameOf(tile)}: confirmado «Sí hay».` : `${nameOf(tile)}: revisión quitada.`);
  });
}
