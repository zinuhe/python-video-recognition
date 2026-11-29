// Hide the broken-image icon when a thumbnail is missing (load errors do not
// bubble, so listen in the capture phase).
document.addEventListener(
  "error",
  (event) => {
    if (event.target instanceof HTMLImageElement) event.target.classList.add("missing");
  },
  true,
);
