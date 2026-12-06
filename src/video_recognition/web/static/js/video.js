// Seek buttons, the detection bar's playhead and keyboard shortcuts on the
// video page.
const player = document.getElementById("player");

document.addEventListener("click", (event) => {
  const button = event.target.closest("[data-seek]");
  if (!button || !player) return;
  event.preventDefault(); // the bar's links reload the page at that second without JS
  player.currentTime = Number(button.dataset.seek);
  player.play();
});

const playhead = document.querySelector("[data-playhead]");
if (player && playhead) {
  const move = () => {
    if (!player.duration) return;
    playhead.hidden = false;
    playhead.style.left = `${Math.min(100, (100 * player.currentTime) / player.duration)}%`;
  };
  for (const name of ["loadedmetadata", "timeupdate", "seeked"]) player.addEventListener(name, move);
}

document.addEventListener("keydown", (event) => {
  if (event.target.closest("input, textarea, select, button") || event.metaKey || event.ctrlKey || event.altKey) return;
  const click = (selector) => document.querySelector(selector)?.click();
  switch (event.key) {
    case "ArrowLeft": click('a[rel="prev"]'); break;
    case "ArrowRight": click('a[rel="next"]'); break;
    case "1": click('.review [data-key="1"][aria-pressed="false"]'); break;
    case "2": click('.review [data-key="2"][aria-pressed="false"]'); break;
    case " ":
      if (!player) return;
      event.preventDefault();
      player.paused ? player.play() : player.pause();
      break;
  }
});
