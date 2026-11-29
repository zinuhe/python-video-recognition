// Seek buttons and keyboard shortcuts on the video page.
const player = document.getElementById("player");

document.addEventListener("click", (event) => {
  const button = event.target.closest("[data-seek]");
  if (!button || !player) return;
  player.currentTime = Number(button.dataset.seek);
  player.play();
});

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
