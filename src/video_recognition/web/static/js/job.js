// While a job is queued or running, poll the API: update the progress bar,
// offer a reload when new videos are ready, and reload once when it ends.
const STATUS_LABELS = {
  queued: "en cola", running: "procesando", done: "terminado", stopped: "detenido", failed: "falló",
};
const POLL_MS = 3000;

function startPolling(box) {
  const shownDone = Number(box.dataset.done);
  const bar = document.getElementById("p-bar");
  const timer = setInterval(async () => {
    let job;
    try {
      const response = await fetch(`/api/jobs/${box.dataset.job}`, { headers: { Accept: "application/json" } });
      if (!response.ok) return;
      job = await response.json();
    } catch {
      return; // server restarting: try again on the next tick
    }
    const badge = document.querySelector("#p-status .status");
    badge.className = `status ${job.status}`;
    badge.textContent = STATUS_LABELS[job.status] ?? job.status;
    document.getElementById("p-count").textContent = `${job.done}/${job.total} videos`;
    bar.max = job.total || 1;
    bar.value = job.done;
    document.getElementById("p-current").textContent = job.current ?? "";
    document.getElementById("p-reload").hidden = job.done <= shownDone;
    if (job.status !== "queued" && job.status !== "running") {
      clearInterval(timer);
      location.reload();
    }
  }, POLL_MS);
}

const progress = document.getElementById("progress");
if (progress?.dataset.active === "true") startPolling(progress);
