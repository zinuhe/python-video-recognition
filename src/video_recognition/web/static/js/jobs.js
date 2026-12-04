// Sortable jobs table: the headers marked data-sort become buttons. A first
// click sorts by that column, largest first; a second click flips it. The
// table starts newest first (by #), as the server renders it, and the last
// choice is remembered; storage may be unavailable.
// While any job is queued or running, the rows follow the API.
import { STATUS_LABELS, duration, isActive } from "./format.js";

const POLL_MS = 3000;
const table = document.querySelector("table.jobs");
const SORT_KEY = "jobs-sort";

function apply(by, dir) {
  const body = table.tBodies[0];
  const sign = dir === "asc" ? 1 : -1;
  const rows = [...body.rows].sort(
    (a, b) => sign * (Number(a.dataset[by]) - Number(b.dataset[by])) || Number(b.dataset.id) - Number(a.dataset.id),
  );
  body.append(...rows);
  for (const th of table.querySelectorAll("th[data-sort]")) {
    const active = th.dataset.sort === by;
    if (active) th.setAttribute("aria-sort", dir === "asc" ? "ascending" : "descending");
    else th.removeAttribute("aria-sort");
    th.querySelector("[data-arrow]").textContent = active ? (dir === "asc" ? " ↑" : " ↓") : "";
  }
}

function update(row, job) {
  const cell = (name) => row.querySelector(`[data-cell="${name}"]`);
  const badge = cell("status").querySelector(".status");
  badge.className = `status ${job.status}`;
  badge.textContent = STATUS_LABELS[job.status] ?? job.status;
  cell("status").title = job.current ?? "";
  cell("count").textContent = job.status === "done" ? job.total : `${job.done}/${job.total}`;
  cell("white").textContent = job.white_count;
  cell("discarded").textContent = job.discarded_count;
  cell("seconds").textContent = job.seconds ? duration(job.seconds) : "";
  Object.assign(row.dataset, {
    status: job.status,
    total: job.total,
    white: job.white_count,
    discarded: job.discarded_count,
    seconds: job.seconds,
  });
}

function follow(resort) {
  const rows = new Map([...table.tBodies[0].rows].map((row) => [Number(row.dataset.id), row]));
  const anyActive = () => [...rows.values()].some((row) => isActive(row.dataset.status));
  if (!anyActive()) return;
  const timer = setInterval(async () => {
    let jobs;
    try {
      const response = await fetch("/api/jobs", { headers: { Accept: "application/json" } });
      if (!response.ok) return;
      jobs = await response.json();
    } catch {
      return; // server restarting: try again on the next tick
    }
    for (const job of jobs) {
      const row = rows.get(job.id);
      if (row) update(row, job);
    }
    resort();
    if (!anyActive()) clearInterval(timer);
  }, POLL_MS);
}

if (table) {
  let sort = { by: "id", dir: "desc" };
  for (const th of table.querySelectorAll("th[data-sort]")) {
    const button = document.createElement("button");
    button.type = "button";
    button.className = "sort-header";
    const arrow = document.createElement("span");
    arrow.dataset.arrow = "";
    arrow.setAttribute("aria-hidden", "true");
    button.append(...th.childNodes, arrow);
    th.append(button);
    button.addEventListener("click", () => {
      const by = th.dataset.sort;
      sort = { by, dir: by === sort.by && sort.dir === "desc" ? "asc" : "desc" };
      try {
        localStorage.setItem(SORT_KEY, `${sort.by}:${sort.dir}`);
      } catch {}
      apply(sort.by, sort.dir);
    });
  }
  try {
    const [by, dir] = (localStorage.getItem(SORT_KEY) ?? "").split(":");
    if (table.querySelector(`th[data-sort="${by}"]`) && (dir === "asc" || dir === "desc")) sort = { by, dir };
  } catch {}
  apply(sort.by, sort.dir);
  follow(() => apply(sort.by, sort.dir));
}
