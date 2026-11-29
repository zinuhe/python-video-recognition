// Sortable jobs table: the headers marked data-sort become buttons. A first
// click sorts by that column, largest first; a second click flips it. The
// table starts newest first (by #), as the server renders it, and the last
// choice is remembered; storage may be unavailable.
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
}
