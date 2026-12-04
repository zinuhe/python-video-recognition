// Wording shared by the pages' scripts; the server's templates say the same.

// Like the `status_badge` macro.
export const STATUS_LABELS = {
  queued: "en cola", running: "procesando", done: "terminado", stopped: "detenido", failed: "falló",
};

export const isActive = (status) => status === "queued" || status === "running";

// Like the server's `duration` filter.
export function duration(seconds) {
  const s = Math.round(seconds);
  if (s < 60) return `${s} s`;
  const m = Math.round(s / 60);
  return m < 60 ? `${m} min` : `${Math.floor(m / 60)} h ${String(m % 60).padStart(2, "0")} min`;
}
