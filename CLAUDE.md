# CLAUDE.md

Detects people and animals in local videos with YOLO (ultralytics). The
project's working context (status, decisions, pending work, the user's
rules) lives in the user's Obsidian note `video-recognition.md`; the first
design notes (cascade with a vision model, thresholds) in "Procesamiento de
videos". Both are in the vault, outside this repo. The README holds only
what a README should.

## Commands

- `uv sync` — install
- `uv run video-recognition <videos or folders> [-o out.json]` — classify
- `uv run video-recognition ... --vision` — cascade; needs Ollama running and
  `ollama pull qwen3-vl:8b`
- `uv run video-recognition-web` — one command for the web UI
  (`web/launcher.py`): starts Ollama if it is down (`brew services run
  ollama`, like the user's `ollama-up`; stopped again on exit only if it
  started it), serves http://127.0.0.1:8150 and opens the browser. If the UI
  is already running it just opens the browser. `--no-browser`, `--no-ollama`,
  `--port`, `--reload` (uvicorn reload on .py changes, via the import string
  `video_recognition.web.app:create_app` with `factory=True`; a restart stops
  a scan in progress, which shows as `stopped`). The user runs it as `videos-up` (in `~/.bash_aliases`). They do
  not want it as a launchd/background service. The preview config passes
  `--no-browser`.
- `uv run video-recognition-backfill [--data-dir data]` — adds the detection
  timeline to results stored before it existed (`web/backfill.py`): YOLO only,
  reusing the stored vision answers (`pipeline.rebuild_timeline`), no Ollama,
  ~0.4 s per video; skips filled videos and active jobs. Checked on 330 real
  videos: confirmed frames per category equal the stored `category_runs`.
- `uv run video-recognition-impossible [--data-dir data] [--dry-run] [--all]` —
  redoes stored videos that confirmed a species now on the impossible list
  (`web/impossible.py`, `pipeline.reanalyze`): YOLO again, stored answers
  reused (crops too), the vision model asked only for frames doubtful now;
  updates white/summary/result/thumbnail, keeps reviews and `seconds`. First
  run (2026-12-08, backup `data/app-before-impossible-2026-12-08.db`): 34
  videos, ~4.5 min, no verdict changed. `--all` uses `db.videos_mentioning`
  (also seen-only names and vision answers) to apply a rule change; it keeps
  matching afterwards, so it is not the default.
- `uv lock --upgrade --exclude-newer "7 days" && uv sync` — update the
  dependencies, skipping releases younger than a week: compromised releases
  are usually caught within days (the user asked for updates after a wave of
  supply-chain attacks, 2026-12-09). The cutoff is not stored in `uv.lock`, so
  a plain `uv sync` does not re-resolve. Then check the locked versions
  against OSV (`uv export --no-hashes --all-groups` to `api.osv.dev/v1/querybatch`),
  run the tests and one real video through the CLI (tests do not use YOLO).
  Restart the web UI afterwards: a running server keeps the old modules.
- `uv run ruff format . && uv run ruff check .` — format and lint (must pass)
- `uv run pytest` — tests (no YOLO or Ollama needed: synthetic videos and a
  fake vision model)

## Architecture (`src/video_recognition/`)

- `frames.py` — samples one frame every N seconds with OpenCV. Reads
  sequentially (grab/retrieve) because seeking is inaccurate in many codecs.
  No system ffmpeg needed: opencv-python bundles its own.
- `detect.py` — YOLO in batches; keeps only `person` and the COCO animal
  classes, grouped into the categories "person"/"animal".
- `aggregate.py` — pure logic, per-frame detections → per-video verdict.
  Confident frames (>= high) confirm labels; frames with detections
  between low and high are "doubtful". When the vision model checked a
  doubtful frame, its answer replaces YOLO's unsure labels in that frame.
  The user's rule: a video is "white" only if a person or an animal is
  confirmed for >= 5 s in a row (gaps up to 2 s tolerated); unclear
  sightings never count. Runs are per category, not per species (YOLO and
  the vision model name the same animal differently). Run lengths allow a
  small tolerance because stream timestamps jitter by a frame.
  The JSON report has `white`, `discarded` and `errors` lists.
  `VideoResult.timeline` keeps every frame with a detection as
  `(time, person, animal)`, each state 0, `SEEN` (detected, not confirmed) or
  `CONFIRMED`; the web draws it as dots.
  `Thresholds.impossible` (from `Settings.impossible`, default
  `pipeline.IMPOSSIBLE_SPECIES`: YOLO's animals that cannot be in a Montreal
  backyard) are never confirmed: YOLO's sightings of them make the frame
  doubtful (`Thresholds.sure`, `needs_vision(..., impossible)`, `RunWatch`),
  and the vision model naming one confirms the frame's category (animal) but
  is not kept as a species (first version dropped the frame: a night rabbit
  the crop model called "pig" once fell from 5 s to 3 s and was discarded). Found because
  yolo11n calls a black cat at night "bear" at 0.86 (17 "bear" videos, each
  also showing another animal). Old jobs' settings lack the key and get the default.
- `vision.py` — the cascade's second stage. `apply_vision` sends doubtful
  frames to Ollama (structured JSON output validated with Pydantic) and drops
  each frame's image afterwards, so memory stays flat on long videos. Any
  `VisionModel` (one `classify` method) works; tests use a fake one.
  With `reuse` (default; `--no-vision-reuse` / `Settings.vision_reuse` turn it
  off), a doubtful frame nearly identical to the last frame the model answered
  (`fingerprint`/`nearly_identical`: 160x90 gray, <=0.1% of pixels changed by
  >25) gets that answer with `VisionCheck.reused_from_s` set. Calibrated on
  302 real clips: 34% fewer calls, 1 borderline verdict changed. Qwen is not
  stable on ambiguous static frames (flips between answers on identical
  images), so reuse also makes those runs consistent.
  Use the `-instruct` model tag: plain `qwen3-vl:8b` is the thinking variant
  and ignores `think=False`. Every request has a timeout (a stuck request
  once hung a run for an hour); 3 failures in a row raise VisionUnavailableError.
- `motion.py` — optional second pass over discarded videos (`Settings.motion`,
  `--motion`, the "Buscar animales pequeños" checkbox; off by default; needs
  vision). YOLO sees frames at 640 px, so a ~40 px animal in a 1920 px Blink
  frame is invisible to it and never reaches the vision model (found on a
  chipmunk clip: 0 detections in 61 frames). It computes a background
  (per-pixel median of small gray frames); regions that differ become square
  full-resolution crops (`Box`), and `apply_vision` sends up to 2 per frame to
  the crop model, only for frames where YOLO saw nobody. `VisionCheck.crop`
  records where. Reuse works per crop position. Bigger YOLO input (1280/1920)
  was tried and does not help.
  Cost control: crops only every other sampled second, and no more once the
  video is already white (`aggregate.RunWatch`), so a white video's stored run
  can be shorter than the real sighting. Two crops per frame, not one:
  shimmering pool water is often the biggest region.
  Crop model: `Settings.motion_model` / `--motion-model`, default
  `vision.MOTION_MODEL` (Inkling 2 Mini, MLX build). Compared on real clips
  (31 discarded 24-06 videos): Qwen alone on crops recovered 5 real animals;
  Inkling alone 9 real + 1 false white (it invents people on foggy night
  frames, 20 of 120 whole-frame answers differed from Qwen's); Qwen on whole
  frames + Inkling on crops: 9 real, 0 false, ~52 s per discarded video.
  Inkling (23 GB) and Qwen (8 GB) do not fit in the GPU share of the 36 GB Mac
  together, so Ollama swaps them: hence a separate pass. The worker and the
  CLI run every first pass (Qwen), then `pipeline.recheck_motion` on each
  discarded video, which reruns YOLO, reuses the first pass's answers for
  doubtful frames (`apply_vision(known=...)`, matched by frame time) and asks
  only crops (`crop_vision`). Each model loads once per job. The web updates
  the video row in place (`db.update_video`), adds the time to its seconds,
  and shows "animales pequeños i/n" in `current`; worker engines are
  `worker.Engine(process, recheck)` (a plain function means no second pass).
  A finished job without it can get the second pass alone (job page button,
  `POST /jobs/{id}/motion`, also under `/api`): `db.queue_recheck` sets
  `jobs.recheck` and `motion` in its settings and requeues it; the worker then
  runs `_run_recheck` over `worker.recheck_candidates` (discarded, unreviewed,
  not trashed, no crop answer yet, so an interrupted one goes on), with the
  first pass's answers read back from the stored result (`stored_checks`).
  `services.recheck_problem` says when it is not allowed (no vision, already
  done, job not finished).
  The MLX build has no structured output (Ollama answers 501): `OllamaVision`
  then asks for the JSON in the prompt (`JSON_HINT`) and reads it from the
  text; it also reasons ~200 hidden tokens per image even with think=False
  (~4 s per crop).
- `cli.py` — finds videos, runs the pipeline, writes JSON; progress goes to
  stderr so stdout stays valid JSON. With `-o` the report is rewritten
  atomically after every video; on VisionUnavailableError it stops, keeps what it
  has (`complete: false`, `stopped`) and exits 2.

- `pipeline.py` — `Settings` and `process_video`, shared by the CLI and the web.

### Web (`src/video_recognition/web/`)

FastAPI + Jinja, server-rendered, no JS build step. Local only (127.0.0.1).
Used only in a desktop browser on the user's Mac: no mobile or responsive
code (no viewport meta, no small-screen media queries) and no frameworks; keep
the frontend as light as possible.
Page scripts load as `<script type="module">` (deferred, and each file has its
own scope: two plain scripts on one page once clashed over a `const`).
Two routers over the same services: `api.py` (JSON under `/api`, Pydantic
models, documented at `/docs`) and `views.py` (HTML). Every HTML action is a
plain form POST answered with a 303 redirect, so pages work without JS;
`static/js/` only adds live progress, seeking and shortcuts.

- `app.py` — `create_app(data_dir, engines, *, start_worker, allowed_hosts, trash)`
  is a factory so tests get their own database and a fake engine; never
  import a global app. HTTP errors render `error.html` for browsers and JSON
  for `/api`.
- `deps.py` — `Annotated` dependencies (`DbDep`, `JobDep`, `VideoDep`, …) and
  the Jinja environment (`static_url` adds the file mtime for cache busting).
  Path params like `job_id` are consumed by `JobDep`/`VideoDep`; ruff's
  FAST003 cannot see that and is ignored for those two files.
- `models.py` — `JobStatus`/`Review` StrEnums, frozen dataclasses for stored
  rows (`Job`, `Video`), and the API schemas. `JobCreate` validates the folder
  (exists, holds videos) and is used by both the form and the API; the form
  re-renders with per-field errors and status 422.
- `services.py` — actions shared by both routers (queue, cancel, CSV export).
- `folders.py` — backs the folder picker (`/api/folders`): a browser cannot
  give a page a real folder path, so the server lists folders. Each subfolder
  shows its video count (2 levels deep, counted in parallel); the folder's
  total is the sum of those. A count stops early at 2000 videos or 200
  folders read (`video_count_capped`: "at least"), which keeps ~/ and / under
  ~150 ms; a camera archive month (~30 day folders) is always counted fully.
  `picker.js` sorts the list client-side by name (numeric-aware) or by count
  (most first); the choice is kept in localStorage.
  Each count also says how many of those videos are already in the database
  (`analyzed_count`, matched by path against `db.analyzed_paths()`, from any
  job); the picker shows a green check when all are analyzed, orange when
  only some (or the count stopped early), nothing when none.
  Folders can be checked (across listings) to queue several scans at once:
  the form's `folder` field is a textarea with one path per line, and
  `views.create_job` queues one job per folder with the same settings (the
  API's `JobCreate` stays one folder). If any folder is invalid nothing is
  queued; several jobs redirect to the home list, one to its job page.
- `security.py` — rejects cross-site writes (Origin/Referer check);
  `TrustedHostMiddleware` blocks DNS rebinding. Tests use base_url
  `http://127.0.0.1:8150`.
- Timing: `videos.seconds` is each video's processing time; `SELECT_JOBS`
  sums it into `Job.seconds`, and `Job.eta_s` estimates the time left from the
  average so far (shown on the job page, updated live by `job.js`). The
  `duration` Jinja filter and its JS twin in `static/js/format.js` (shared by
  the page scripts, with the status labels) format it the same way.
  The home list follows queued/running jobs too: `jobs.js` polls `/api/jobs`
  and rewrites the cells marked `data-cell` until none is active. Imports of
  `format.js` are relative, so they do not get `static_url`'s cache busting.
  Hours of the day always show two digits (`hour_range` filter in `deps.py`:
  "04:00–04:59"; heatmap columns "04").
- `worker.py` — one background thread runs queued jobs one at a time (YOLO
  and the vision model share the GPU). `EngineFactory` builds the per-job
  video processor; tests replace it so they need no YOLO or Ollama. Jobs left
  `running` by a previous process are marked `stopped` on startup.
- Reviews are the user's own verdict (`Review.WHITE` / `Review.DISCARDED`,
  buttons "✓ Sí hay" / "✗ No hay"), not "right/wrong": `Video.verdict` is the
  review if set, else the automatic `white`, and decides the tab, the white
  count and the API filter. `Video.corrected` marks overrides; the CSV export
  compares automatic vs human. `db.py` migrates old 'ok'/'wrong' values.
- Trashing: only videos whose final verdict is discarded (`Video.can_trash`)
  can be moved to the Trash, one at a time (icon) or the ones checked in the
  discarded tab (checkboxes join the `bulk-trash` form via `form=""`; each
  sits next to its tile's trash icon, `.trash-group`, by the user's choice).
  Several at once: `macros.select_all` above the grid and `macros.bulk_bar`
  below it (a job's Descartados tab, and the statistics lists with
  `any_verdict` and a `warn` line in the question). With JS (`trash.js`) the
  bar is sticky at the bottom of the window and shows only while something is
  checked ("N seleccionados · size", "Quitar selección"); Shift+click sets a
  range of boxes; one confirmation, then `POST /api/videos/trash`
  (`VideosTrashIn`: ids of any job, `any_verdict`; answers moved/skipped) and
  the moved tiles leave in place, the skipped stay checked. Without JS the
  form posts to `/jobs/{id}/trash` or `POST /videos/trash` (back to `next`
  with `trashed`/`not_trashed`). `static/js/tiles.js` holds what inplace.js
  and trash.js share (toast, removing tiles, counts); it must have no side
  effects on import.
  `services.trash_videos` uses send2trash so Finder can put them back; the
  row stays with `deleted_at` set and drops out of the lists. `create_app`
  takes a `trash` function so tests never touch the real Trash.
  Exception (user's choice, 2026-12-08): the video page's own button
  (`trash_button(..., video_page=true)`, form field `video_page`,
  `trash_videos(any_verdict=True)`) moves any video not yet trashed, white
  ones too; trash.js asks first (`data-confirm`) when it is not discarded.
  It then opens the next video (else the previous, else the job's tab) with
  `?moved=` for the flash (`views.neighbours`). The statistics lists
  (`stats_videos.html`) have the same for each tile
  (`video_tile(inplace=true, any_trash=true)`: form fields `next` and
  `any_verdict`). With `next` the route returns there with `?moved=` (the job
  page and the lists show it without JS) or answers 409 when nothing moved;
  `local_url` keeps it on this site. The job grids, bulk form and API stay
  discarded-only. Trashed videos do not count in the statistics, white
  or discarded (`stats.compute` skips `deleted_at`; user's choice).
- In-place tile buttons (`static/js/inplace.js`, job tabs and statistics
  lists, forms marked `data-inplace`): reviews and trash icons go by
  `fetch(..., {redirect: "manual"})`, an `opaqueredirect` is success, so the
  page keeps its scroll position (the user works down long grids). The grid's
  `data-keeps` is the verdict its tiles have; a video whose verdict changes
  (review, or a cleared review falling back to `data-auto`) or that is
  trashed leaves it, and `[data-count="<verdict>"]` (tab labels, the list's
  heading, with `data-plural`) move by one. Otherwise the buttons and the
  "confirmado / corregido a mano" note are redrawn as the template would. A
  `.toast` says what happened (red on failure, tile untouched); focus goes
  to the next tile; `tiles-changed` makes trash.js recount the bulk
  selection. Build the `FormData` before disabling the buttons (a disabled
  submitter's value is not sent). The job header's "revisados a mano"
  numbers update on the next load.
- `db.py` — plain sqlite3, one connection per call (WAL), returns the
  dataclasses. `update_job`/`add_video` only accept whitelisted columns.
  Video files are served only by id (paths the worker stored), with range
  requests so the player can seek.
- Detection bar: `macros.detection_bar` draws `result.timeline` under each
  tile as an inline SVG, server-side (people lane above in `--person` violet,
  animals below in `--animal` green; filled confirmed, hollow seen; frames
  next to each other in the same state join into one line, via the
  `lane_segments` filter in `deps.py`; the `.legend` above the grid names the
  colors; `detection_legend` is the macro). Each dot links to
  `/videos/{id}?t=…`, which starts the player there instead of `start_s`. The
  video page shows the same bar under the player with `seek=true`: its links
  carry `data-seek`, so `video.js` seeks instead of reloading, and moves a
  playhead over the bar. No bar for results without a timeline.
- Hover preview: `preview.js` (job page) plays the clip muted over the
  thumbnail from `data-start` after 300 ms, one at a time, looping that part,
  and unloads it on mouseleave.
  Hovering a tile's detection bar scrubs instead (same file): the thumbnail
  shows the frame under the mouse (one paused `<video>`, one seek at a time,
  the next on `seeked`), a `.scrub-line` marks the spot, the `.at` badge shows
  the time and is restored on mouseleave; a click on the bar outside a dot or
  line opens `/videos/{id}?t=` there (`.dots` carries `data-duration` and
  `data-href`). Not on the video page, which has the real player.
- Impossible species: the editable list lives in the `preferences` table
  (key `impossible`, JSON; default `IMPOSSIBLE_SPECIES` until edited), shown
  as chips on the home page (`POST /impossible`, `/impossible/remove`; API
  `GET/PUT /api/impossible-species`; `services.add_impossible` validates
  lowercase English names, no people). `queue_job` copies it into each new
  job's settings. The home page counts stored videos that still confirm a
  listed species (`db.videos_naming`) and shows the command that redoes them.
- Names of one animal: `preferences` key `aliases` (JSON other name -> main
  name; default `models.DEFAULT_ALIASES` until edited), chips on the home page
  (`POST /aliases` with `name`/`same_as`, `/aliases/remove`; API
  `GET/PUT /api/species-aliases`). Display only: stats count a video once
  under the main name (`stats.species_of`), and the video page's species
  table joins them too (`stats.species_lines`: "también como coati", and
  impossible species left out); stored results keep the model's names, and
  the vision-model list shows them as answered. No chains: `add_alias` refuses a main name that is itself an alias
  and moves names joined into the new alias along with it. In the data then
  (2026-12-08) only marmot/groundhog were truly one animal; rat/mouse,
  duck/bird and rodent are left apart on purpose.
- Species by hand (user's request, 2026-12-08: a night raccoon the models
  called cat, raccoon, fox and dog): `videos.manual_species` (JSON list, NULL
  = the models'; added by migration) replaces the models' animals in
  `stats.species_of`; people stay as detected, aliases and the impossible
  list still apply. The video page's species card shows the counted animals
  as chips (`stats.animal_species`): × removes one, the field adds one
  (`POST /videos/{id}/species` with `remove` / `add` / `reset`, forms aim at
  `#species-title` so the page stays on the card, errors re-render with 422;
  API `PUT /api/videos/{id}/species`, null resets). `services.set_species`
  validates like the impossible list, stores main names, stores None when the
  list equals the models' (not a correction), and sets the review to white
  when an animal is added to a discarded video. `Video.shown_summary` puts
  the user's species in the summary line (tiles, video header). Rows updated
  in place (backfill, impossible, motion recheck) keep it, like reviews; a
  new job's rows start without it. Not trashed videos only.
- `stats.py` + `/stats` ("Estadísticas" in the nav): over `db.latest_videos()`
  (each path once, newest job). Camera and hour come from Blink's file name
  `HH-MM-SS_<Camera>_NNN.mp4`, the day from the `YY-MM-DD` folder
  (`parse_clip`; tiles show it as `clip_date`: 2024-Feb-10, Spanish month
  abbreviations). Trashed videos are left out entirely. A video counts when
  its final verdict is white; species are
  its `result.labels`, joined by the aliases, minus the current impossible
  list ("sin especie" if none is left), and minus a species confirmed in a
  single frame when another of its category has more frames in that video
  (a far dog Qwen called "duck" once between "dog" answers; on 2026-12-08 this
  dropped ~60 such species-video pairs, e.g. cat 50 -> 37, duck 4 -> 1). Shows
  totals, a species x hour heatmap (top 10, scaled per row, server-rendered
  table with `color-mix`), a species table per camera and per-month bars;
  `?camera=` filters. In the species table each count (total and per camera)
  links to its videos (`videos_link`: the video itself when there is one,
  else `/stats/videos?species=&camera=`, where `hour` is optional; ids in
  `SpeciesRow.ids` / `ids_by_camera`). Row names: persona in `--person` violet, "sin especie"
  muted and italic (`species_class` macro, `th.kind-*`), in both tables. `SpeciesRow.ids_by_hour` keeps the video ids per hour
  (`by_hour` is their counts): a cell with one video links to it, with
  several to `/stats/videos?species=&hour=&camera=` (`stats_videos.html`,
  tiles newest first via `stats.cell_videos`, recomputed with the same
  filters, so a review that moves a video out of white drops it from there).
  Hovering or focusing a cell shows a card (pure CSS, `.cell-tip`, no
  `title`): only the days, newest first under their
  year ("Sábado 5 jul", "×2" when a day repeats; 10 days at most, then
  "y N días más"; `Stats.cell_days` -> `CellDays`, `stats.day_label`), with a
  dot in the row's lane color. Cells from 16 h open it leftwards so it stays
  inside the table. The link's `aria-label` gives count, species and hour,
  and `aria-describedby` points at the card.
- `macros.video_tile` is the grid tile (thumbnail with hover preview,
  detection bar, name, review buttons; `trashing` adds the checkbox, size and
  trash button), shared by the job page and the stats cell page.
- Templates: `macros.html` holds `review_buttons` and `status_badge`; keep
  accessibility attributes (`aria-pressed`, `aria-current`, labels) intact.
- Runtime data (`app.db`, `thumbs/`) lives in `VIDEO_RECOGNITION_DATA_DIR`
  (default `./data`, git-ignored).

Weights (`*.pt`), `videos/`, `results/`, `data/` and JSON outputs are git-ignored.
