# video-recognition

Find the videos that actually contain a person or an animal, and skip the rest.

Built for large folders of short clips, such as motion-triggered security camera
recordings, where most clips are false alarms: shadows, wind or changing light. Everything runs
locally: no video or frame ever leaves your machine.

## How it works

A video is not classified as a whole. It is sampled and checked in stages, so
that the expensive model only looks at the hard cases:

```
video ─▶ frames (1 per second)
          │
          ▼
        YOLO ── confident ──────────────────────▶ confirmed
          │
          └── unsure ─▶ local vision model ───────▶ confirmed / rejected
                         (via Ollama)
          │
          ▼
   per-video rule ─▶ white (keep) / discarded
```

1. **Sampling.** One frame every N seconds is read with OpenCV.
2. **Fast detector.** [YOLO](https://docs.ultralytics.com/) checks every
   sampled frame in milliseconds and keeps only people and animals.
3. **Second opinion (optional).** Frames where YOLO is unsure go to a local
   vision-language model served by [Ollama](https://ollama.com/) (Qwen3-VL by
   default). It confirms or rejects what YOLO thought it saw, and can name
   animals YOLO does not know.
4. **Per-video rule.** A video is kept (**white**) only when a person or an
   animal is seen *clearly* for several seconds in a row (5 by default), with
   short gaps tolerated. Single blurry frames never count. Everything else is
   **discarded**.
5. **Impossible animals.** YOLO knows a few animals that cannot be in a
   backyard and tends to see them anyway (a black cat at night becomes a
   "bear"). Species on an editable list are never confirmed by YOLO alone:
   those frames go to the vision model. When the vision model names one, the
   frame still counts as an animal (a rabbit it called "pig"), but the name
   is not kept as a species.

This cascade keeps runs fast: most frames never reach the slow model, and the
slow model is only used where it adds real value. When consecutive doubtful
frames are nearly identical (a static scene), the model is asked once and its
answer reused, which saves about a third of its calls on typical camera clips.

## Features

- **Web UI** to launch a scan of a folder, follow its progress, and browse the
  results with thumbnails and a player that opens at the moment of detection.
- **Detection bar** under every video: its whole length in two lanes,
  people above in violet and animals below in green, with a dot on each
  sampled frame where something was seen (filled when confirmed, a ring when
  only doubtful); frames in a row join into a line. The same bar sits under
  the player on each video's page, where a click jumps to that moment. A dot
  opens the player at that second.
- **Hover preview**: resting the mouse on a thumbnail plays the clip, muted,
  from the moment of detection.
  Moving the mouse along a video's detection bar shows the frame at that
  point in the thumbnail, and a click opens the video there.
- **Statistics** page: which species appear, on which camera, at what time of
  day (a heatmap) and how many per month, from Blink's file and folder names.
  A heatmap cell shows a card with the days of its videos on hover, and opens its video,
  or the list of its videos when there are several.
  A species seen in a single frame beside a main one in the same video (often
  the same animal, misnamed for a moment) is not counted.
- **Impossible animals** list on the home page (bear, cow, elephant, giraffe,
  horse, sheep and zebra by default): add or remove names; new scans use it,
  and the statistics leave those names out.
- **Names of one animal**: the models sometimes give one animal two names
  (marmot and groundhog). A list on the home page joins them, and the
  statistics count each video once under the main name; each video's
  species table joins them too and leaves out impossible animals.
- **Species by hand**: on a video's page, remove the animals the models got
  wrong or add the right one (a night raccoon called cat, fox and dog). The
  statistics then count the video only under your species; people stay as
  detected, and the models' answers stay visible. "Volver a lo automático"
  undoes it. An animal added to a discarded video makes it white.
- **Manual review**: give your own verdict on any video (it overrides the
  automatic one) and export the reviews as CSV, to measure accuracy and tune
  the thresholds.
- **Clean up**: move discarded videos to the system Trash, one by one or a
  selection at once. A kept (white) video goes only from its own page's
  "Mover a la papelera" button (then the next video opens) or from the trash
  icon of the statistics lists, each after a confirmation. On those lists and
  in the discarded tab, check several videos (Shift + click checks a range)
  and move them all from the bar at the bottom of the window. Videos in the Trash no longer count in the statistics.
- **Timing**: processing time per video and per scan, and an estimate of the
  time left while a scan runs.
- **JSON API** with interactive documentation at `/docs`.
- **Command line** for batch runs and scripting, with a JSON report.
- **Robust on real footage**: handles corrupt packets in camera files, times
  out a stuck model, and saves progress after every video.

## Requirements

- Python 3.12+ and [uv](https://docs.astral.sh/uv/)
- [Ollama](https://ollama.com/), only for the second-opinion stage
- A machine with a GPU or Apple Silicon is recommended. YOLO also runs on a
  CPU, but the vision model is slow without acceleration.

## Quick start

```bash
uv sync
```

Optional: pull the vision model used for doubtful frames:

```bash
ollama pull qwen3-vl:8b-instruct
```

Start everything with one command. It starts Ollama if it is not running,
serves the web UI at http://127.0.0.1:8150 and opens it in the browser;
Ctrl-C stops the server, and Ollama too if this command started it:

```bash
uv run video-recognition-web
```

Use `--no-browser`, `--no-ollama` or `--port` to change that. While changing
the code, `--reload` restarts the server on every saved `.py` file (a scan in
progress is stopped).

Or run from the command line:

```bash
uv run video-recognition /path/to/videos --vision -o results/report.json
```

YOLO weights are downloaded on the first run. Use `--help` to see every
option, such as the sampling interval, the confidence thresholds and the
number of seconds required.

YOLO misses animals that are only a few dozen pixels in a wide camera frame.
`--motion` (a checkbox in the web UI) adds a second pass over the discarded
videos: the regions that move are cropped at full resolution and sent to a
second vision model (`--motion-model`, by default `inkling-2-mini:26b-a5b-nvfp4`;
`ollama pull` it first). It finds those small animals but is much slower, so it
is off by default.
In the web UI, a finished scan that ran without it shows a button that runs
only this second pass over its discarded videos, reusing the answers already
stored; videos you reviewed by hand are skipped.

Scans made before the detection bar existed have no dots. To add them:

```bash
uv run video-recognition-backfill
```

It runs YOLO again on each video (under half a second each) and reuses the
vision answers already stored, so Ollama is not needed and no verdict
changes. Videos that already have dots, and scans still running, are
skipped, so it can be stopped and run again. `--data-dir` points it at
another data folder, and `--limit` processes only that many videos.

After adding a name to the impossible-animals list, the home page says how
many videos already analyzed have it confirmed. To redo them with the
current list:

```bash
uv run video-recognition-impossible
```

YOLO runs again and the stored vision answers are reused; the vision model is
asked only about the frames that now need it (Ollama must be running for
scans that used it). Reviews stay. `--dry-run` lists the videos without
changing anything. `--all` also redoes videos where a listed species was only
seen or named by the vision model, for after a change in the rule itself. On the command line, `--impossible` sets the list for one
run (comma-separated; empty for none).

## Output

Each run produces a report with the **white**, **discarded** and **error**
lists. For every video it records which categories were found, the longest
run in which each one was seen and where that run starts, the species
involved, what the vision model answered for each doubtful frame, and the
second of every frame where something was detected. The
web UI shows the same information visually and stores it, together with your
reviews, in a local SQLite database.

## Privacy and security

- Models run locally: YOLO in-process, the vision model through a local Ollama
  server.
- The web UI listens only on `127.0.0.1`, rejects requests that come from
  other websites, and only serves video files it has itself indexed.
- Videos are read in place and never copied. Only small thumbnails are
  stored. The only change ever made to a video is moving a discarded one to
  the Trash when you ask for it.

## Project layout

```
src/video_recognition/
  frames.py      frame sampling (OpenCV)
  detect.py      YOLO detection
  vision.py      vision-model second opinion (Ollama)
  aggregate.py   per-video rule: runs, white / discarded
  pipeline.py    one video end to end, shared by CLI and web
  cli.py         command line
  web/           FastAPI app: JSON API, HTML views, background worker
tests/           unit and web tests (no models needed)
```

## Development

```bash
uv run ruff format . && uv run ruff check .
```

```bash
uv run pytest
```

The tests use synthetic videos and fake models, so they need neither YOLO
weights nor Ollama.

## Limitations

- Accuracy depends on the footage. Very small, distant or night-time subjects
  are often not seen clearly enough to count, by design.
- The thresholds are a starting point. Review a sample of results in the web
  UI and adjust them to your cameras.
- Videos are processed one at a time, because the detector and the vision
  model share the same GPU.
