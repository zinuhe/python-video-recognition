<div align="center">

<img src="src/video_recognition/web/static/favicon.svg" alt="" width="96">

# Video Recognition

**Find the few security-camera clips that really show a person or an animal, with YOLO and a
vision-language model that run on your own machine.**

![Python 3.12+](https://img.shields.io/badge/python-3.12%2B-3776AB?logo=python&logoColor=white)
![YOLO11](https://img.shields.io/badge/detector-YOLO11-111F68)
![Ollama](https://img.shields.io/badge/vision-Ollama%20%C2%B7%20Qwen3--VL-000000?logo=ollama&logoColor=white)
![FastAPI](https://img.shields.io/badge/web-FastAPI-009688?logo=fastapi&logoColor=white)
![SQLite](https://img.shields.io/badge/storage-SQLite-003B57?logo=sqlite&logoColor=white)
![Ruff](https://img.shields.io/badge/lint-ruff-D7FF64?logo=ruff&logoColor=black)
[![License: MIT](https://img.shields.io/badge/license-MIT-green)](LICENSE)

</div>

Motion-triggered cameras record every shadow, gust of wind and change of light. Point this tool at
a folder of clips and it sorts them into **white** (a person or an animal was clearly there) and
**discarded**, then lets you review the results, see which animals visit and at what time, and
clean up the rest. No video or frame ever leaves your computer.

## Highlights

- **A cascade, not one big model.** YOLO checks every sampled frame in milliseconds; only the
  frames it is unsure about go to a local vision-language model (Qwen3-VL 8B through
  [Ollama](https://ollama.com)), which confirms, rejects or names the animal.
- **A rule built for false alarms.** A clip is kept only when a person or an animal is seen
  clearly for 5 seconds in a row; one blurry frame never counts.
- **Fast on a laptop.** About 6 seconds per clip on an Apple Silicon Mac with the vision model on.
  Nearly identical doubtful frames reuse the last answer, which saves about a third of the calls.
- **Finds small animals too.** An optional second pass crops the moving parts of a discarded clip
  at full resolution, for a chipmunk that YOLO cannot see in a 1920-pixel frame.
- **Made for reviewing.** A web UI with a detection timeline under every clip, hover previews,
  keyboard shortcuts, your own verdict on any clip, species you can correct, statistics by camera
  and hour, and bulk clean-up to the system Trash.
- **Tested without models.** 157 tests run on synthetic videos and a fake vision model, so they
  need neither YOLO weights nor Ollama.

## How it works

Each clip is sampled at one frame per second. YOLO11 looks at every frame: a confident detection
confirms it, an unsure one goes to Qwen3-VL through Ollama, which confirms or rejects it. A clip is
**white** when a person or an animal is confirmed for 5 seconds in a row, and **discarded**
otherwise. An optional second pass crops the moving regions of discarded clips at full
resolution, to catch animals too small for YOLO.

The per-video rule lives in [`aggregate.py`](src/video_recognition/aggregate.py). What makes it
reliable on real footage:

- **Runs per category, not per species.** YOLO and the vision model often name one animal
  differently, so a dog called "dog" and then "cat" still makes one run.
- **Impossible animals.** YOLO calls a black cat at night a "bear". Species on an editable list
  (bear, cow, horse and others) are never confirmed by YOLO alone; when the vision model names
  one, the frame still counts as an animal, without that name.
- **Typed answers.** The vision model answers in JSON that is validated with Pydantic; a request
  that hangs times out, and three failures in a row stop the scan and keep what it has.
- **Robust input.** Frames are read sequentially (seeking is inaccurate in many camera codecs),
  corrupt packets are skipped, and progress is saved after every clip.

## Quick start

You need Python 3.12+, [uv](https://docs.astral.sh/uv/) and, for the second opinion,
[Ollama](https://ollama.com). A GPU or Apple Silicon is recommended: YOLO runs on a CPU, the vision
model is slow without one.

```bash
git clone https://github.com/zinuhe/python-video-recognition.git
cd python-video-recognition
uv sync

ollama pull qwen3-vl:8b-instruct     # the vision model for doubtful frames
uv run video-recognition-web         # opens http://127.0.0.1:8150
```

`video-recognition-web` starts Ollama if it is not running, serves the UI and opens the browser;
Ctrl-C stops both. YOLO's weights are downloaded on the first scan.

## Using it

- **Scan a folder.** Pick it in the folder browser (it shows how many of its clips were already
  analyzed), choose the settings and follow the progress with an estimate of the time left.
  Several folders can be queued at once.
- **Review.** Every clip has a timeline: people above in violet, animals below in green, filled
  when confirmed. Hover a thumbnail to play it, move along the timeline to scrub, and give your
  own verdict with **✓ Sí hay** / **✕ No hay**. On a clip's page, `1` and `2` do the same and the
  arrow keys open the previous or next clip.
- **Correct the species.** On a clip's page, remove the animals the models got wrong or add the
  right one; the statistics then use yours.
- **Statistics.** Species by camera, by hour of the day (a heatmap) and by month, from Blink's
  file and folder names (`HH-MM-SS_<Camera>_NNN.mp4` inside `YY-MM-DD` folders). Every number
  links to its clips.
- **Clean up.** Check several clips (Shift + click checks a range) and move them to the Trash from
  the bar at the bottom of the window. Finder can put them back.
- **Export** your reviews as CSV to measure accuracy, or use the JSON API documented at `/docs`.

## Command line

```bash
uv run video-recognition /path/to/clips --vision -o results/report.json
```

The report lists the white, discarded and unreadable clips, with the runs, species, vision answers
and detection timeline of each. The main options (`--help` lists them all):

| Option | Default | Meaning |
|---|---|---|
| `--every` | `1` | seconds between sampled frames |
| `--min-seconds` | `5` | seconds a subject must be seen clearly in a row |
| `--max-gap` | `2` | unseen seconds tolerated inside a run |
| `--model` | `yolo11n.pt` | YOLO weights (`yolo11s/m/l/x.pt` are slower and more accurate) |
| `--vision` | off | send doubtful frames to the vision model |
| `--vision-model` | `qwen3-vl:8b-instruct` | Ollama model for doubtful frames |
| `--motion` | off | second pass over discarded clips for small animals (needs `--vision`) |
| `--motion-model` | `inkling-2-mini:26b-a5b-nvfp4` | Ollama model for those crops |
| `--impossible` | `bear,cow,...` | animals that cannot be there; empty for none |

Two maintenance commands work on the web UI's database: `video-recognition-backfill` adds the
timeline to scans made before it existed, and `video-recognition-impossible` redoes the clips that
confirmed an animal later added to the impossible list. Both reuse the stored vision answers and
keep your reviews. The database and thumbnails live in `./data`, or in
`VIDEO_RECOGNITION_DATA_DIR`.

## Privacy and security

- Both models run locally: YOLO in the process, the vision model in your own Ollama.
- The web UI listens only on `127.0.0.1`, rejects requests from other sites and DNS rebinding,
  and serves only the video files it indexed itself.
- Clips are read in place and never copied; only small thumbnails are stored. The one change ever
  made to a clip is moving it to the Trash when you ask.

## Development

```bash
uv run ruff format . && uv run ruff check . && uv run pytest
```

## Troubleshooting

<details>
<summary><b>Common problems and their fixes</b></summary>

- **"Ollama is not running":** start it with `ollama serve` or the menu bar app, or let
  `video-recognition-web` start it (it does unless you pass `--no-ollama`).
- **"model ... not available":** run the `ollama pull` command of the quick start.
- **"vision model failed 3 frames in a row":** the scan stops and keeps what it has; check that
  Ollama has enough memory, then start the scan again.
- **Very slow scans:** most of the time goes to the vision model. Sampling less often
  (`--every 2`) or leaving `--motion` off is much faster.
- **The statistics show the camera as "?":** the file names do not follow Blink's
  `HH-MM-SS_<Camera>_NNN.mp4` pattern.
- **Port already in use:** `uv run video-recognition-web --port 8160`.

</details>

## Known limits

- Very small, distant or night-time subjects are often not seen clearly enough to count, by
  design. The thresholds are a starting point: review a sample and adjust them to your cameras.
- Clips are processed one at a time, because the detector and the vision model share the GPU.
- The statistics read the camera, hour and day from Blink's file and folder names.

## License

[MIT](LICENSE)
