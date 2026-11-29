# CLAUDE.md

Detects people and animals in local videos with YOLO (ultralytics). Context
and design notes (cascade with a vision model, thresholds) live in the
user's note "Procesamiento de videos" in the vault, outside this repo.

## Commands

- `uv sync` — install
- `uv run video-recognition <videos or folders> [-o out.json]` — classify
- `uv run video-recognition ... --vision` — cascade; needs Ollama running and
  `ollama pull qwen3-vl:8b`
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
- `vision.py` — the cascade's second stage. `apply_vision` sends doubtful
  frames to Ollama (structured JSON output validated with Pydantic) and drops
  each frame's image afterwards, so memory stays flat on long videos. Any
  `VisionModel` (one `classify` method) works; tests use a fake one.
  Use the `-instruct` model tag: plain `qwen3-vl:8b` is the thinking variant
  and ignores `think=False`. Every request has a timeout (a stuck request
  once hung a run for an hour); 3 failures in a row raise VisionUnavailable.
- `cli.py` — finds videos, runs the pipeline, writes JSON; progress goes to
  stderr so stdout stays valid JSON. With `-o` the report is rewritten
  atomically after every video; on VisionUnavailable it stops, keeps what it
  has (`complete: false`, `stopped`) and exits 2.

Weights (`*.pt`), `videos/`, `results/` and JSON outputs are git-ignored.
