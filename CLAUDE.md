# CLAUDE.md

Detects people and animals in local videos with YOLO (ultralytics). Context
and design notes (cascade with a vision model, thresholds) live in the
user's note "Procesamiento de videos" in the vault, outside this repo.

## Commands

- `uv sync` — install
- `uv run video-recognition <videos or folders> [-o out.json]` — classify
- `uv run pytest` — tests (no model needed; they use synthetic videos)

## Architecture (`src/video_recognition/`)

- `frames.py` — samples one frame every N seconds with OpenCV. Reads
  sequentially (grab/retrieve) because seeking is inaccurate in many codecs.
  No system ffmpeg needed: opencv-python bundles its own.
- `detect.py` — YOLO in batches; keeps only `person` and the COCO animal
  classes, grouped into the categories "person"/"animal".
- `aggregate.py` — pure logic, per-frame detections → per-video verdict.
  Confident frames (>= high) count towards labels; frames with detections
  between low and high are "doubtful" — the hook for the future cascade
  with a vision model (Ollama).
- `cli.py` — finds videos, runs the pipeline, writes JSON; progress goes to
  stderr so stdout stays valid JSON.

Weights (`*.pt`), `videos/`, `results/` and JSON outputs are git-ignored.
