"""`video-recognition-web`: one command that brings up everything the web UI
needs (Ollama for the vision model, the server, a browser tab) and takes it
down again on Ctrl-C."""

import argparse
import logging
import os
import shutil
import socket
import subprocess
import threading
import time
import webbrowser
from collections.abc import Callable, Iterator
from contextlib import contextmanager, nullcontext
from pathlib import Path

import httpx

log = logging.getLogger("video_recognition.launcher")

DEFAULT_PORT = 8150
OLLAMA_URL = os.environ.get("OLLAMA_HOST", "http://127.0.0.1:11434")
STARTUP_TIMEOUT_S = 30.0


def answers(url: str) -> bool:
    try:
        return httpx.get(url, timeout=1.0).is_success
    except httpx.HTTPError:
        return False


def port_in_use(port: int) -> bool:
    with socket.socket() as s:
        return s.connect_ex(("127.0.0.1", port)) == 0


def wait_for(check: Callable[[], bool], timeout_s: float = STARTUP_TIMEOUT_S) -> bool:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if check():
            return True
        time.sleep(0.5)
    return False


def _start_ollama() -> Callable[[], None]:
    """Start Ollama the way the user's `ollama-up` does (a Homebrew service,
    which keeps its configured environment); fall back to `ollama serve`.
    Returns the function that stops it."""
    if shutil.which("brew"):
        subprocess.run(["brew", "services", "run", "ollama"], check=True, capture_output=True)
        return lambda: subprocess.run(["brew", "services", "stop", "ollama"], capture_output=True)
    process = subprocess.Popen(
        ["ollama", "serve"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, start_new_session=True
    )

    def stop() -> None:
        process.terminate()
        process.wait(timeout=10)

    return stop


@contextmanager
def ollama_running() -> Iterator[None]:
    """Make sure Ollama answers while the block runs. Only an Ollama started
    here is stopped afterwards; one that was already running is left alone."""
    version_url = f"{OLLAMA_URL.rstrip('/')}/api/version"
    if answers(version_url):
        log.info("Ollama already running")
        yield
        return
    if not shutil.which("ollama"):
        log.warning("Ollama is not installed: scans with the vision model will fail")
        yield
        return
    log.info("Starting Ollama")
    try:
        stop = _start_ollama()
    except (OSError, subprocess.CalledProcessError) as e:
        log.warning("Could not start Ollama (%s): scans with the vision model will fail", e)
        yield
        return
    if not wait_for(lambda: answers(version_url)):
        log.warning("Ollama did not answer after %.0f s", STARTUP_TIMEOUT_S)
    try:
        yield
    finally:
        log.info("Stopping Ollama")
        stop()


def open_when_ready(url: str) -> None:
    """Open the browser once the server answers, without blocking it."""

    def run() -> None:
        if wait_for(lambda: answers(f"{url}/api/jobs")):
            webbrowser.open(url)

    threading.Thread(target=run, daemon=True).start()


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        prog="video-recognition-web",
        description="Start the web UI (and Ollama if needed) and open it in the browser. Ctrl-C stops it.",
    )
    ap.add_argument("--port", type=int, default=int(os.environ.get("PORT", DEFAULT_PORT)))
    ap.add_argument("--no-browser", dest="browser", action="store_false", help="do not open a browser tab")
    ap.add_argument("--no-ollama", dest="ollama", action="store_false", help="do not start Ollama")
    ap.add_argument(
        "--reload",
        action="store_true",
        help="restart the server when the code changes (a scan in progress is stopped)",
    )
    return ap.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    import uvicorn

    from .app import create_app

    args = parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)  # one line per health check otherwise
    url = f"http://127.0.0.1:{args.port}"

    if port_in_use(args.port):
        if answers(f"{url}/api/jobs"):
            log.info("Already running at %s", url)
            if args.browser:
                webbrowser.open(url)
            return 0
        log.error("Port %d is taken by another program; use --port", args.port)
        return 1

    with ollama_running() if args.ollama else nullcontext():
        if args.browser:
            open_when_ready(url)
        log.info("Web UI at %s (Ctrl-C to stop)", url)
        if args.reload:
            # Reloading needs the app as an import string. Only .py changes
            # restart it (templates and static files are read fresh anyway),
            # and Ollama keeps running.
            package = Path(__file__).resolve().parent.parent
            uvicorn.run(
                "video_recognition.web.app:create_app",
                factory=True,
                host="127.0.0.1",
                port=args.port,
                reload=True,
                reload_dirs=[str(package)],
            )
        else:
            uvicorn.run(create_app(), host="127.0.0.1", port=args.port)
    return 0
