"""One-command local launcher for MisTrack Phase 0.5 (FastAPIGateway + StreamlitUI, no Docker)."""

from __future__ import annotations

import os
import signal
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent


def wait_for_backend(
    url: str,
    proc: subprocess.Popen,
    timeout_sec: float = 25.0,
) -> bool:
    """Poll FastAPIGateway directly (bypassing system proxies) until HTTP 200."""
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    deadline = time.time() + timeout_sec
    last_err: Exception | None = None

    while time.time() < deadline:
        if proc.poll() is not None:
            raise RuntimeError(f"FastAPIGateway exited early with code {proc.returncode}.")
        try:
            with opener.open(url, timeout=5.0) as resp:
                if resp.status == 200:
                    return True
        except Exception as exc:
            last_err = exc
            time.sleep(0.4)

    print(f"[MisTrack 0.5] Health check timed out. Last error: {last_err}")
    return False


def main() -> None:
    os.chdir(ROOT_DIR)
    print("[MisTrack] Initializing & seeding SQLite database...")
    subprocess.run([sys.executable, "-m", "backend.seed_db"], check=True)

    print("[MisTrack] Indexing Pipeline 03 (Advanced RAG) library documentation corpus...")
    subprocess.run([sys.executable, "-m", "backend.ingest_docs"], check=True)

    print("[MisTrack 0.5] Starting FastAPIGateway on http://127.0.0.1:8000 ...")
    backend_proc = subprocess.Popen(
        [
            sys.executable,
            "-m",
            "uvicorn",
            "backend.gateway:app",
            "--host",
            "127.0.0.1",
            "--port",
            "8000",
        ]
    )

    # Poll /api/curriculum so startup verifies FastAPI + SQLite without stalling if Ollama is offline
    if not wait_for_backend("http://127.0.0.1:8000/api/curriculum", backend_proc):
        backend_proc.terminate()
        raise RuntimeError("FastAPIGateway failed to start within 25 seconds.")

    print("[MisTrack 0.5] FastAPIGateway is healthy!")
    print("[MisTrack 0.5] Launching StreamlitUI -> Open http://127.0.0.1:8501 in your browser ...")
    frontend_proc = subprocess.Popen(
        [
            sys.executable,
            "-m",
            "streamlit",
            "run",
            str(ROOT_DIR / "frontend" / "app.py"),
            "--server.port",
            "8501",
            "--server.headless",
            "true",
        ]
    )

    shutting_down = False

    def shutdown(_sig=None, _frame=None) -> None:
        nonlocal shutting_down
        if shutting_down:
            return
        shutting_down = True
        print("\n[MisTrack 0.5] Shutting down services...")
        for proc in (frontend_proc, backend_proc):
            if proc.poll() is None:
                proc.terminate()
        for proc in (frontend_proc, backend_proc):
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                proc.kill()
        if _sig is not None:
            sys.exit(0)

    signal.signal(signal.SIGINT, shutdown)
    signal.signal(signal.SIGTERM, shutdown)

    try:
        frontend_proc.wait()
    finally:
        shutdown()


if __name__ == "__main__":
    main()