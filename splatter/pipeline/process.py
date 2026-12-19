"""Run a pipeline tool with live logs and cancellation, even during silent work."""

from __future__ import annotations

import subprocess
import threading
from pathlib import Path
from queue import Empty, SimpleQueue
from typing import Callable


def check_cancelled(cancel_event: threading.Event | None) -> None:
    if cancel_event is not None and cancel_event.is_set():
        raise InterruptedError("Cancelled by user.")


def run_tool(
    cmd: list[str],
    cwd: Path,
    log_cb: Callable[[str], None] | None = None,
    cancel_event: threading.Event | None = None,
) -> None:
    check_cancelled(cancel_event)
    with subprocess.Popen(
        cmd,
        cwd=cwd,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        encoding="utf-8",
        errors="replace",
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
    ) as proc:
        lines: SimpleQueue[str | None] = SimpleQueue()

        def read_output() -> None:
            assert proc.stdout is not None
            try:
                for line in proc.stdout:
                    lines.put(line.rstrip())
            finally:
                lines.put(None)

        reader = threading.Thread(target=read_output, daemon=True)
        reader.start()
        try:
            while True:
                check_cancelled(cancel_event)
                try:
                    line = lines.get(timeout=0.1)
                except Empty:
                    continue
                if line is None:
                    break
                if line and log_cb:
                    log_cb(line)
            while proc.poll() is None:
                check_cancelled(cancel_event)
                try:
                    proc.wait(timeout=0.1)
                except subprocess.TimeoutExpired:
                    continue
            check_cancelled(cancel_event)
            if proc.returncode:
                raise RuntimeError(f"Command failed with exit code {proc.returncode}: {subprocess.list2cmdline(cmd)}")
        finally:
            if proc.poll() is None:
                proc.kill()
                proc.wait()
            reader.join()
