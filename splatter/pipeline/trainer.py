"""3D Gaussian Splatting trainer wrapper using Brush (WebGPU/wgpu CLI)."""

from __future__ import annotations

import re
import subprocess
import threading
from pathlib import Path
from typing import Callable


LogCallback = Callable[[str], None]
ProgressCallback = Callable[[str, float], None]

_STEP_RE = re.compile(r"step\s+(\d+)\s*/\s*(\d+)", re.IGNORECASE)


def train_gaussian_splat(
    brush_exe: Path,
    dataset_dir: Path,
    export_dir: Path,
    export_filename: str = "raw_splat.ply",
    total_steps: int = 15000,
    max_resolution: int = 1600,
    sh_degree: int = 3,
    log_cb: LogCallback | None = None,
    progress_cb: ProgressCallback | None = None,
    cancel_event: threading.Event | None = None,
) -> Path:
    """Train a 3D Gaussian Splat from a COLMAP dataset using Brush headless CLI."""
    export_dir.mkdir(parents=True, exist_ok=True)
    expected_ply = export_dir / export_filename
    if expected_ply.exists():
        expected_ply.unlink()

    cmd = [
        str(brush_exe),
        str(dataset_dir),
        "--total-steps",
        str(total_steps),
        "--max-resolution",
        str(max_resolution),
        "--sh-degree",
        str(sh_degree),
        "--export-path",
        str(export_dir),
        "--export-name",
        export_filename,
        "--export-every",
        str(total_steps),
    ]

    if log_cb:
        log_cb(f"Running Brush 3DGS trainer: {' '.join(cmd)}")
    if progress_cb:
        progress_cb(f"Brush: Starting 3DGS training ({total_steps} steps)...", 0.02)

    creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
    proc = subprocess.Popen(
        cmd,
        cwd=str(dataset_dir),
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        encoding="utf-8",
        errors="replace",
        creationflags=creationflags,
    )

    try:
        assert proc.stdout is not None
        for line in proc.stdout:
            if cancel_event and cancel_event.is_set():
                proc.terminate()
                raise InterruptedError("3DGS training cancelled by user.")
            cleaned = line.rstrip()
            if not cleaned:
                continue
            if log_cb:
                log_cb(cleaned)
            m = _STEP_RE.search(cleaned)
            if m and progress_cb:
                cur = int(m.group(1))
                tot = max(1, int(m.group(2)))
                pct = min(0.98, cur / tot)
                progress_cb(f"Brush: Training step {cur}/{tot}", pct)

        ret = proc.wait()
        if ret != 0:
            raise RuntimeError(f"Brush training failed with exit code {ret}.")
    except Exception:
        if proc.poll() is None:
            proc.kill()
        raise

    if not expected_ply.exists():
        # Fallback: check if brush wrote another .ply in export_dir
        plys = sorted(export_dir.glob("*.ply"), key=lambda p: p.stat().st_mtime, reverse=True)
        if plys:
            expected_ply = plys[0]
        else:
            raise RuntimeError(f"Brush finished but no .ply file was found in {export_dir}")

    if progress_cb:
        progress_cb("Brush: 3DGS training complete.", 1.0)
    return expected_ply
