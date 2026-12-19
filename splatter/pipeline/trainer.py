"""3D Gaussian Splatting trainer wrapper using Brush (WebGPU/wgpu CLI)."""

from __future__ import annotations

import re
import threading
from pathlib import Path
from typing import Callable

from splatter.pipeline.process import run_tool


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
    dataset_dir = dataset_dir.resolve()
    export_dir = export_dir.resolve()
    export_dir.mkdir(parents=True, exist_ok=True)
    expected_ply = export_dir / export_filename
    previous = {p: p.stat().st_mtime_ns for p in export_dir.glob("*.ply")}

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

    adapter_error = False

    def on_line(line: str) -> None:
        nonlocal adapter_error
        if "no possible adapter available" in line.lower():
            adapter_error = True
        if log_cb:
            log_cb(line)
        match = _STEP_RE.search(line)
        if match and progress_cb:
            cur, total = map(int, match.groups())
            pct = max(0.02, min(0.98, cur / max(1, total)))
            progress_cb(f"Brush: Training step {cur}/{total}", pct)

    try:
        run_tool(cmd, dataset_dir, on_line, cancel_event)
    except RuntimeError as exc:
        if adapter_error:
            raise RuntimeError(
                "Brush could not find a compatible graphics adapter. Check your GPU driver "
                "and Vulkan support. CPU camera tracking does not provide a training device."
            ) from exc
        raise

    exports = [
        p for p in export_dir.glob("*.ply")
        if p.is_file() and p.stat().st_size and p.stat().st_mtime_ns != previous.get(p)
    ]
    if not exports:
        raise RuntimeError(f"Brush finished without writing a new .ply file in {export_dir}")
    if expected_ply not in exports:
        expected_ply = max(exports, key=lambda p: p.stat().st_mtime_ns)

    if progress_cb:
        progress_cb("Brush: 3DGS training complete.", 1.0)
    return expected_ply
