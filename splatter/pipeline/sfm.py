"""COLMAP Structure-from-Motion (SfM) runner for camera pose estimation."""

from __future__ import annotations

import threading
from pathlib import Path
from typing import Callable

from splatter.pipeline.process import run_tool


LogCallback = Callable[[str], None]
ProgressCallback = Callable[[str, float], None]


def run_colmap_sfm(
    colmap_exe: Path,
    workspace_dir: Path,
    images_dir: Path,
    camera_model: str = "OPENCV",
    use_gpu: bool = True,
    num_frames: int = 80,
    log_cb: LogCallback | None = None,
    progress_cb: ProgressCallback | None = None,
    cancel_event: threading.Event | None = None,
) -> Path:
    """Run COLMAP feature extraction, matching, and sparse mapping.

    Returns the path to the sparse reconstruction directory (workspace_dir / 'sparse' / '0').
    """
    workspace_dir = workspace_dir.resolve()
    images_dir = images_dir.resolve()
    workspace_dir.mkdir(parents=True, exist_ok=True)
    db_path = workspace_dir / "database.db"
    sparse_dir = workspace_dir / "sparse"
    sparse_dir.mkdir(parents=True, exist_ok=True)

    if db_path.exists() or any(sparse_dir.iterdir()):
        raise FileExistsError("COLMAP requires a fresh workspace without a database or sparse model.")

    gpu_flag = "1" if use_gpu else "0"
    colmap = str(colmap_exe)

    if progress_cb:
        progress_cb("COLMAP: Extracting SIFT features...", 0.10)
    run_tool(
        [
            colmap,
            "feature_extractor",
            "--database_path",
            str(db_path),
            "--image_path",
            str(images_dir),
            "--ImageReader.single_camera",
            "1",
            "--ImageReader.camera_model",
            camera_model,
            "--FeatureExtraction.use_gpu",
            gpu_flag,
        ],
        cwd=workspace_dir,
        log_cb=log_cb,
        cancel_event=cancel_event,
    )

    if progress_cb:
        progress_cb("COLMAP: Matching features across video frames...", 0.45)

    # Sequential matcher with loop detection is ideal for ordered video frames;
    # exhaustive matcher is great for smaller frame counts.
    if num_frames <= 70:
        matcher_cmd = [
            colmap,
            "exhaustive_matcher",
            "--database_path",
            str(db_path),
            "--FeatureMatching.use_gpu",
            gpu_flag,
        ]
    else:
        matcher_cmd = [
            colmap,
            "sequential_matcher",
            "--database_path",
            str(db_path),
            "--SequentialMatching.overlap",
            "12",
            "--SequentialMatching.quadratic_overlap",
            "1",
            "--FeatureMatching.use_gpu",
            gpu_flag,
        ]

    run_tool(matcher_cmd, cwd=workspace_dir, log_cb=log_cb, cancel_event=cancel_event)

    if progress_cb:
        progress_cb("COLMAP: Reconstructing sparse 3D camera poses...", 0.75)

    run_tool(
        [
            colmap,
            "mapper",
            "--database_path",
            str(db_path),
            "--image_path",
            str(images_dir),
            "--output_path",
            str(sparse_dir),
        ],
        cwd=workspace_dir,
        log_cb=log_cb,
        cancel_event=cancel_event,
    )

    model_dir = sparse_dir / "0"
    if not all((model_dir / name).is_file() for name in ("cameras.bin", "images.bin", "points3D.bin")):
        raise RuntimeError(
            "COLMAP failed to reconstruct a sparse 3D model. "
            "Try increasing target frames or ensuring the video has smooth camera motion."
        )

    if progress_cb:
        progress_cb("COLMAP: Camera tracking complete.", 1.0)
    return model_dir
