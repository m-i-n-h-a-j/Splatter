"""End-to-end orchestrator for Video -> Smart Frames -> COLMAP -> Brush 3DGS -> Blender PLY."""

from __future__ import annotations

import re
import threading
from dataclasses import dataclass
from itertools import count
from pathlib import Path
from typing import Callable

from splatter.config import PipelineConfig
from splatter.pipeline.hardware import HardwareInfo, detect_hardware
from splatter.pipeline.ply_blender import PlyPostprocessReport, postprocess_ply_for_blender
from splatter.pipeline.process import check_cancelled
from splatter.pipeline.sfm import run_colmap_sfm
from splatter.pipeline.smart_frames import FrameExtractionReport, extract_smart_frames
from splatter.pipeline.tool_manager import ToolPaths, discover_tools, install_missing_tools
from splatter.pipeline.trainer import train_gaussian_splat


StageCallback = Callable[[int, str, float], None]
LogCallback = Callable[[str], None]


@dataclass(frozen=True)
class PipelineResult:
    """Final artifacts produced by a complete Splatter run."""

    project_dir: Path
    frames_report: FrameExtractionReport
    sparse_model_dir: Path
    raw_ply_path: Path
    blender_ply_path: Path
    blender_report: PlyPostprocessReport


def _validate_project_name(name: str) -> None:
    # A project name is used both as a directory and as a filename stem.
    if (
        not name.strip()
        or name.endswith((" ", "."))
        or re.search(r'[<>:"/\\|?*\x00-\x1f]', name)
        or re.fullmatch(r"CON|PRN|AUX|NUL|(?:COM|LPT)[1-9]", name.split(".")[0].rstrip(), re.I)
    ):
        raise ValueError("Use a valid Windows project name without a drive or directory path.")


def _create_project_dir(output_dir: Path, name: str) -> Path:
    """Reserve a fresh workspace so retries cannot mix old and new artifacts."""
    root = output_dir.expanduser().resolve()
    root.mkdir(parents=True, exist_ok=True)
    for index in count(1):
        project = root / (name if index == 1 else f"{name}_{index}")
        try:
            project.mkdir()
            return project
        except FileExistsError:
            continue


def run_pipeline(
    config: PipelineConfig,
    stage_cb: StageCallback | None = None,
    log_cb: LogCallback | None = None,
    cancel_event: threading.Event | None = None,
    auto_install_tools: bool = True,
    hardware: HardwareInfo | None = None,
) -> PipelineResult:
    """Execute the full Video-to-Blender-3DGS pipeline."""
    check_cancelled(cancel_event)
    _validate_project_name(config.project_name)
    if not config.video_path.is_file():
        raise FileNotFoundError(f"Input video not found: {config.video_path}")
    hw = hardware or detect_hardware()
    tools: ToolPaths = discover_tools(config.tools_dir)

    if not tools.all_ready:
        missing = tools.missing_names()
        if auto_install_tools:
            if log_cb:
                log_cb(f"Installing missing Windows tools ({', '.join(missing)})...")
            tools = install_missing_tools(
                config.tools_dir,
                has_cuda=hw.has_nvidia_cuda,
                progress_cb=(lambda msg, p: stage_cb(0, msg, p)) if stage_cb else None,
                cancel_event=cancel_event,
            )
        else:
            raise RuntimeError(f"Missing required tools: {', '.join(missing)}")

    assert tools.colmap is not None and tools.brush is not None

    check_cancelled(cancel_event)
    project_dir = _create_project_dir(config.output_dir, config.project_name)
    if log_cb:
        log_cb(f"Project folder: {project_dir}")
    images_dir = project_dir / "images"
    raw_export_dir = project_dir / "raw_splat"
    blender_ply_path = project_dir / f"{config.project_name}_blender.ply"

    # Stage 1: Smart Frame Extraction
    if stage_cb:
        stage_cb(1, "Smart Frame Extraction: Analyzing video...", 0.0)
    frames_report = extract_smart_frames(
        video_path=config.video_path,
        images_dir=images_dir,
        target_frames=config.target_frames,
        max_image_size=config.max_image_size,
        blur_percentile_cutoff=config.blur_percentile_cutoff,
        min_motion_delta=config.min_motion_delta,
        progress_cb=(lambda msg, p: stage_cb(1, msg, p)) if stage_cb else None,
        cancel_event=cancel_event,
    )
    if log_cb:
        log_cb(
            f"Selected {frames_report.selected_count} sharp keyframes "
            f"(rejected {frames_report.rejected_blurry} blurry, "
            f"{frames_report.rejected_duplicate} static duplicates)."
        )

    # Stage 2: COLMAP Structure-from-Motion
    if stage_cb:
        stage_cb(2, "Camera Tracking (COLMAP): Starting SfM...", 0.0)
    use_gpu_sfm = config.use_gpu_sfm and hw.has_nvidia_cuda
    sparse_model_dir = run_colmap_sfm(
        colmap_exe=tools.colmap,
        workspace_dir=project_dir,
        images_dir=images_dir,
        camera_model=config.camera_model,
        use_gpu=use_gpu_sfm,
        num_frames=frames_report.selected_count,
        log_cb=log_cb,
        progress_cb=(lambda msg, p: stage_cb(2, msg, p)) if stage_cb else None,
        cancel_event=cancel_event,
    )

    # Stage 3: Brush 3D Gaussian Splatting Training
    if stage_cb:
        stage_cb(3, "3DGS Training (Brush): Initializing splats...", 0.0)
    raw_ply_path = train_gaussian_splat(
        brush_exe=tools.brush,
        dataset_dir=project_dir,
        export_dir=raw_export_dir,
        export_filename=f"{config.project_name}_raw.ply",
        total_steps=config.training_steps,
        max_resolution=config.max_image_size,
        sh_degree=config.sh_degree,
        log_cb=log_cb,
        progress_cb=(lambda msg, p: stage_cb(3, msg, p)) if stage_cb else None,
        cancel_event=cancel_event,
    )

    # Stage 4: Blender HQ PLY Post-processing
    check_cancelled(cancel_event)
    if stage_cb:
        stage_cb(4, "Preparing Blender export...", 0.3)
    blender_report = postprocess_ply_for_blender(
        input_ply=raw_ply_path,
        output_ply=blender_ply_path,
        align_z_up=config.align_blender_z_up,
        center_at_origin=config.center_at_origin,
        prune_floaters=config.prune_floaters,
        min_opacity=config.min_opacity,
        outlier_std_factor=config.outlier_std_factor,
        generate_script=config.generate_blender_script,
    )
    if log_cb:
        log_cb(
            f"Blender PLY ready: {blender_report.output_path} "
            f"({blender_report.final_splats:,} splats, "
            f"removed {blender_report.removed_splats:,} floaters/outliers, "
            f"{blender_report.file_size_mb:.2f} MB)"
        )
    if stage_cb:
        stage_cb(4, "Complete! Ready for Blender.", 1.0)

    return PipelineResult(
        project_dir=project_dir,
        frames_report=frames_report,
        sparse_model_dir=sparse_model_dir,
        raw_ply_path=raw_ply_path,
        blender_ply_path=blender_ply_path,
        blender_report=blender_report,
    )
