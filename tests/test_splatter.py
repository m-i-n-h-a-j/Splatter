"""Automated tests for Splatter video-to-3DGS pipeline."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
from plyfile import PlyData, PlyElement

from splatter.config import PRESETS, PipelineConfig
from splatter.pipeline.hardware import detect_hardware
from splatter.pipeline.ply_blender import postprocess_ply_for_blender
from splatter.pipeline.smart_frames import extract_smart_frames, probe_video
from splatter.pipeline.tool_manager import discover_tools


def _create_synthetic_video(path: Path, num_frames: int = 24) -> None:
    """Create a synthetic MP4 with sharp moving checkerboard frames, blurry frames, and duplicates."""
    w, h = 320, 240
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(path), fourcc, 12.0, (w, h))
    assert writer.isOpened(), "Failed to create synthetic test video"

    try:
        for i in range(num_frames):
            img = np.zeros((h, w, 3), dtype=np.uint8)
            # Moving high-contrast pattern
            offset = (i * 8) % 60
            for y in range(0, h, 20):
                for x in range(0, w, 20):
                    if ((x + y) // 20) % 2 == 0:
                        cv2.rectangle(
                            img,
                            (x + offset % 20, y),
                            (min(w - 1, x + 18 + offset % 20), min(h - 1, y + 18)),
                            (230, 220, 210),
                            -1,
                        )
            # Make every 3rd frame blurry
            if i % 3 == 1:
                img = cv2.GaussianBlur(img, (21, 21), 8.0)
            writer.write(img)
    finally:
        writer.release()


def _write_synthetic_3dgs_ply(path: Path) -> None:
    """Write a synthetic binary 3DGS .ply with valid splats, NaNs, floaters, and outliers."""
    dtype = [
        ("x", "f4"),
        ("y", "f4"),
        ("z", "f4"),
        ("nx", "f4"),
        ("ny", "f4"),
        ("nz", "f4"),
        ("f_dc_0", "f4"),
        ("f_dc_1", "f4"),
        ("f_dc_2", "f4"),
        ("opacity", "f4"),
        ("scale_0", "f4"),
        ("scale_1", "f4"),
        ("scale_2", "f4"),
        ("rot_0", "f4"),
        ("rot_1", "f4"),
        ("rot_2", "f4"),
        ("rot_3", "f4"),
    ]

    rng = np.random.default_rng(42)
    n_good = 50
    rows = np.zeros(n_good + 3, dtype=dtype)

    # Good cluster around (1.0, 2.0, 3.0) in COLMAP coords
    rows["x"][:n_good] = 1.0 + rng.normal(0, 0.2, n_good)
    rows["y"][:n_good] = 2.0 + rng.normal(0, 0.2, n_good)
    rows["z"][:n_good] = 3.0 + rng.normal(0, 0.2, n_good)
    rows["f_dc_0"][:n_good] = 0.5
    rows["f_dc_1"][:n_good] = -0.2
    rows["f_dc_2"][:n_good] = 0.1
    rows["opacity"][:n_good] = 2.5  # sigmoid(2.5) ~ 0.924
    rows["scale_0"][:n_good] = -4.0
    rows["scale_1"][:n_good] = -4.0
    rows["scale_2"][:n_good] = -4.0
    rows["rot_0"][:n_good] = 1.0  # identity quaternion (w=1, x=y=z=0)

    # Row n_good: NaN splat
    rows["x"][n_good] = np.nan
    rows["opacity"][n_good] = 2.0
    rows["rot_0"][n_good] = 1.0

    # Row n_good + 1: ultra-low opacity floater
    rows["x"][n_good + 1] = 1.0
    rows["y"][n_good + 1] = 2.0
    rows["z"][n_good + 1] = 3.0
    rows["opacity"][n_good + 1] = -10.0  # sigmoid(-10) ~ 0.000045
    rows["rot_0"][n_good + 1] = 1.0

    # Row n_good + 2: extreme spatial outlier
    rows["x"][n_good + 2] = 500.0
    rows["y"][n_good + 2] = 500.0
    rows["z"][n_good + 2] = 500.0
    rows["opacity"][n_good + 2] = 3.0
    rows["rot_0"][n_good + 2] = 1.0

    el = PlyElement.describe(rows, "vertex")
    PlyData([el], text=False).write(str(path))


def test_hardware_and_presets() -> None:
    hw = detect_hardware()
    assert hw.cpu_threads >= 1
    assert hw.ram_gb > 0
    assert hw.recommended_preset in PRESETS

    cfg = PipelineConfig.from_preset(
        video_path=Path("demo.mp4"),
        output_dir=Path("out"),
        project_name="demo",
        preset_name="Balanced (Recommended)",
    )
    assert cfg.target_frames == 80
    assert cfg.training_steps == 15000


def test_tool_discovery(tmp_path: Path) -> None:
    (tmp_path / "colmap" / "bin").mkdir(parents=True)
    (tmp_path / "colmap" / "bin" / "colmap.exe").write_bytes(b"")
    (tmp_path / "brush").mkdir()
    (tmp_path / "brush" / "brush_app.exe").write_bytes(b"")

    tools = discover_tools(tmp_path)
    # PATH takes priority over tools_dir, so only assert that something was found.
    assert tools.colmap is not None and tools.colmap.exists()
    assert tools.brush is not None and tools.brush.exists()
    assert tools.all_ready
    assert tools.missing_names() == []


def test_smart_frame_extraction(tmp_path: Path) -> None:
    video_path = tmp_path / "synthetic.mp4"
    images_dir = tmp_path / "images"
    _create_synthetic_video(video_path, num_frames=24)

    meta = probe_video(video_path)
    assert meta.width == 320
    assert meta.height == 240
    assert meta.frame_count >= 20

    report = extract_smart_frames(
        video_path=video_path,
        images_dir=images_dir,
        target_frames=8,
        max_image_size=160,
        blur_percentile_cutoff=30.0,
        min_motion_delta=0.5,
    )
    assert 4 <= report.selected_count <= 8
    assert len(report.frame_paths) == report.selected_count
    assert (tmp_path / "frame_selection_report.json").exists()

    first_img = cv2.imread(str(report.frame_paths[0]))
    assert first_img is not None
    assert max(first_img.shape[:2]) == 160


def test_ply_blender_postprocess(tmp_path: Path) -> None:
    raw_ply = tmp_path / "raw.ply"
    out_ply = tmp_path / "blender.ply"
    _write_synthetic_3dgs_ply(raw_ply)

    report = postprocess_ply_for_blender(
        input_ply=raw_ply,
        output_ply=out_ply,
        align_z_up=True,
        center_at_origin=True,
        prune_floaters=True,
        min_opacity=0.015,
        outlier_std_factor=4.0,
        generate_script=True,
    )

    assert report.initial_splats == 53
    assert report.final_splats == 50
    assert report.removed_splats == 3
    assert out_ply.exists()
    assert report.blender_script_path is not None and report.blender_script_path.exists()

    # Verify output PLY is valid binary 3DGS format, centered near origin, and quaternion rotated
    ply = PlyData.read(str(out_ply))
    v = ply["vertex"].data
    assert len(v) == 50
    assert abs(float(np.median(v["x"]))) < 1e-4
    assert abs(float(np.median(v["y"]))) < 1e-4
    assert abs(float(np.median(v["z"]))) < 1e-4
    # Identity quaternion rotated by -90 deg around X -> (sqrt(2)/2, -sqrt(2)/2, 0, 0)
    expected_w = np.sqrt(2.0) / 2.0
    assert np.allclose(v["rot_0"], expected_w, atol=1e-5)
    assert np.allclose(v["rot_1"], -expected_w, atol=1e-5)
