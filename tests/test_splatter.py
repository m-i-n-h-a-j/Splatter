"""Automated tests for Splatter video-to-3DGS pipeline."""

from __future__ import annotations

import io
import runpy
import sys
import threading
import zipfile
from pathlib import Path
from types import ModuleType

import cv2
import numpy as np
import pytest
from plyfile import PlyData, PlyElement

from splatter.cli import main
from splatter.config import PRESETS, PipelineConfig
from splatter.pipeline import sfm, tool_manager, trainer
from splatter.pipeline.hardware import HardwareInfo, detect_hardware
from splatter.pipeline.ply_blender import postprocess_ply_for_blender
from splatter.pipeline.process import run_tool
from splatter.pipeline.runner import run_pipeline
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


def test_tool_discovery(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(tool_manager.shutil, "which", lambda name: None)
    (tmp_path / "colmap" / "bin").mkdir(parents=True)
    (tmp_path / "colmap" / "colmap.bat").touch()
    (tmp_path / "colmap" / "bin" / "colmap.exe").write_bytes(b"")
    (tmp_path / "brush").mkdir()
    (tmp_path / "brush" / "brush_app.exe").write_bytes(b"")

    tools = discover_tools(tmp_path)
    assert tools.colmap == tmp_path / "colmap" / "bin" / "colmap.exe"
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


@pytest.mark.parametrize("value", [np.nan, np.inf, -100.0])
def test_invalid_splats_are_never_restored(tmp_path: Path, value: float) -> None:
    rows = np.zeros(3, dtype=[(k, "f4") for k in ("x", "y", "z", "opacity")])
    rows["opacity"] = value
    src, dst = tmp_path / "raw.ply", tmp_path / "clean.ply"
    PlyData([PlyElement.describe(rows, "vertex")]).write(str(src))
    with pytest.raises(ValueError, match="No valid splats"):
        postprocess_ply_for_blender(src, dst)
    assert not dst.exists()


def test_generated_blender_reader(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    src, dst = tmp_path / "raw.ply", tmp_path / "artist's scene.ply"
    _write_synthetic_3dgs_ply(src)
    result = postprocess_ply_for_blender(src, dst)
    monkeypatch.setitem(sys.modules, "bpy", ModuleType("bpy"))
    script = runpy.run_path(str(result.blender_script_path))
    assert script["PLY_PATH"] == dst
    read = script["read_3dgs_ply"]
    vertices, colors = read(dst)
    assert len(vertices) == len(colors) == result.final_splats
    assert colors[0] == pytest.approx((0.6410474, 0.443581, 0.5282095, 1.0))
    dst.write_bytes(dst.read_bytes()[:-1])
    with pytest.raises(ValueError, match="vertex data"):
        read(dst)
    dst.write_bytes(b"ply\n")
    with pytest.raises(ValueError, match="header"):
        read(dst)


@pytest.mark.parametrize("name", ["..", "../outside", r"C:\outside", "CON.txt", "bad.", "a:b"])
def test_cli_rejects_invalid_project_names(tmp_path: Path, name: str, capsys: pytest.CaptureFixture) -> None:
    video = tmp_path / "test.mp4"
    video.touch()
    output = tmp_path / "out"
    assert main(["--cli", "--video", str(video), "--name", name, "--output", str(output)]) == 1
    assert "Windows project name" in capsys.readouterr().err
    assert not output.exists()


def test_pipeline_retry_with_relative_output(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)
    video = Path("movie.mp4")
    _create_synthetic_video(video)
    root = Path("output with spaces")
    old = root / "orbit"
    old.mkdir(parents=True)
    (old / "database.db").write_bytes(b"original")
    config = PipelineConfig(video, root, "orbit", target_frames=8, tools_dir=tmp_path, outlier_std_factor=4)
    monkeypatch.setattr(tool_manager.shutil, "which", lambda name: None)
    (tmp_path / "colmap.exe").touch()
    (tmp_path / "brush_app.exe").touch()
    commands = []

    def fake_colmap(cmd, cwd, **kwargs):
        assert cwd.is_absolute()
        assert Path(cmd[cmd.index("--database_path") + 1]) == cwd / "database.db"
        commands.append(cmd[1])
        if cmd[1] == "mapper":
            model = Path(cmd[cmd.index("--output_path") + 1]) / "0"
            model.mkdir()
            for filename in ("cameras.bin", "images.bin", "points3D.bin"):
                (model / filename).touch()

    def fake_brush(cmd, cwd, on_line, cancel_event):
        assert Path(cmd[1]) == cwd
        folder = Path(cmd[cmd.index("--export-path") + 1])
        assert folder == cwd / "raw_splat"
        on_line("Step 50/100")
        _write_synthetic_3dgs_ply(folder / "export_100.ply")

    monkeypatch.setattr(sfm, "run_tool", fake_colmap)
    monkeypatch.setattr(trainer, "run_tool", fake_brush)
    stages = []
    result = run_pipeline(
        config, hardware=HardwareInfo("Test", False, None, 4, 8), auto_install_tools=False,
        stage_cb=lambda stage, msg, pct: stages.append((stage, pct)),
    )
    assert commands == ["feature_extractor", "exhaustive_matcher", "mapper"]
    assert (3, 0.5) in stages and stages[-1] == (4, 1.0)
    assert result.project_dir == tmp_path / root / "orbit_2"
    assert (old / "database.db").read_bytes() == b"original"
    assert result.blender_ply_path.is_file()
    assert result.blender_report.final_splats == 50


def test_silent_subprocess_cancellation(tmp_path: Path) -> None:
    cancel = threading.Event()
    cmd = [sys.executable, "-c", "import time; print('ready', flush=True); time.sleep(10)"]
    timer = threading.Timer(0.2, cancel.set)
    timer.start()
    try:
        with pytest.raises(InterruptedError):
            run_tool(cmd, tmp_path, cancel_event=cancel)
    finally:
        timer.cancel()


def test_cancel_before_conversion(tmp_path: Path) -> None:
    cancel = threading.Event()
    cancel.set()
    with pytest.raises(InterruptedError):
        run_pipeline(PipelineConfig(Path("absent.mp4"), tmp_path, "run"), cancel_event=cancel)
    assert not list(tmp_path.iterdir())


def test_static_video_rejected(tmp_path: Path) -> None:
    video = tmp_path / "static.mp4"
    writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"mp4v"), 10, (64, 64))
    try:
        for _ in range(8):
            writer.write(np.zeros((64, 64, 3), np.uint8))
    finally:
        writer.release()
    with pytest.raises(RuntimeError, match="Too few distinct frames"):
        extract_smart_frames(video, tmp_path / "images")


def test_brush_rejects_stale_export(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    stale = tmp_path / "raw_splat.ply"
    stale.write_bytes(b"old")
    monkeypatch.setattr(trainer, "run_tool", lambda *args: None)
    with pytest.raises(RuntimeError, match="without writing"):
        trainer.train_gaussian_splat(Path("brush.exe"), tmp_path, tmp_path)
    assert stale.read_bytes() == b"old"


def test_brush_adapter_error(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    def fail(cmd, cwd, on_line, cancel):
        on_line("No possible adapter available for backend.")
        raise RuntimeError("exit code 101")

    monkeypatch.setattr(trainer, "run_tool", fail)
    with pytest.raises(RuntimeError, match="compatible graphics adapter"):
        trainer.train_gaussian_splat(Path("brush.exe"), tmp_path, tmp_path)


@pytest.mark.parametrize("cuda", [True, False])
def test_installer_release_selection(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, cuda: bool) -> None:
    monkeypatch.setattr(tool_manager.shutil, "which", lambda name: None)

    def release(repo, matcher):
        if repo == "ArthurBrussee/brush":
            assert matcher("brush-windows.zip")
            return "archive", "brush_app.exe"
        assert matcher("colmap-windows-cuda.zip") == cuda
        assert matcher("colmap-windows-nocuda.zip") != cuda
        return "archive", "bin/colmap.exe"

    def download(url, path, *args):
        with zipfile.ZipFile(path, "w") as zf:
            zf.writestr(url, b"test")

    monkeypatch.setattr(tool_manager, "_fetch_github_asset_url", release)
    monkeypatch.setattr(tool_manager, "_download_zip", download)
    progress = []
    tools = tool_manager.install_missing_tools(tmp_path, cuda, lambda msg, pct: progress.append(pct))
    assert tools.all_ready
    assert progress == sorted(progress)
    assert progress[-1] == 1.0


def test_cancel_download_removes_partial_files(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    response = io.BytesIO(b"partial zip")
    response.headers = {"Content-Length": "100"}
    monkeypatch.setattr(tool_manager.urllib.request, "urlopen", lambda *args, **kwargs: response)
    cancel = threading.Event()
    with pytest.raises(InterruptedError):
        tool_manager._download_and_extract_zip(
            "https://example.invalid/tool.zip", tmp_path / "tools", "brush",
            lambda msg, pct: cancel.set(), cancel,
        )
    assert list(tmp_path.rglob("*")) == [tmp_path / "tools"]
