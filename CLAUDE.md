# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Commands

Windows-only project (Python 3.11+, managed with `uv`).

```powershell
uv run main.py                                   # launch the CustomTkinter GUI
uv run main.py --cli --video C:\path\video.mp4 --preset "Draft (Fast)"   # headless run
uv run splatter                                  # same as `uv run main.py` (console script)
uv run --extra dev pytest -v                     # full test suite (pytest is an optional `dev` extra)
uv run --extra dev pytest tests/test_splatter.py::test_ply_blender_postprocess -v   # single test
```

The real entry point is `splatter/cli.py`. `main.py` is a shim kept so that `uv run main.py` and `launch_splatter.bat` keep working. The package builds with hatchling and is installed in editable mode by `uv sync`.

There is no linter or formatter configured. `launch_splatter.bat` runs `main.py` with `.venv\Scripts\pythonw.exe` (no console window).

## Architecture

The pipeline turns a video into a Blender-ready 3D Gaussian Splat `.ply` in four stages. `splatter/pipeline/runner.py::run_pipeline` runs them in order, and both front ends call it: `splatter/cli.py` for the CLI and `splatter/ui/app.py` for the GUI.

0. **Tool setup** (`tool_manager.py`): `discover_tools` looks for each executable on `PATH` first, then searches `tools/` recursively. `install_missing_tools` downloads the latest Windows release zips from GitHub (`colmap/colmap`, choosing the `cuda` or `nocuda` build from `hardware.py`'s NVIDIA detection, and `ArthurBrussee/brush`) into `tools/`. ffmpeg is not required, because frames are read with OpenCV.
1. **Smart frames** (`smart_frames.py`): reads the video with OpenCV `VideoCapture`, scores each frame's sharpness (Laplacian variance) and its motion delta from the previous frame, drops blurry and static frames, and writes JPEGs to `<project>/images/` plus `frame_selection_report.json`.
2. **SfM** (`sfm.py`): COLMAP subprocesses run `feature_extractor`, then a matcher, then `mapper`. With 70 frames or fewer it uses the exhaustive matcher; above that, the sequential matcher with quadratic overlap. The output must exist at `<project>/sparse/0`. GPU SfM runs only when the config allows it and CUDA was detected.
3. **Training** (`trainer.py`): runs the Brush CLI on the project dir, which is a COLMAP dataset. It parses `step N/M` from stdout to report progress. If the expected export name is missing, it falls back to the newest `.ply` in `raw_splat/`.
4. **Blender post-process** (`ply_blender.py`, uses `plyfile` and numpy):
   - Removes NaN/Inf splats, low-opacity splats (the opacity field holds a logit, so it is passed through a sigmoid first), and spatial outliers (median distance plus `outlier_std_factor` × the spread of the inner 98%).
   - Rotates −90° about X to go from COLMAP to Blender Z-up, applying the same rotation to positions, normals and the `rot_0..3` quaternions (w, x, y, z).
   - Centers the splat on the median position.
   - Writes `<project>/<name>_blender.ply` and a generated, standalone `*_import_blender.py`. That script is emitted as an f-string template inside `generate_blender_import_script`, so literal braces in it must be doubled.

### Conventions that span modules

- **Callbacks, not printing**: every stage takes `progress_cb(msg, frac)` and/or `log_cb(line)`. `runner` wraps progress into `stage_cb(stage_idx, msg, frac)`, where stage 0 is tool install and stages 1–4 are the pipeline. The GUI maps those onto one progress bar.
- **Cancellation**: a shared `threading.Event` is checked inside subprocess stdout loops and frame loops. When it is set, the stage raises `InterruptedError`, which the GUI treats as a cancel rather than an error.
- **Subprocesses** use `CREATE_NO_WINDOW` and merge stderr into stdout, so every tool's output streams to `log_cb`.
- **GUI threading**: `run_pipeline` runs on a daemon worker thread, and all widget updates go through `self.after(0, ...)`. Keep it that way when adding UI feedback.
- **Configuration**: `config.py`'s `PRESETS` (`QualityPreset`, frozen) seed a mutable `PipelineConfig` through `from_preset`. The CLI and GUI then override individual fields. The preset names are user-facing strings and also serve as CLI `--preset` choices, so renaming a preset breaks the CLI.
- `tools/`, `SplatterProjects/` and `*.ply` are gitignored, except `.ply` files under `tests/`.

## Tests

`tests/test_splatter.py` creates a synthetic video and a synthetic 3DGS PLY to test hardware and preset detection, tool discovery, frame extraction and PLY post-processing. COLMAP and Brush are never called, so the SfM, training and end-to-end paths have no automated coverage.
