# Repository Guidelines

## Project Structure

Splatter converts video into Blender-ready 3D Gaussian splats on Windows. `main.py` delegates to `splatter/cli.py`, which launches the CustomTkinter GUI in `splatter/ui/` or runs a headless conversion.

Both interfaces call `run_pipeline()` in `splatter/pipeline/runner.py`. Keep stage logic in the corresponding module under `splatter/pipeline/`:

- `smart_frames.py` selects sharp, distinct frames.
- `sfm.py` runs COLMAP to estimate camera poses.
- `trainer.py` runs Brush to train the splat.
- `ply_blender.py` cleans and aligns the PLY for Blender.

Store README screenshots in `docs/screenshots/`. Keep downloaded binaries in `tools/` and generated projects out of Git.

## Setup, Build, and Development

Use Python 3.11+ and `uv`. Run these commands from the repository root in PowerShell.

- `uv sync --extra dev` installs the project and pytest into `.venv`.
- `uv run main.py` launches the GUI.
- `uv run splatter --cli --video "C:\clips\orbit.mp4" --preset "Draft (Fast)"` runs a quick conversion. The first run downloads missing COLMAP and Brush binaries.
- `uv run --extra dev pytest -v` runs the full test suite.
- `uv build` builds the source distribution and wheel in `dist/` with Hatchling.

## Coding Style and Naming

Use four-space indentation, type hints, `snake_case` for functions and variables, `PascalCase` for classes, and `UPPER_CASE` for constants. Follow nearby code for formatting. No formatter or linter is configured.

Keep preset names in `splatter/config.py` stable because they double as CLI choices. Report pipeline progress through callbacks. Schedule widget updates from worker threads with `self.after(0, ...)`.

## Testing Guidelines

Add `test_*` functions to `tests/test_splatter.py`. Use pytest's `tmp_path` and the existing synthetic video and PLY helpers. Run `uv run --extra dev pytest -k ply_blender_postprocess` to isolate the Blender export test.

No coverage threshold is configured. The suite skips real COLMAP and Brush runs. For camera tracking or training changes, run a draft conversion and verify the exported `*_blender.ply`.

## Commits and Pull Requests

Follow recent commits with a prefix and an imperative summary, such as `fix: handle empty frame selections` or `feat(ui): show training progress`.

In pull requests, describe the change, link related issues, and list automated and manual checks. Include before-and-after screenshots for visible GUI changes.
