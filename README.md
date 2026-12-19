# Splatter — Smart Video-to-3D Gaussian Splat Converter (Windows & Blender)

**Splatter** is a Windows desktop application and CLI that converts handheld or orbital video into a **high-quality, Blender-ready 3D Gaussian Splat (`.ply`)**.

It automates the entire photogrammetry-to-3DGS workflow—smart keyframe filtering, camera tracking, Gaussian splat training, floater cleanup, and Blender Z-up coordinate alignment—behind a dark Windows desktop app that shows each step and a live splat preview while it works.

![Splatter training a splat: the preview fills in while the step tracker shows training in progress](docs/screenshots/gui-training.png)

---

## Features

- **Smart Frame Extraction from Video**
  - Evaluates candidate frames using **Laplacian variance** (sharpness/focus scoring) and **motion-delta filtering**.
  - Automatically rejects motion-blurred frames and redundant still frames while maintaining even temporal coverage across the video.
  - Exports a `frame_selection_report.json` with selection statistics.
- **Automated Camera Tracking (COLMAP SfM)**
  - Runs SIFT feature extraction, sequential matching (with quadratic overlap for video) or exhaustive matching, and sparse 3D mapping.
  - Automatically uses GPU acceleration when NVIDIA CUDA is available and falls back cleanly to CPU otherwise.
- **Cross-GPU 3D Gaussian Splatting (Brush)**
  - [Brush](https://github.com/ArthurBrussee/brush) trains splats on compatible NVIDIA, AMD, and Intel GPUs without requiring a local CUDA toolkit.
- **1-Click Windows Tool Setup**
  - Automatically detects your hardware and downloads the appropriate Windows release binaries for **COLMAP** (`cuda` or `nocuda`) and **Brush** into `tools/`.
- **Blender HQ Post-Processing & Importer**
  - Prunes `NaN`/`Inf` splats, ultra-low-opacity floaters, and extreme spatial outliers.
  - Transforms positions, normals, and **quaternion rotations** from COLMAP coordinates (Y-down, Z-forward) to **Blender coordinates (Z-up, Y-forward)** and centers the splat at `(0, 0, 0)`.
  - Exports standard binary 3DGS `.ply` files compatible with **Kiri Engine 3DGS Render**, **3DGS Blender Add-on**, and **Jawset Postshot**, plus a standalone `*_import_blender.py` script that imports the colored point cloud into Blender 3.6+/4.x with zero add-ons required.

---

## Requirements

- **OS:** Windows 10 / 11 (x64)
- **Python:** 3.11+ (tested on Python 3.14)
- **Package Manager:** [`uv`](https://docs.astral.sh/uv/) (recommended) or `pip`
- **COLMAP & Brush:** Installed automatically via the **Install tools** button in the app (or placed in `tools/`)
- **Training:** Brush needs a compatible graphics adapter and driver. COLMAP can track cameras on the CPU. If Brush reports that no adapter is available, check Vulkan support and the GPU driver. The tool status confirms that the executables are present.

---

## Quick Start

### 1. Clone and Run with `uv`
```powershell
git clone https://github.com/m-i-n-h-a-j/Splatter.git
cd Splatter
uv run main.py
```

Or double-click `launch_splatter.bat` to start the GUI without a console window.

### 2. Setup External Tools
The tool status in the top-right corner shows whether COLMAP and Brush are ready. If either is missing, click **Install tools** there. Splatter detects whether you have an NVIDIA CUDA GPU and downloads the matching `colmap` and `brush` Windows binaries into `tools/`. If you skip this, the tools are installed automatically when you start your first build.

### 3. Convert a Video
1. Click **Choose a video…** (or press `Ctrl+O`) and pick an `.mp4`, `.mov`, `.mkv`, `.avi`, `.webm`, or `.m4v` file. The project name is filled in from the file name.
2. Pick a **Quality** card. The one marked *Suggested for this PC* matches your hardware.
3. Click **Build splat** (or press `Ctrl+Enter`).

### Using the app

The window has two parts: settings on the left and the build on the right.

![A video selected and ready to build, with the High Quality preset suggested for this PC](docs/screenshots/gui-ready.png)

**Left column**
- **Source video**: the selected file, plus its resolution, frame rate, and length.
- **Save to** and **Project name**: where the project folder is created.
- **Quality**: the three presets as cards. Clicking a card resets the fine-tune values to that preset.
- **Fine-tune settings** (collapsed by default): frames to keep, max image size, training steps, and colour detail (SH degree 0–3).
- **Blender export**: switches for Z-up alignment, centring at the origin, floater removal, and writing the Blender import script.

**Right panel**
- **Splat preview**: a stylised cloud of splats that fills in, from large soft splats to fine detail, as the build progresses. It is an illustration of progress, not a render of your scene.
- **Steps**: *Pick frames → Solve cameras → Train splats → Export to Blender*. The current step is highlighted, finished steps get a check mark, and a failed step turns red.
- **Status, percentage, and progress bar**, with **Cancel** to stop the current build.
- **Log**: live output from COLMAP and Brush. Errors are shown in red.
- **Result bar**: when the build finishes, it shows the `.ply` file name, splat count, and file size, with **Open folder** and **Copy Blender command** buttons.

![A finished build: all four steps checked and the result bar showing the exported .ply](docs/screenshots/gui-done.png)

*Screenshots use sample values (video, hardware, and log lines) to show each state.*

---

## Quality Presets

| Preset | Target Keyframes | Max Resolution | Training Steps | SH Degree | Best For |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **Draft (Fast)** | 40 | 1024 px | 5,000 | 2 | Quick previews, framing checks, integrated GPUs |
| **Balanced (Recommended)** | 80 | 1600 px | 15,000 | 3 | Most handheld/orbital videos |
| **High Quality (Blender HQ)** | 130 | 2048 px | 30,000 | 3 | Maximum detail & dense splats (dedicated GPU) |

---

## Importing into Blender

Each build creates a fresh project folder under the output directory. If `orbit` already exists, Splatter uses `orbit_2`, then `orbit_3`, and so on. This preserves earlier builds, including partial results from cancelled or failed runs. The log shows the chosen path.

A successful build produces these files in the project folder.
- `<ProjectName>_blender.ply` — Cleaned, Z-up aligned 3D Gaussian Splat.
- `<ProjectName>_blender_import_blender.py` — Standalone Blender import script.

### Option A: Full Gaussian Splat Rendering (Recommended)
Use a Blender 3DGS add-on such as **Kiri Engine 3DGS Render** or **3DGS Blender Add-on** and import `<ProjectName>_blender.ply` directly. Because Splatter already aligns the scene to Blender Z-up and prunes floaters, it lands upright at the origin.

### Option B: Built-in Blender Script (No Add-ons Required)
Run the generated script from the **Copy Blender command** button in the app, or from PowerShell:
```powershell
blender --python "C:\path\to\<ProjectName>_blender_import_blender.py"
```
You can also open `<ProjectName>_blender_import_blender.py` in Blender's **Scripting** workspace and click **Run Script**.

---

## Headless CLI Usage

Run conversions without launching the GUI (`uv run splatter` works in place of `uv run main.py`):

```powershell
uv run main.py --cli --video "C:\path\to\video.mp4" --preset "Balanced (Recommended)"
```

### CLI Options
| Flag | Description |
| :--- | :--- |
| `--cli` | Run in headless CLI mode |
| `--video <PATH>` | Path to the input video file |
| `--output <DIR>` | Output projects directory (default: `~/Documents/SplatterProjects`) |
| `--name <NAME>` | A single valid Windows folder name (defaults to video filename stem). Use `--output` for the parent directory. |
| `--preset <NAME>` | `Draft (Fast)`, `Balanced (Recommended)`, or `High Quality (Blender HQ)` |
| `--no-z-up` | Keep original COLMAP coordinate frame instead of converting to Blender Z-up |
| `--no-prune` | Disable floater and spatial outlier pruning |

---

## Tips for Best Results

- **Smooth Orbital Motion:** Walk steadily around the subject in a full 360° loop (and optionally a second pass at a slightly higher angle).
- **Avoid Motion Blur:** Use good lighting and a faster shutter speed; Splatter's smart frame extractor rejects blurry frames, so sharp source footage yields much cleaner splats.
- **Static Scene:** Avoid moving people, pets, or swaying foliage in the background.
- **Overlap:** Aim for 70%+ visual overlap between consecutive views; a 15–45 second video works great.

---

## Project Structure

```text
Splatter/
├── main.py                        # Shim for `uv run main.py` (calls splatter.cli)
├── launch_splatter.bat            # Windows double-click launcher
├── pyproject.toml                 # Dependencies & project metadata
├── splatter/
│   ├── cli.py                     # GUI & CLI entry point (`splatter` command)
│   ├── config.py                  # Quality presets & PipelineConfig
│   ├── pipeline/
│   │   ├── hardware.py            # Windows GPU/CUDA/CPU/RAM detection
│   │   ├── process.py             # Subprocess logs and cancellation
│   │   ├── tool_manager.py        # COLMAP & Brush discovery/installer
│   │   ├── smart_frames.py        # Sharpness & motion-aware frame selector
│   │   ├── sfm.py                 # COLMAP SfM runner
│   │   ├── trainer.py             # Brush 3DGS CLI wrapper
│   │   ├── ply_blender.py         # Floater pruning, Z-up alignment & Blender script
│   │   └── runner.py              # End-to-end pipeline orchestrator
│   └── ui/
│       ├── app.py                 # CustomTkinter Windows desktop GUI
│       └── splat_art.py           # Procedural splat preview shown during builds
└── tests/
    └── test_splatter.py           # Automated test suite
```

---

## Running Tests

```powershell
uv run --extra dev pytest -v
```

Tests generate small videos and splat files in temporary folders. They simulate COLMAP and Brush for pipeline tests. To verify the installed tools and graphics driver, run a Draft conversion on a short clip with camera movement.

---

## License

See [LICENSE](LICENSE) for details.
