# Splatter — Smart Video to 3D Gaussian Splat (Windows & Blender)

Splatter is a Windows desktop application that converts a handheld or orbital video into a **high-quality, Blender-ready 3D Gaussian Splat (`.ply`)**.

## Features
- **Smart Keyframe Extraction**: Analyzes video frames with Laplacian sharpness scoring and motion-delta filtering to reject motion blur and duplicate still frames.
- **Automated Camera Tracking (COLMAP)**: Automatically runs SIFT feature extraction, sequential/exhaustive matching, and sparse 3D reconstruction.
- **Cross-GPU 3DGS Training (Brush)**: Uses [Brush](https://github.com/ArthurBrussee/brush) (Rust + WebGPU) so training works on **NVIDIA, AMD, Intel, or CPU** without requiring a CUDA toolkit installation.
- **1-Click Tool Setup**: Automatically detects your hardware and downloads the right Windows binaries for `colmap` (CUDA or No-CUDA) and `brush` into `tools/`.
- **Blender HQ Post-Processing**:
  - Prunes NaNs, ultra-low-opacity floaters, and spatial outliers.
  - Rotates coordinates and quaternions from COLMAP (Y-down, Z-forward) to **Blender Z-Up, Y-forward**.
  - Centers the splat at `(0, 0, 0)`.
  - Generates a standalone `*_import_blender.py` script that imports the `.ply` with true colors into Blender 3.6+/4.x with zero add-ons required, while remaining 100% compatible with **Kiri Engine 3DGS Render** and **3DGS Blender Add-on**.

## Quick Start (Windows)
1. Double-click `launch_splatter.bat` (or run `.venv\Scripts\python.exe main.py`).
2. Click **Setup / Download Tools** if `colmap` or `brush` are not yet installed.
3. Select your input video, choose a Quality Preset, and click **Convert to 3D Splat**.
4. Import the resulting `*_blender.ply` into Blender (either directly with a 3DGS add-on or by running the generated `*_import_blender.py` script).

## Headless CLI Mode
```powershell
.\.venv\Scripts\python.exe main.py --cli --video "C:\path\to\video.mp4" --preset "Balanced (Recommended)"
```
