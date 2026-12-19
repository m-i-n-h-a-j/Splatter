"""Configuration, quality presets, and pipeline dataclasses for Splatter."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path


@dataclass(frozen=True)
class QualityPreset:
    """Preset parameters controlling frame extraction, training, and cleanup."""

    name: str
    description: str
    target_frames: int
    max_image_size: int
    training_steps: int
    sh_degree: int
    blur_percentile_cutoff: float
    min_opacity: float
    outlier_std_factor: float


PRESETS: dict[str, QualityPreset] = {
    "Draft (Fast)": QualityPreset(
        name="Draft (Fast)",
        description="Quick preview (~40 frames, 1024px, 5k steps). Best for testing framing or integrated GPUs.",
        target_frames=40,
        max_image_size=1024,
        training_steps=5000,
        sh_degree=2,
        blur_percentile_cutoff=20.0,
        min_opacity=0.02,
        outlier_std_factor=3.5,
    ),
    "Balanced (Recommended)": QualityPreset(
        name="Balanced (Recommended)",
        description="Great detail & speed (~80 frames, 1600px, 15k steps). Ideal for most videos.",
        target_frames=80,
        max_image_size=1600,
        training_steps=15000,
        sh_degree=3,
        blur_percentile_cutoff=25.0,
        min_opacity=0.015,
        outlier_std_factor=3.2,
    ),
    "High Quality (Blender HQ)": QualityPreset(
        name="High Quality (Blender HQ)",
        description="Maximum sharpness & dense splats (~130 frames, 2048px, 30k steps).",
        target_frames=130,
        max_image_size=2048,
        training_steps=30000,
        sh_degree=3,
        blur_percentile_cutoff=30.0,
        min_opacity=0.01,
        outlier_std_factor=3.0,
    ),
}


@dataclass
class PipelineConfig:
    """Full configuration for a single Video -> 3DGS Blender conversion job."""

    video_path: Path
    output_dir: Path
    project_name: str
    preset_name: str = "Balanced (Recommended)"

    # Smart frame extraction
    target_frames: int = 80
    max_image_size: int = 1600
    blur_percentile_cutoff: float = 25.0
    min_motion_delta: float = 1.5

    # SfM & Training
    training_steps: int = 15000
    sh_degree: int = 3
    camera_model: str = "OPENCV"
    use_gpu_sfm: bool = True

    # Blender post-processing
    align_blender_z_up: bool = True
    center_at_origin: bool = True
    prune_floaters: bool = True
    min_opacity: float = 0.015
    outlier_std_factor: float = 3.2
    generate_blender_script: bool = True

    # Tool paths (optional overrides)
    tools_dir: Path = field(default_factory=lambda: Path(__file__).resolve().parent.parent / "tools")

    @classmethod
    def from_preset(
        cls,
        video_path: Path,
        output_dir: Path,
        project_name: str,
        preset_name: str,
    ) -> "PipelineConfig":
        preset = PRESETS.get(preset_name, PRESETS["Balanced (Recommended)"])
        return cls(
            video_path=video_path,
            output_dir=output_dir,
            project_name=project_name,
            preset_name=preset.name,
            target_frames=preset.target_frames,
            max_image_size=preset.max_image_size,
            blur_percentile_cutoff=preset.blur_percentile_cutoff,
            training_steps=preset.training_steps,
            sh_degree=preset.sh_degree,
            min_opacity=preset.min_opacity,
            outlier_std_factor=preset.outlier_std_factor,
        )
