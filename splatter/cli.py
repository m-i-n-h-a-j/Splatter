"""Command-line and GUI entry point for Splatter."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from splatter.config import PRESETS, PipelineConfig
from splatter.pipeline.runner import run_pipeline


def _parse_args(argv: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Splatter — smart video-to-HQ 3D Gaussian Splat (.ply) converter for Blender"
    )
    parser.add_argument("--cli", action="store_true", help="Run in headless CLI mode without GUI")
    parser.add_argument("--video", type=Path, help="Input video file path")
    parser.add_argument(
        "--output",
        type=Path,
        default=Path.home() / "Documents" / "SplatterProjects",
        help="Output projects directory",
    )
    parser.add_argument("--name", type=str, help="Project name (defaults to video stem)")
    parser.add_argument(
        "--preset",
        type=str,
        default="Balanced (Recommended)",
        choices=list(PRESETS.keys()),
        help="Quality preset",
    )
    parser.add_argument("--no-z-up", action="store_true", help="Keep original COLMAP coordinate frame")
    parser.add_argument("--no-prune", action="store_true", help="Disable floater/outlier pruning")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv if argv is not None else sys.argv[1:])

    if not args.cli:
        from splatter.ui.app import launch_gui

        launch_gui()
        return 0

    if not args.video or not args.video.is_file():
        print("Error: --video must point to an existing video file in --cli mode.", file=sys.stderr)
        return 2

    project_name = args.name or args.video.stem
    config = PipelineConfig.from_preset(
        video_path=args.video,
        output_dir=args.output,
        project_name=project_name,
        preset_name=args.preset,
    )
    config.align_blender_z_up = not args.no_z_up
    config.prune_floaters = not args.no_prune

    try:
        result = run_pipeline(
            config=config,
            stage_cb=lambda stg, msg, pct: print(f"[Stage {stg} | {pct*100:5.1f}%] {msg}"),
            log_cb=print,
        )
    except (KeyboardInterrupt, InterruptedError):
        print("Conversion cancelled.", file=sys.stderr)
        return 130
    except (OSError, ValueError, RuntimeError) as exc:
        print(f"Conversion failed: {exc}", file=sys.stderr)
        return 1
    print(f"\nDone! Blender-ready PLY: {result.blender_ply_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
