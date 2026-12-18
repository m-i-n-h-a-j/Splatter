"""Smart frame extraction from video with blur rejection and motion-aware keyframe selection."""

from __future__ import annotations

import json
import threading
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Callable

import cv2
import numpy as np


@dataclass(frozen=True)
class VideoMetadata:
    """Basic metadata of an input video."""

    path: Path
    width: int
    height: int
    fps: float
    frame_count: int
    duration_sec: float


@dataclass(frozen=True)
class FrameExtractionReport:
    """Summary of smart keyframe selection."""

    total_video_frames: int
    candidates_evaluated: int
    selected_count: int
    rejected_blurry: int
    rejected_duplicate: int
    mean_sharpness: float
    output_dir: Path
    frame_paths: list[Path]


def probe_video(video_path: Path) -> VideoMetadata:
    """Inspect video resolution, FPS, frame count, and duration."""
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video file: {video_path}")
    try:
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
        frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if frame_count <= 0:
            # Fallback count if container header lacks frame count
            frame_count = 0
            while cap.grab():
                frame_count += 1
        duration_sec = frame_count / fps if fps > 0 else 0.0
        return VideoMetadata(
            path=video_path,
            width=width,
            height=height,
            fps=fps,
            frame_count=frame_count,
            duration_sec=duration_sec,
        )
    finally:
        cap.release()


def compute_sharpness(gray_frame: np.ndarray) -> float:
    """Compute focus/sharpness score using variance of the Laplacian."""
    return float(cv2.Laplacian(gray_frame, cv2.CV_64F).var())


def _resize_max_edge(frame: np.ndarray, max_edge: int) -> np.ndarray:
    h, w = frame.shape[:2]
    longest = max(h, w)
    if longest <= max_edge or max_edge <= 0:
        return frame
    scale = max_edge / float(longest)
    new_w = max(1, int(round(w * scale)))
    new_h = max(1, int(round(h * scale)))
    return cv2.resize(frame, (new_w, new_h), interpolation=cv2.INTER_AREA)


def extract_smart_frames(
    video_path: Path,
    images_dir: Path,
    target_frames: int = 80,
    max_image_size: int = 1600,
    blur_percentile_cutoff: float = 25.0,
    min_motion_delta: float = 1.5,
    progress_cb: Callable[[str, float], None] | None = None,
    cancel_event: threading.Event | None = None,
) -> FrameExtractionReport:
    """Extract sharpest, non-redundant keyframes evenly distributed across the video."""
    meta = probe_video(video_path)
    if meta.frame_count <= 0:
        raise RuntimeError(f"Video contains no readable frames: {video_path}")

    images_dir.mkdir(parents=True, exist_ok=True)
    for existing in images_dir.glob("frame_*.jpg"):
        existing.unlink(missing_ok=True)

    # Sample ~3x target_frames candidates (capped by total frames)
    num_candidates = min(meta.frame_count, max(target_frames * 3, target_frames))
    candidate_indices = np.unique(
        np.linspace(0, meta.frame_count - 1, num=num_candidates, dtype=int)
    )

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video file: {video_path}")

    candidates: list[tuple[int, float, np.ndarray]] = []
    try:
        total_cand = len(candidate_indices)
        for idx_pos, frame_idx in enumerate(candidate_indices):
            if cancel_event and cancel_event.is_set():
                raise InterruptedError("Frame extraction cancelled by user.")

            cap.set(cv2.CAP_PROP_POS_FRAMES, int(frame_idx))
            ok, frame = cap.read()
            if not ok or frame is None:
                continue

            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            sharpness = compute_sharpness(gray)
            thumb = cv2.resize(gray, (160, 90), interpolation=cv2.INTER_AREA)
            candidates.append((int(frame_idx), sharpness, thumb))

            if progress_cb and (idx_pos % 5 == 0 or idx_pos == total_cand - 1):
                pct = 0.05 + 0.55 * ((idx_pos + 1) / total_cand)
                progress_cb(f"Analyzing frame {idx_pos + 1}/{total_cand} (sharpness={sharpness:.1f})", pct)
    finally:
        cap.release()

    if not candidates:
        raise RuntimeError("Failed to decode any candidate frames from video.")

    sharpness_values = np.array([c[1] for c in candidates], dtype=np.float64)
    cutoff_score = float(np.percentile(sharpness_values, max(0.0, min(90.0, blur_percentile_cutoff))))

    # Divide candidates into target_frames temporal buckets and pick best sharp non-duplicate per bucket
    actual_buckets = min(target_frames, len(candidates))
    buckets = np.array_split(np.arange(len(candidates)), actual_buckets)

    selected_indices: list[int] = []
    selected_scores: list[float] = []
    last_thumb: np.ndarray | None = None
    rejected_blurry = 0
    rejected_duplicate = 0

    for bucket in buckets:
        if len(bucket) == 0:
            continue
        # Sort bucket candidates by sharpness descending
        ranked = sorted(bucket, key=lambda i: candidates[i][1], reverse=True)
        chosen: int | None = None
        for cand_i in ranked:
            frame_idx, score, thumb = candidates[cand_i]
            if score < cutoff_score and len(candidates) > target_frames:
                rejected_blurry += 1
                continue
            if last_thumb is not None:
                delta = float(np.mean(np.abs(thumb.astype(np.float32) - last_thumb.astype(np.float32))))
                if delta < min_motion_delta:
                    rejected_duplicate += 1
                    continue
            chosen = cand_i
            last_thumb = thumb
            selected_indices.append(frame_idx)
            selected_scores.append(score)
            break

        # If every frame in bucket was filtered but we have very few frames, keep sharpest
        if chosen is None and len(selected_indices) < max(8, target_frames // 3):
            best_i = ranked[0]
            frame_idx, score, thumb = candidates[best_i]
            last_thumb = thumb
            selected_indices.append(frame_idx)
            selected_scores.append(score)

    # Re-read and save selected full-resolution (or capped) frames
    cap = cv2.VideoCapture(str(video_path))
    saved_paths: list[Path] = []
    try:
        total_sel = len(selected_indices)
        for out_num, frame_idx in enumerate(selected_indices, start=1):
            if cancel_event and cancel_event.is_set():
                raise InterruptedError("Frame extraction cancelled by user.")

            cap.set(cv2.CAP_PROP_POS_FRAMES, int(frame_idx))
            ok, frame = cap.read()
            if not ok or frame is None:
                continue
            resized = _resize_max_edge(frame, max_image_size)
            out_path = images_dir / f"frame_{out_num:04d}.jpg"
            cv2.imwrite(str(out_path), resized, [int(cv2.IMWRITE_JPEG_QUALITY), 97])
            saved_paths.append(out_path)

            if progress_cb:
                pct = 0.60 + 0.40 * (out_num / max(1, total_sel))
                progress_cb(f"Saving keyframe {out_num}/{total_sel}", pct)
    finally:
        cap.release()

    mean_sharp = float(np.mean(selected_scores)) if selected_scores else 0.0
    report = FrameExtractionReport(
        total_video_frames=meta.frame_count,
        candidates_evaluated=len(candidates),
        selected_count=len(saved_paths),
        rejected_blurry=rejected_blurry,
        rejected_duplicate=rejected_duplicate,
        mean_sharpness=mean_sharp,
        output_dir=images_dir,
        frame_paths=saved_paths,
    )

    report_path = images_dir.parent / "frame_selection_report.json"
    serializable = asdict(report)
    serializable["output_dir"] = str(report.output_dir)
    serializable["frame_paths"] = [str(p) for p in report.frame_paths]
    report_path.write_text(json.dumps(serializable, indent=2), encoding="utf-8")

    return report
