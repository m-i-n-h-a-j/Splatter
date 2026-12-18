"""External tool discovery and automatic Windows binary installer (COLMAP & Brush)."""

from __future__ import annotations

import json
import shutil
import urllib.request
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Callable


ProgressCallback = Callable[[str, float], None]


@dataclass(frozen=True)
class ToolPaths:
    """Resolved paths to required external executables."""

    ffmpeg: Path | None
    ffprobe: Path | None
    colmap: Path | None
    brush: Path | None

    @property
    def all_ready(self) -> bool:
        return all(p is not None and p.exists() for p in (self.ffmpeg, self.colmap, self.brush))

    def missing_names(self) -> list[str]:
        missing: list[str] = []
        if not self.ffmpeg:
            missing.append("ffmpeg")
        if not self.colmap:
            missing.append("colmap")
        if not self.brush:
            missing.append("brush")
        return missing


def _find_exe(names: list[str], search_dirs: list[Path]) -> Path | None:
    for name in names:
        found = shutil.which(name)
        if found:
            return Path(found)
    for base in search_dirs:
        if not base.exists():
            continue
        for name in names:
            for match in base.rglob(name):
                if match.is_file():
                    return match
    return None


def discover_tools(tools_dir: Path) -> ToolPaths:
    """Find ffmpeg, ffprobe, colmap, and brush on PATH or inside tools_dir."""
    search_dirs = [tools_dir]
    return ToolPaths(
        ffmpeg=_find_exe(["ffmpeg.exe", "ffmpeg"], search_dirs),
        ffprobe=_find_exe(["ffprobe.exe", "ffprobe"], search_dirs),
        colmap=_find_exe(["colmap.bat", "colmap.exe", "colmap"], search_dirs),
        brush=_find_exe(["brush_app.exe", "brush-app.exe", "brush.exe", "brush-cli.exe"], search_dirs),
    )


def _fetch_github_asset_url(repo: str, asset_matcher: Callable[[str], bool]) -> tuple[str, str]:
    api_url = f"https://api.github.com/repos/{repo}/releases/latest"
    req = urllib.request.Request(
        api_url,
        headers={"Accept": "application/vnd.github+json", "User-Agent": "Splatter-Windows-App"},
    )
    with urllib.request.urlopen(req, timeout=20) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    for asset in data.get("assets", []):
        name = asset.get("name", "")
        if asset_matcher(name):
            return name, asset["browser_download_url"]
    raise RuntimeError(f"No matching Windows release asset found in {repo}")


def _download_and_extract_zip(
    url: str,
    dest_dir: Path,
    label: str,
    progress_cb: ProgressCallback | None = None,
) -> Path:
    dest_dir.mkdir(parents=True, exist_ok=True)
    zip_path = dest_dir / f"{label}.zip"

    req = urllib.request.Request(url, headers={"User-Agent": "Splatter-Windows-App"})
    with urllib.request.urlopen(req, timeout=60) as resp:
        total = int(resp.headers.get("Content-Length") or 0)
        downloaded = 0
        chunk_size = 256 * 1024
        with open(zip_path, "wb") as f:
            while True:
                chunk = resp.read(chunk_size)
                if not chunk:
                    break
                f.write(chunk)
                downloaded += len(chunk)
                if progress_cb and total > 0:
                    pct = min(0.85, (downloaded / total) * 0.85)
                    mb_done = downloaded / (1024 * 1024)
                    mb_tot = total / (1024 * 1024)
                    progress_cb(f"Downloading {label}: {mb_done:.1f} / {mb_tot:.1f} MB", pct)

    if progress_cb:
        progress_cb(f"Extracting {label}...", 0.9)

    extract_dir = dest_dir / label
    extract_dir.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path, "r") as zf:
        zf.extractall(extract_dir)

    zip_path.unlink(missing_ok=True)
    if progress_cb:
        progress_cb(f"{label} installed.", 1.0)
    return extract_dir


def install_missing_tools(
    tools_dir: Path,
    has_cuda: bool,
    progress_cb: ProgressCallback | None = None,
) -> ToolPaths:
    """Download and extract missing COLMAP and Brush Windows binaries into tools_dir."""
    current = discover_tools(tools_dir)

    if current.brush is None:
        if progress_cb:
            progress_cb("Fetching latest Brush (3DGS) Windows release...", 0.05)
        _, brush_url = _fetch_github_asset_url(
            "ArthurBrussee/brush",
            lambda n: n.endswith(".zip") and "windows" in n.lower() and not n.endswith(".sha256"),
        )
        _download_and_extract_zip(brush_url, tools_dir, "brush", progress_cb)

    if current.colmap is None:
        if progress_cb:
            progress_cb("Fetching latest COLMAP Windows release...", 0.05)
        flavor = "cuda" if has_cuda else "nocuda"
        _, colmap_url = _fetch_github_asset_url(
            "colmap/colmap",
            lambda n: n.endswith(".zip") and "windows" in n.lower() and flavor in n.lower(),
        )
        _download_and_extract_zip(colmap_url, tools_dir, "colmap", progress_cb)

    return discover_tools(tools_dir)
