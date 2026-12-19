"""External tool discovery and automatic Windows binary installer (COLMAP & Brush)."""

from __future__ import annotations

import json
import shutil
import tempfile
import threading
import urllib.request
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

from splatter.pipeline.process import check_cancelled


ProgressCallback = Callable[[str, float], None]


@dataclass(frozen=True)
class ToolPaths:
    """Resolved paths to required external executables."""

    colmap: Path | None
    brush: Path | None

    @property
    def all_ready(self) -> bool:
        return all(p is not None and p.exists() for p in (self.colmap, self.brush))

    def missing_names(self) -> list[str]:
        missing: list[str] = []
        if not self.colmap:
            missing.append("colmap")
        if not self.brush:
            missing.append("brush")
        return missing


def _find_exe(names: list[str], search_dirs: list[Path]) -> Path | None:
    for name in names:
        found = shutil.which(name)
        if found:
            return Path(found).resolve()
    for base in search_dirs:
        if not base.exists():
            continue
        for name in names:
            for match in base.rglob(name):
                if match.is_file():
                    return match
    return None


def discover_tools(tools_dir: Path) -> ToolPaths:
    """Find colmap and brush on PATH or inside tools_dir."""
    search_dirs = [tools_dir.resolve()]
    # The Windows batch launcher reparses quoted paths and fails on spaces.
    colmap = _find_exe(["colmap.exe", "colmap", "colmap.bat"], search_dirs)
    if colmap and colmap.suffix.lower() == ".bat":
        binary = colmap.parent / "bin" / "colmap.exe"
        if binary.is_file():
            colmap = binary
    return ToolPaths(
        colmap=colmap,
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


def _download_zip(
    url: str,
    zip_path: Path,
    label: str,
    progress_cb: ProgressCallback | None,
    cancel_event: threading.Event | None,
) -> None:
    check_cancelled(cancel_event)
    req = urllib.request.Request(url, headers={"User-Agent": "Splatter-Windows-App"})
    with urllib.request.urlopen(req, timeout=60) as resp:
        total = int(resp.headers.get("Content-Length") or 0)
        downloaded = 0
        chunk_size = 256 * 1024
        with open(zip_path, "wb") as f:
            while True:
                check_cancelled(cancel_event)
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


def _download_and_extract_zip(
    url: str,
    dest_dir: Path,
    label: str,
    progress_cb: ProgressCallback | None = None,
    cancel_event: threading.Event | None = None,
) -> Path:
    dest_dir.mkdir(parents=True, exist_ok=True)
    extract_dir = dest_dir / label
    # Keep partial installations outside the tree searched by discover_tools.
    with tempfile.TemporaryDirectory(dir=dest_dir.parent) as temp:
        zip_path = Path(temp) / "release.zip"
        staging = Path(temp) / label
        _download_zip(url, zip_path, label, progress_cb, cancel_event)
        if progress_cb:
            progress_cb(f"Extracting {label}...", 0.9)
        try:
            with zipfile.ZipFile(zip_path) as archive:
                for member in archive.infolist():
                    check_cancelled(cancel_event)
                    archive.extract(member, staging)
        except zipfile.BadZipFile as exc:
            raise RuntimeError(f"Invalid {label} download. Retry tool installation.") from exc
        check_cancelled(cancel_event)
        if not staging.is_dir():
            raise RuntimeError(f"Empty {label} download.")
        if extract_dir.exists():
            extract_dir = extract_dir / Path(temp).name
        staging.rename(extract_dir)
    if progress_cb:
        progress_cb(f"{label} installed.", 1.0)
    return extract_dir


def install_missing_tools(
    tools_dir: Path,
    has_cuda: bool,
    progress_cb: ProgressCallback | None = None,
    cancel_event: threading.Event | None = None,
) -> ToolPaths:
    """Download and extract missing COLMAP and Brush Windows binaries into tools_dir."""
    current = discover_tools(tools_dir)
    total = len(current.missing_names())
    completed = 0

    def report(message: str, fraction: float) -> None:
        if progress_cb:
            progress_cb(message, (completed + fraction) / total)

    if current.brush is None:
        check_cancelled(cancel_event)
        report("Fetching latest Brush (3DGS) Windows release...", 0.0)
        _, brush_url = _fetch_github_asset_url(
            "ArthurBrussee/brush",
            lambda n: n.lower().endswith(".zip") and "windows" in n.lower(),
        )
        _download_and_extract_zip(brush_url, tools_dir, "brush", report, cancel_event)
        completed += 1

    if current.colmap is None:
        check_cancelled(cancel_event)
        report("Fetching latest COLMAP Windows release...", 0.0)

        def matches_colmap(name: str) -> bool:
            name = name.lower()
            if not name.endswith(".zip") or "windows" not in name:
                return False
            if "nocuda" in name:
                return not has_cuda
            return has_cuda and "cuda" in name

        _, colmap_url = _fetch_github_asset_url("colmap/colmap", matches_colmap)
        _download_and_extract_zip(colmap_url, tools_dir, "colmap", report, cancel_event)

    installed = discover_tools(tools_dir)
    if not installed.all_ready:
        raise RuntimeError(f"Missing executables after installation: {', '.join(installed.missing_names())}")
    return installed
