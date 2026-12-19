"""Windows hardware detection (GPU, CUDA, CPU, RAM) and preset recommendations."""

from __future__ import annotations

import ctypes
import os
import shutil
import subprocess
from dataclasses import dataclass


@dataclass(frozen=True)
class HardwareInfo:
    """Summary of local Windows compute hardware."""

    gpu_name: str
    has_nvidia_cuda: bool
    vram_mb: int | None
    cpu_threads: int
    ram_gb: float

    @property
    def summary_label(self) -> str:
        cuda_tag = "CUDA" if self.has_nvidia_cuda else "CPU camera tracking"
        vram_tag = f" • {self.vram_mb // 1024}GB VRAM" if self.vram_mb and self.vram_mb >= 1024 else ""
        ram_tag = f"{self.ram_gb:.1f}GB RAM" if self.ram_gb else "RAM unknown"
        return f"{self.gpu_name} ({cuda_tag}{vram_tag}) • {ram_tag}"

    @property
    def recommended_preset(self) -> str:
        if self.has_nvidia_cuda and (self.vram_mb or 0) >= 10240:
            return "High Quality (Blender HQ)"
        if self.has_nvidia_cuda and (self.vram_mb or 0) >= 5120:
            return "Balanced (Recommended)"
        return "Draft (Fast)"


def _query_nvidia_smi() -> tuple[str, int] | None:
    if not shutil.which("nvidia-smi"):
        return None
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader,nounits"],
            text=True,
            timeout=5,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        ).strip()
        if not out:
            return None
        first_line = out.splitlines()[0]
        parts = [p.strip() for p in first_line.split(",")]
        name = parts[0]
        vram = int(float(parts[1])) if len(parts) > 1 and parts[1].isdigit() else 0
        return name, vram
    except Exception:
        return None


def _query_windows_gpu_and_ram() -> tuple[str, float]:
    gpu_name = "Unknown GPU"
    ram_gb = 0.0
    try:
        ps_cmd = (
            "$g = (Get-CimInstance Win32_VideoController | Select-Object -First 1 -ExpandProperty Name); "
            "$r = [math]::Round((Get-CimInstance Win32_ComputerSystem).TotalPhysicalMemory / 1GB, 2); "
            "Write-Output \"$g|$r\""
        )
        out = subprocess.check_output(
            ["powershell", "-NoProfile", "-Command", ps_cmd],
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=8,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        ).strip()
        if "|" in out:
            g, r = out.split("|", 1)
            if g.strip():
                gpu_name = g.strip()
            try:
                ram_gb = float(r.strip().replace(",", "."))
            except ValueError:
                pass
    except Exception:
        pass
    if ram_gb <= 0 and os.name == "nt":
        # Some Windows accounts cannot query the CIM provider.
        kib = ctypes.c_ulonglong()
        if ctypes.windll.kernel32.GetPhysicallyInstalledSystemMemory(ctypes.byref(kib)):
            ram_gb = kib.value / (1024 * 1024)
    return gpu_name, ram_gb


def detect_hardware() -> HardwareInfo:
    """Detect GPU, CUDA availability, CPU threads, and system RAM on Windows."""
    cpu_threads = os.cpu_count() or 4
    nv = _query_nvidia_smi()
    win_gpu, ram_gb = _query_windows_gpu_and_ram()

    if nv is not None:
        return HardwareInfo(
            gpu_name=nv[0],
            has_nvidia_cuda=True,
            vram_mb=nv[1] if nv[1] > 0 else None,
            cpu_threads=cpu_threads,
            ram_gb=ram_gb,
        )

    return HardwareInfo(
        gpu_name=win_gpu,
        has_nvidia_cuda=False,
        vram_mb=None,
        cpu_threads=cpu_threads,
        ram_gb=ram_gb,
    )
