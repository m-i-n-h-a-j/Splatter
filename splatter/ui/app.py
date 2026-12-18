"""Modern Windows Desktop GUI (CustomTkinter) for Splatter Video-to-3DGS."""

from __future__ import annotations

import os
import re
import subprocess
import threading
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox

import customtkinter as ctk

from splatter.config import PRESETS, PipelineConfig
from splatter.pipeline.hardware import HardwareInfo, detect_hardware
from splatter.pipeline.runner import PipelineResult, run_pipeline
from splatter.pipeline.smart_frames import probe_video
from splatter.pipeline.tool_manager import discover_tools, install_missing_tools


ctk.set_appearance_mode("dark")
ctk.set_default_color_theme("blue")


def _sanitize_project_name(name: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9_\-]+", "_", name.strip()).strip("_")
    return cleaned or "splat_project"


class SplatterApp(ctk.CTk):
    """Main Windows Desktop application window for Splatter."""

    def __init__(self) -> None:
        super().__init__()
        self.title("Splatter — Smart Video-to-3D Gaussian Splat Converter (Blender HQ)")
        self.geometry("920x780")
        self.minsize(820, 680)

        self.tools_dir = Path(__file__).resolve().parent.parent.parent / "tools"
        self.hw: HardwareInfo = detect_hardware()
        self.cancel_event = threading.Event()
        self.worker_thread: threading.Thread | None = None
        self.last_result: PipelineResult | None = None

        self._build_ui()
        self._apply_preset(self.hw.recommended_preset)
        self._refresh_tool_status()

    def _build_ui(self) -> None:
        self.grid_columnconfigure(0, weight=1)
        self.grid_rowconfigure(4, weight=1)

        # Header
        header = ctk.CTkFrame(self, corner_radius=10)
        header.grid(row=0, column=0, padx=16, pady=(14, 8), sticky="ew")
        header.grid_columnconfigure(0, weight=1)

        title_lbl = ctk.CTkLabel(
            header,
            text="Splatter — Smart Video-to-3D Gaussian Splat Converter",
            font=ctk.CTkFont(size=20, weight="bold"),
        )
        title_lbl.grid(row=0, column=0, padx=14, pady=(10, 2), sticky="w")

        hw_lbl = ctk.CTkLabel(
            header,
            text=f"Hardware: {self.hw.summary_label}",
            font=ctk.CTkFont(size=12),
            text_color="#9CA3AF",
        )
        hw_lbl.grid(row=1, column=0, padx=14, pady=(0, 10), sticky="w")

        self.tool_status_lbl = ctk.CTkLabel(
            header,
            text="Checking tools...",
            font=ctk.CTkFont(size=12),
        )
        self.tool_status_lbl.grid(row=0, column=1, padx=14, pady=(10, 2), sticky="e")

        self.setup_tools_btn = ctk.CTkButton(
            header,
            text="Setup / Download Tools",
            width=170,
            command=self._on_setup_tools,
        )
        self.setup_tools_btn.grid(row=1, column=1, padx=14, pady=(0, 10), sticky="e")

        # Input & Output Panel
        io_frame = ctk.CTkFrame(self, corner_radius=10)
        io_frame.grid(row=1, column=0, padx=16, pady=6, sticky="ew")
        io_frame.grid_columnconfigure(1, weight=1)

        ctk.CTkLabel(io_frame, text="Input Video:", font=ctk.CTkFont(weight="bold")).grid(
            row=0, column=0, padx=12, pady=(10, 4), sticky="w"
        )
        self.video_var = tk.StringVar()
        ctk.CTkEntry(io_frame, textvariable=self.video_var, placeholder_text="Select an .mp4 / .mov / .mkv video...").grid(
            row=0, column=1, padx=6, pady=(10, 4), sticky="ew"
        )
        ctk.CTkButton(io_frame, text="Browse...", width=100, command=self._browse_video).grid(
            row=0, column=2, padx=12, pady=(10, 4)
        )

        self.video_info_lbl = ctk.CTkLabel(
            io_frame,
            text="Tip: Shoot a smooth 360° or orbital video around your subject with minimal motion blur.",
            font=ctk.CTkFont(size=11),
            text_color="#9CA3AF",
        )
        self.video_info_lbl.grid(row=1, column=1, columnspan=2, padx=6, pady=(0, 4), sticky="w")

        ctk.CTkLabel(io_frame, text="Output Folder:", font=ctk.CTkFont(weight="bold")).grid(
            row=2, column=0, padx=12, pady=4, sticky="w"
        )
        default_out = str(Path.home() / "Documents" / "SplatterProjects")
        self.output_var = tk.StringVar(value=default_out)
        ctk.CTkEntry(io_frame, textvariable=self.output_var).grid(
            row=2, column=1, padx=6, pady=4, sticky="ew"
        )
        ctk.CTkButton(io_frame, text="Browse...", width=100, command=self._browse_output).grid(
            row=2, column=2, padx=12, pady=4
        )

        ctk.CTkLabel(io_frame, text="Project Name:", font=ctk.CTkFont(weight="bold")).grid(
            row=3, column=0, padx=12, pady=(4, 10), sticky="w"
        )
        self.project_var = tk.StringVar(value="my_splat")
        ctk.CTkEntry(io_frame, textvariable=self.project_var, width=260).grid(
            row=3, column=1, padx=6, pady=(4, 10), sticky="w"
        )

        # Settings & Blender Options
        cfg_frame = ctk.CTkFrame(self, corner_radius=10)
        cfg_frame.grid(row=2, column=0, padx=16, pady=6, sticky="ew")
        cfg_frame.grid_columnconfigure((0, 1, 2, 3), weight=1)

        ctk.CTkLabel(cfg_frame, text="Quality Preset:", font=ctk.CTkFont(weight="bold")).grid(
            row=0, column=0, padx=12, pady=(10, 4), sticky="w"
        )
        self.preset_var = tk.StringVar(value=self.hw.recommended_preset)
        self.preset_menu = ctk.CTkOptionMenu(
            cfg_frame,
            values=list(PRESETS.keys()),
            variable=self.preset_var,
            command=self._apply_preset,
        )
        self.preset_menu.grid(row=0, column=1, padx=6, pady=(10, 4), sticky="ew")

        self.preset_desc_lbl = ctk.CTkLabel(
            cfg_frame,
            text="",
            font=ctk.CTkFont(size=11),
            text_color="#9CA3AF",
        )
        self.preset_desc_lbl.grid(row=0, column=2, columnspan=2, padx=10, pady=(10, 4), sticky="w")

        # Numeric parameters
        ctk.CTkLabel(cfg_frame, text="Target Keyframes:").grid(row=1, column=0, padx=12, pady=4, sticky="w")
        self.frames_var = tk.StringVar(value="80")
        ctk.CTkEntry(cfg_frame, textvariable=self.frames_var, width=90).grid(row=1, column=1, padx=6, pady=4, sticky="w")

        ctk.CTkLabel(cfg_frame, text="Max Resolution (px):").grid(row=1, column=2, padx=12, pady=4, sticky="w")
        self.res_var = tk.StringVar(value="1600")
        ctk.CTkEntry(cfg_frame, textvariable=self.res_var, width=90).grid(row=1, column=3, padx=6, pady=4, sticky="w")

        ctk.CTkLabel(cfg_frame, text="Training Steps:").grid(row=2, column=0, padx=12, pady=4, sticky="w")
        self.steps_var = tk.StringVar(value="15000")
        ctk.CTkEntry(cfg_frame, textvariable=self.steps_var, width=90).grid(row=2, column=1, padx=6, pady=4, sticky="w")

        ctk.CTkLabel(cfg_frame, text="SH Degree (0-3):").grid(row=2, column=2, padx=12, pady=4, sticky="w")
        self.sh_var = tk.StringVar(value="3")
        ctk.CTkEntry(cfg_frame, textvariable=self.sh_var, width=90).grid(row=2, column=3, padx=6, pady=4, sticky="w")

        # Blender export toggles
        self.z_up_var = tk.BooleanVar(value=True)
        self.center_var = tk.BooleanVar(value=True)
        self.prune_var = tk.BooleanVar(value=True)
        self.script_var = tk.BooleanVar(value=True)

        ctk.CTkCheckBox(cfg_frame, text="Align to Blender Z-Up", variable=self.z_up_var).grid(
            row=3, column=0, padx=12, pady=(6, 10), sticky="w"
        )
        ctk.CTkCheckBox(cfg_frame, text="Center at Origin", variable=self.center_var).grid(
            row=3, column=1, padx=6, pady=(6, 10), sticky="w"
        )
        ctk.CTkCheckBox(cfg_frame, text="Prune Floaters & Outliers", variable=self.prune_var).grid(
            row=3, column=2, padx=6, pady=(6, 10), sticky="w"
        )
        ctk.CTkCheckBox(cfg_frame, text="Generate Blender .py Importer", variable=self.script_var).grid(
            row=3, column=3, padx=6, pady=(6, 10), sticky="w"
        )

        # Action & Progress Bar
        prog_frame = ctk.CTkFrame(self, corner_radius=10)
        prog_frame.grid(row=3, column=0, padx=16, pady=6, sticky="ew")
        prog_frame.grid_columnconfigure(0, weight=1)

        self.stage_lbl = ctk.CTkLabel(
            prog_frame,
            text="Ready to convert video to HQ Blender 3D Gaussian Splat (.ply).",
            font=ctk.CTkFont(size=13, weight="bold"),
        )
        self.stage_lbl.grid(row=0, column=0, padx=14, pady=(10, 4), sticky="w")

        self.progress_bar = ctk.CTkProgressBar(prog_frame)
        self.progress_bar.grid(row=1, column=0, columnspan=2, padx=14, pady=(2, 10), sticky="ew")
        self.progress_bar.set(0.0)

        btn_row = ctk.CTkFrame(prog_frame, fg_color="transparent")
        btn_row.grid(row=0, column=1, padx=12, pady=(8, 2), sticky="e")

        self.start_btn = ctk.CTkButton(
            btn_row,
            text="Convert to 3D Splat",
            width=165,
            height=34,
            font=ctk.CTkFont(weight="bold"),
            command=self._on_start,
        )
        self.start_btn.pack(side="left", padx=(0, 8))

        self.cancel_btn = ctk.CTkButton(
            btn_row,
            text="Cancel",
            width=90,
            height=34,
            fg_color="#7F1D1D",
            hover_color="#991B1B",
            state="disabled",
            command=self._on_cancel,
        )
        self.cancel_btn.pack(side="left")

        # Live Log Console
        log_frame = ctk.CTkFrame(self, corner_radius=10)
        log_frame.grid(row=4, column=0, padx=16, pady=6, sticky="nsew")
        log_frame.grid_columnconfigure(0, weight=1)
        log_frame.grid_rowconfigure(1, weight=1)

        ctk.CTkLabel(log_frame, text="Pipeline Log", font=ctk.CTkFont(weight="bold")).grid(
            row=0, column=0, padx=12, pady=(8, 2), sticky="w"
        )
        self.log_box = ctk.CTkTextbox(log_frame, font=ctk.CTkFont(family="Consolas", size=11))
        self.log_box.grid(row=1, column=0, padx=12, pady=(2, 10), sticky="nsew")
        self.log_box.configure(state="disabled")

        # Footer / Results
        footer = ctk.CTkFrame(self, corner_radius=10)
        footer.grid(row=5, column=0, padx=16, pady=(4, 14), sticky="ew")
        footer.grid_columnconfigure(0, weight=1)

        self.result_lbl = ctk.CTkLabel(
            footer,
            text="Output: No splat generated yet.",
            font=ctk.CTkFont(size=12),
            text_color="#9CA3AF",
        )
        self.result_lbl.grid(row=0, column=0, padx=12, pady=10, sticky="w")

        self.open_dir_btn = ctk.CTkButton(
            footer,
            text="Open Output Folder",
            width=150,
            state="disabled",
            command=self._open_output_folder,
        )
        self.open_dir_btn.grid(row=0, column=1, padx=8, pady=8)

        self.copy_blender_btn = ctk.CTkButton(
            footer,
            text="Copy Blender Command",
            width=165,
            state="disabled",
            command=self._copy_blender_cmd,
        )
        self.copy_blender_btn.grid(row=0, column=2, padx=(0, 12), pady=8)

    def _log(self, msg: str) -> None:
        def _append() -> None:
            self.log_box.configure(state="normal")
            self.log_box.insert("end", msg + "\n")
            self.log_box.see("end")
            self.log_box.configure(state="disabled")

        self.after(0, _append)

    def _apply_preset(self, preset_name: str) -> None:
        preset = PRESETS.get(preset_name, PRESETS["Balanced (Recommended)"])
        self.frames_var.set(str(preset.target_frames))
        self.res_var.set(str(preset.max_image_size))
        self.steps_var.set(str(preset.training_steps))
        self.sh_var.set(str(preset.sh_degree))
        self.preset_desc_lbl.configure(text=preset.description)

    def _refresh_tool_status(self) -> None:
        tools = discover_tools(self.tools_dir)
        if tools.all_ready:
            self.tool_status_lbl.configure(
                text="Tools Ready (colmap + brush)",
                text_color="#34D399",
            )
            self.setup_tools_btn.configure(text="Tools Installed", state="disabled")
        else:
            missing = ", ".join(tools.missing_names())
            self.tool_status_lbl.configure(
                text=f"Missing: {missing}",
                text_color="#FBBF24",
            )
            self.setup_tools_btn.configure(text="Setup / Download Tools", state="normal")

    def _browse_video(self) -> None:
        path = filedialog.askopenfilename(
            title="Select Input Video",
            filetypes=[
                ("Video files", "*.mp4 *.mov *.mkv *.avi *.webm *.m4v"),
                ("All files", "*.*"),
            ],
        )
        if not path:
            return
        self.video_var.set(path)
        p = Path(path)
        self.project_var.set(_sanitize_project_name(p.stem))
        try:
            meta = probe_video(p)
            self.video_info_lbl.configure(
                text=f"{meta.width}x{meta.height} • {meta.fps:.1f} FPS • {meta.duration_sec:.1f}s ({meta.frame_count} frames)",
                text_color="#60A5FA",
            )
        except Exception as exc:
            self.video_info_lbl.configure(text=f"Could not read video metadata: {exc}", text_color="#F87171")

    def _browse_output(self) -> None:
        path = filedialog.askdirectory(title="Select Output Folder")
        if path:
            self.output_var.set(path)

    def _set_busy(self, busy: bool) -> None:
        state = "disabled" if busy else "normal"
        self.start_btn.configure(state=state)
        self.preset_menu.configure(state=state)
        self.cancel_btn.configure(state="normal" if busy else "disabled")

    def _on_setup_tools(self) -> None:
        self._set_busy(True)
        self.setup_tools_btn.configure(state="disabled")
        self._log("Checking and installing missing Windows tools (COLMAP & Brush)...")

        def _worker() -> None:
            try:
                install_missing_tools(
                    self.tools_dir,
                    has_cuda=self.hw.has_nvidia_cuda,
                    progress_cb=lambda msg, p: self.after(
                        0,
                        lambda m=msg, pct=p: (
                            self.stage_lbl.configure(text=m),
                            self.progress_bar.set(pct),
                        ),
                    ),
                )
                self._log("Tool setup complete!")
                self.after(0, lambda: self.stage_lbl.configure(text="All tools ready."))
            except Exception as exc:
                self._log(f"ERROR installing tools: {exc}")
                self.after(0, lambda e=str(exc): messagebox.showerror("Tool Setup Error", e))
            finally:
                self.after(0, lambda: (self._set_busy(False), self._refresh_tool_status()))

        threading.Thread(target=_worker, daemon=True).start()

    def _on_start(self) -> None:
        video_str = self.video_var.get().strip()
        if not video_str or not Path(video_str).is_file():
            messagebox.showwarning("Input Required", "Please select a valid input video file.")
            return

        output_str = self.output_var.get().strip()
        if not output_str:
            messagebox.showwarning("Output Required", "Please select an output folder.")
            return

        try:
            target_frames = max(12, int(self.frames_var.get()))
            max_res = max(256, int(self.res_var.get()))
            steps = max(500, int(self.steps_var.get()))
            sh_deg = max(0, min(3, int(self.sh_var.get())))
        except ValueError:
            messagebox.showwarning("Invalid Settings", "Numeric fields must be valid integers.")
            return

        project_name = _sanitize_project_name(self.project_var.get())
        self.project_var.set(project_name)

        config = PipelineConfig.from_preset(
            video_path=Path(video_str),
            output_dir=Path(output_str),
            project_name=project_name,
            preset_name=self.preset_var.get(),
        )
        config.target_frames = target_frames
        config.max_image_size = max_res
        config.training_steps = steps
        config.sh_degree = sh_deg
        config.align_blender_z_up = self.z_up_var.get()
        config.center_at_origin = self.center_var.get()
        config.prune_floaters = self.prune_var.get()
        config.generate_blender_script = self.script_var.get()
        config.tools_dir = self.tools_dir

        self.cancel_event.clear()
        self._set_busy(True)
        self.open_dir_btn.configure(state="disabled")
        self.copy_blender_btn.configure(state="disabled")
        self._log(f"Starting conversion for '{config.video_path.name}' -> project '{project_name}'")

        def _stage_cb(stage: int, msg: str, frac: float) -> None:
            # Map stages 1..4 to 0.0..1.0 overall bar
            if stage == 0:
                overall = frac * 0.1
            else:
                overall = ((stage - 1) + max(0.0, min(1.0, frac))) / 4.0
            self.after(
                0,
                lambda m=msg, o=overall: (
                    self.stage_lbl.configure(text=m),
                    self.progress_bar.set(o),
                ),
            )

        def _worker() -> None:
            try:
                res = run_pipeline(
                    config=config,
                    stage_cb=_stage_cb,
                    log_cb=self._log,
                    cancel_event=self.cancel_event,
                    auto_install_tools=True,
                    hardware=self.hw,
                )
                self.last_result = res
                self.after(0, lambda r=res: self._on_success(r))
            except InterruptedError as exc:
                self._log(f"Cancelled: {exc}")
                self.after(0, lambda: self.stage_lbl.configure(text="Conversion cancelled."))
            except Exception as exc:
                self._log(f"ERROR: {exc}")
                self.after(
                    0,
                    lambda e=str(exc): (
                        self.stage_lbl.configure(text="Conversion failed. See log for details."),
                        messagebox.showerror("Conversion Error", e),
                    ),
                )
            finally:
                self.after(0, lambda: (self._set_busy(False), self._refresh_tool_status()))

        self.worker_thread = threading.Thread(target=_worker, daemon=True)
        self.worker_thread.start()

    def _on_cancel(self) -> None:
        self.cancel_event.set()
        self.stage_lbl.configure(text="Cancelling current step...")

    def _on_success(self, res: PipelineResult) -> None:
        rep = res.blender_report
        self.result_lbl.configure(
            text=(
                f"Ready: {rep.output_path.name} • {rep.final_splats:,} splats "
                f"({rep.file_size_mb:.2f} MB)"
            ),
            text_color="#34D399",
        )
        self.open_dir_btn.configure(state="normal")
        self.copy_blender_btn.configure(state="normal")
        messagebox.showinfo(
            "Splatter Complete",
            f"3D Gaussian Splat exported for Blender!\n\n"
            f"PLY File: {rep.output_path}\n"
            f"Splats: {rep.final_splats:,} ({rep.file_size_mb:.2f} MB)\n"
            f"Blender Script: {rep.blender_script_path or 'Disabled'}",
        )

    def _open_output_folder(self) -> None:
        if self.last_result:
            os.startfile(str(self.last_result.project_dir))

    def _copy_blender_cmd(self) -> None:
        if not self.last_result or not self.last_result.blender_report.blender_script_path:
            return
        script = self.last_result.blender_report.blender_script_path
        cmd = f'blender --python "{script}"'
        self.clipboard_clear()
        self.clipboard_append(cmd)
        self._log(f"Copied to clipboard: {cmd}")


def launch_gui() -> None:
    app = SplatterApp()
    app.mainloop()
