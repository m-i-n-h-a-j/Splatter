"""Windows desktop GUI (CustomTkinter) for Splatter Video-to-3DGS."""

from __future__ import annotations

import os
import re
import threading
import time
import tkinter as tk
import tkinter.font as tkfont
from pathlib import Path
from tkinter import filedialog, messagebox

import customtkinter as ctk
from PIL import ImageTk

from splatter.config import PRESETS, PipelineConfig
from splatter.pipeline.hardware import HardwareInfo, detect_hardware
from splatter.pipeline.runner import PipelineResult, run_pipeline
from splatter.pipeline.smart_frames import probe_video
from splatter.pipeline.tool_manager import discover_tools, install_missing_tools
from splatter.ui.splat_art import SplatField

ctk.set_appearance_mode("dark")

# Palette: "darkroom plum" with the splat hues as accents.
INK = "#15121C"
PANEL = "#1E1928"
RAISED = "#2A2336"
LINE = "#3A3049"
TEXT = "#EDE7F3"
MUTED = "#9A90A8"
FAINT = "#6E6580"
SEAFOAM = "#8BE0D0"
SEAFOAM_HOVER = "#A6EBDD"
PEACH = "#F59E7B"
LAVENDER = "#C49BFF"
AMBER = "#F2CB80"
ROSE = "#FF7B8A"

STAGES = ["Pick frames", "Solve cameras", "Train splats", "Export to Blender"]


def _sanitize_project_name(name: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9_\-]+", "_", name.strip()).strip("_")
    return cleaned or "splat_project"


def _pick_family(*candidates: str) -> str:
    available = set(tkfont.families())
    for name in candidates:
        if name in available:
            return name
    return candidates[-1]


class PresetCard(ctk.CTkFrame):
    """A selectable card showing one quality preset."""

    def __init__(self, master, name: str, description: str, suggested: bool, on_pick, fonts) -> None:
        super().__init__(master, fg_color=PANEL, corner_radius=10, border_width=1, border_color=LINE)
        self.name = name
        self._on_pick = on_pick
        self.enabled = True
        self.grid_columnconfigure(0, weight=1)

        title = name.split(" (")[0]
        self.title_lbl = ctk.CTkLabel(self, text=title, font=fonts["card_title"], text_color=TEXT, anchor="w")
        self.title_lbl.grid(row=0, column=0, padx=(12, 6), pady=(8, 0), sticky="w")
        self.tag_lbl = ctk.CTkLabel(
            self,
            text="Suggested for this PC" if suggested else "",
            font=fonts["small"],
            text_color=SEAFOAM,
        )
        self.tag_lbl.grid(row=0, column=1, padx=(0, 12), pady=(8, 0), sticky="e")
        self.desc_lbl = ctk.CTkLabel(
            self,
            text=description,
            font=fonts["small"],
            text_color=MUTED,
            anchor="w",
            justify="left",
            wraplength=270,
        )
        self.desc_lbl.grid(row=1, column=0, columnspan=2, padx=12, pady=(0, 9), sticky="w")

        for w in (self, self.title_lbl, self.tag_lbl, self.desc_lbl):
            w.bind("<Button-1>", self._click)
            w.configure(cursor="hand2")

    def _click(self, _event=None) -> None:
        if self.enabled:
            self._on_pick(self.name)

    def set_selected(self, selected: bool) -> None:
        self.configure(
            fg_color=RAISED if selected else PANEL,
            border_color=SEAFOAM if selected else LINE,
            border_width=2 if selected else 1,
        )


class StageRail(ctk.CTkFrame):
    """The four pipeline stages, shown as a numbered sequence."""

    def __init__(self, master, fonts) -> None:
        super().__init__(master, fg_color="transparent")
        self._badges: list[ctk.CTkLabel] = []
        self._names: list[ctk.CTkLabel] = []
        self._links: list[ctk.CTkFrame] = []
        for i, name in enumerate(STAGES):
            col = i * 2
            self.grid_columnconfigure(col + 1, weight=1)
            cell = ctk.CTkFrame(self, fg_color="transparent")
            cell.grid(row=0, column=col, sticky="w")
            badge = ctk.CTkLabel(
                cell, text=str(i + 1), width=26, height=26, corner_radius=13,
                fg_color=RAISED, text_color=MUTED, font=fonts["badge"],
            )
            badge.pack(side="left")
            lbl = ctk.CTkLabel(cell, text=name, font=fonts["body"], text_color=MUTED)
            lbl.pack(side="left", padx=(8, 0))
            self._badges.append(badge)
            self._names.append(lbl)
            if i < len(STAGES) - 1:
                link = ctk.CTkFrame(self, height=2, fg_color=LINE, corner_radius=1)
                link.grid(row=0, column=col + 1, sticky="ew", padx=10)
                self._links.append(link)

    def set_state(self, active: int, failed: bool = False, done_all: bool = False) -> None:
        """active is 1..4 for a running stage, 0 for idle."""
        for i, (badge, lbl) in enumerate(zip(self._badges, self._names), start=1):
            if done_all or i < active:
                badge.configure(text="✓", fg_color=SEAFOAM, text_color=INK)
                lbl.configure(text_color=TEXT)
            elif i == active:
                color = ROSE if failed else PEACH
                badge.configure(text=str(i), fg_color=color, text_color=INK)
                lbl.configure(text_color=color)
            else:
                badge.configure(text=str(i), fg_color=RAISED, text_color=MUTED)
                lbl.configure(text_color=MUTED)
        for i, link in enumerate(self._links, start=1):
            link.configure(fg_color=SEAFOAM if (done_all or i < active) else LINE)


class SplatterApp(ctk.CTk):
    """Main Windows Desktop application window for Splatter."""

    def __init__(self) -> None:
        super().__init__()
        self.title("Splatter")
        sh = self.winfo_screenheight()
        self.geometry(f"1180x{min(820, sh - 90)}+40+10")
        self.minsize(1000, 600)
        self.configure(fg_color=INK)

        self.tools_dir = Path(__file__).resolve().parent.parent.parent / "tools"
        self.hw: HardwareInfo = detect_hardware()
        self.cancel_event = threading.Event()
        self.worker_thread: threading.Thread | None = None
        self.last_result: PipelineResult | None = None
        self.busy = False

        self.splat_field = SplatField()
        self._art_progress = 0.0
        self._art_dim = 0.55
        self._art_size = (0, 0)
        self._art_last = 0.0
        self._art_pending = False
        self._art_image: ImageTk.PhotoImage | None = None

        self._init_fonts()
        self._build_ui()
        self._select_preset(self.hw.recommended_preset)
        self._refresh_tool_status()

        self.bind("<Control-o>", lambda _e: self._browse_video())
        self.bind("<Control-Return>", lambda _e: self._on_start())
        self.protocol("WM_DELETE_WINDOW", self._on_close)

    # ------------------------------------------------------------------ fonts
    def _init_fonts(self) -> None:
        display = _pick_family("Bahnschrift SemiBold", "Bahnschrift", "Segoe UI Semibold", "Segoe UI")
        display_cond = _pick_family("Bahnschrift SemiBold SemiConden", "Bahnschrift SemiBold", "Segoe UI Semibold")
        body = _pick_family("Segoe UI", "Arial")
        mono = _pick_family("Cascadia Mono", "Consolas", "Courier New")
        self.fonts = {
            "brand": ctk.CTkFont(family=display, size=26),
            "tagline": ctk.CTkFont(family=body, size=13),
            "section": ctk.CTkFont(family=display_cond, size=15),
            "card_title": ctk.CTkFont(family=display, size=14),
            "badge": ctk.CTkFont(family=display, size=12),
            "body": ctk.CTkFont(family=body, size=13),
            "body_bold": ctk.CTkFont(family=body, size=13, weight="bold"),
            "small": ctk.CTkFont(family=body, size=11),
            "status": ctk.CTkFont(family=display, size=17),
            "percent": ctk.CTkFont(family=display, size=17),
            "button": ctk.CTkFont(family=display, size=15),
            "mono": ctk.CTkFont(family=mono, size=11),
        }

    # --------------------------------------------------------------- building
    def _section(self, parent, text: str, row: int, top: int = 18) -> None:
        ctk.CTkLabel(parent, text=text, font=self.fonts["section"], text_color=TEXT, anchor="w").grid(
            row=row, column=0, columnspan=2, padx=4, pady=(top, 6), sticky="w"
        )

    def _entry(self, parent, var: tk.StringVar, **kw) -> ctk.CTkEntry:
        return ctk.CTkEntry(
            parent, textvariable=var, height=34, corner_radius=8, border_width=1,
            fg_color=PANEL, border_color=LINE, text_color=TEXT, font=self.fonts["body"], **kw,
        )

    def _ghost_button(self, parent, text: str, command, width: int = 90) -> ctk.CTkButton:
        return ctk.CTkButton(
            parent, text=text, command=command, width=width, height=34, corner_radius=8,
            fg_color=RAISED, hover_color=LINE, text_color=TEXT, font=self.fonts["body"],
            border_width=1, border_color=LINE,
        )

    def _build_ui(self) -> None:
        self.grid_columnconfigure(1, weight=1)
        self.grid_rowconfigure(1, weight=1)
        self._build_header()
        self._build_sidebar()
        self._build_main()

    def _build_header(self) -> None:
        header = ctk.CTkFrame(self, fg_color="transparent")
        header.grid(row=0, column=0, columnspan=2, padx=24, pady=(18, 10), sticky="ew")
        header.grid_columnconfigure(1, weight=1)

        ctk.CTkLabel(header, text="Splatter", font=self.fonts["brand"], text_color=TEXT).grid(
            row=0, column=0, sticky="w"
        )
        sub = ctk.CTkFrame(header, fg_color="transparent")
        sub.grid(row=0, column=1, padx=(18, 0), sticky="w")
        ctk.CTkLabel(
            sub, text="Turn a walk-around video into a Gaussian splat for Blender",
            font=self.fonts["tagline"], text_color=MUTED, height=18,
        ).pack(anchor="w")
        ctk.CTkLabel(
            sub, text=self.hw.summary_label, font=self.fonts["small"], text_color=FAINT, height=16,
        ).pack(anchor="w")

        chip = ctk.CTkFrame(header, fg_color=PANEL, corner_radius=17, border_width=1, border_color=LINE)
        chip.grid(row=0, column=2, sticky="e")
        self.tool_dot = ctk.CTkLabel(chip, text="●", font=self.fonts["body"], text_color=MUTED, width=10)
        self.tool_dot.pack(side="left", padx=(14, 6), pady=4)
        self.tool_status_lbl = ctk.CTkLabel(chip, text="Checking tools…", font=self.fonts["body"], text_color=TEXT)
        self.tool_status_lbl.pack(side="left", padx=(0, 8))
        self.setup_tools_btn = ctk.CTkButton(
            chip, text="Install tools", width=100, height=26, corner_radius=13,
            fg_color=RAISED, hover_color=LINE, text_color=TEXT, font=self.fonts["small"],
            command=self._on_setup_tools,
        )
        self.setup_tools_btn.pack(side="left", padx=(0, 5), pady=4)

    def _build_sidebar(self) -> None:
        side = ctk.CTkScrollableFrame(
            self, width=330, fg_color="transparent",
            scrollbar_button_color=RAISED, scrollbar_button_hover_color=LINE,
        )
        side.grid(row=1, column=0, padx=(16, 0), pady=(0, 16), sticky="ns")
        side.grid_columnconfigure(0, weight=1)
        self.side = side

        # Source video: one big target to click.
        self._section(side, "Source video", 0, top=4)
        self.video_var = tk.StringVar()
        self.video_btn = ctk.CTkButton(
            side, text="Choose a video…   Ctrl+O", height=58, corner_radius=10,
            fg_color=PANEL, hover_color=RAISED, text_color=TEXT, font=self.fonts["body"],
            border_width=1, border_color=LINE, anchor="w", command=self._browse_video,
        )
        self.video_btn.grid(row=1, column=0, columnspan=2, padx=4, sticky="ew")
        self.video_info_lbl = ctk.CTkLabel(
            side,
            text="Orbit your subject slowly and steadily.\nSharp, overlapping views give the best splat.",
            font=self.fonts["small"], text_color=MUTED, justify="left", anchor="w",
        )
        self.video_info_lbl.grid(row=2, column=0, columnspan=2, padx=6, pady=(6, 0), sticky="w")

        # Destination
        self._section(side, "Save to", 3)
        out_row = ctk.CTkFrame(side, fg_color="transparent")
        out_row.grid(row=4, column=0, columnspan=2, padx=4, sticky="ew")
        out_row.grid_columnconfigure(0, weight=1)
        self.output_var = tk.StringVar(value=str(Path.home() / "Documents" / "SplatterProjects"))
        self._entry(out_row, self.output_var).grid(row=0, column=0, sticky="ew")
        self._ghost_button(out_row, "Browse", self._browse_output, width=76).grid(row=0, column=1, padx=(8, 0))

        ctk.CTkLabel(side, text="Project name", font=self.fonts["small"], text_color=MUTED).grid(
            row=5, column=0, padx=6, pady=(10, 2), sticky="w"
        )
        self.project_var = tk.StringVar(value="my_splat")
        self._entry(side, self.project_var).grid(row=6, column=0, columnspan=2, padx=4, sticky="ew")

        # Quality presets as cards
        self._section(side, "Quality", 7)
        self.preset_var = tk.StringVar(value=self.hw.recommended_preset)
        self.preset_cards: dict[str, PresetCard] = {}
        for i, (name, preset) in enumerate(PRESETS.items()):
            card = PresetCard(
                side, name, preset.description, name == self.hw.recommended_preset,
                self._select_preset, self.fonts,
            )
            card.grid(row=8 + i, column=0, columnspan=2, padx=4, pady=(0, 6), sticky="ew")
            self.preset_cards[name] = card
        row = 8 + len(PRESETS)

        # Fine-tune (collapsed by default)
        self.frames_var = tk.StringVar(value="80")
        self.res_var = tk.StringVar(value="1600")
        self.steps_var = tk.StringVar(value="15000")
        self.sh_var = tk.StringVar(value="3")
        self.tune_btn = ctk.CTkButton(
            side, text="▸  Fine-tune settings", anchor="w", height=28, fg_color="transparent",
            hover_color=PANEL, text_color=MUTED, font=self.fonts["body"], command=self._toggle_tune,
        )
        self.tune_btn.grid(row=row, column=0, columnspan=2, padx=0, pady=(6, 0), sticky="ew")
        self.tune_frame = ctk.CTkFrame(side, fg_color=PANEL, corner_radius=10)
        self.tune_frame.grid_columnconfigure((0, 1), weight=1)
        fields = [
            ("Frames to keep", self.frames_var),
            ("Max image size (px)", self.res_var),
            ("Training steps", self.steps_var),
            ("Colour detail (SH 0–3)", self.sh_var),
        ]
        for i, (label, var) in enumerate(fields):
            r, c = divmod(i, 2)
            cell = ctk.CTkFrame(self.tune_frame, fg_color="transparent")
            cell.grid(row=r, column=c, padx=10, pady=(10 if r == 0 else 4, 10 if r == 1 else 4), sticky="ew")
            cell.grid_columnconfigure(0, weight=1)
            ctk.CTkLabel(cell, text=label, font=self.fonts["small"], text_color=MUTED).grid(row=0, column=0, sticky="w")
            self._entry(cell, var, width=120).grid(row=1, column=0, sticky="ew")
        self._tune_row = row + 1
        self._tune_open = False

        # Blender export switches
        self._section(side, "Blender export", row + 2)
        self.z_up_var = tk.BooleanVar(value=True)
        self.center_var = tk.BooleanVar(value=True)
        self.prune_var = tk.BooleanVar(value=True)
        self.script_var = tk.BooleanVar(value=True)
        switches = [
            ("Make Z the up axis", self.z_up_var),
            ("Move the splat to the origin", self.center_var),
            ("Remove floaters and stray splats", self.prune_var),
            ("Write a Blender import script", self.script_var),
        ]
        for i, (label, var) in enumerate(switches):
            ctk.CTkSwitch(
                side, text=label, variable=var, font=self.fonts["body"], text_color=TEXT,
                progress_color=SEAFOAM, button_color=TEXT, button_hover_color="#FFFFFF", fg_color=LINE,
            ).grid(row=row + 3 + i, column=0, columnspan=2, padx=6, pady=4, sticky="w")

    def _build_main(self) -> None:
        main = ctk.CTkFrame(self, fg_color=PANEL, corner_radius=16, border_width=1, border_color=LINE)
        main.grid(row=1, column=1, padx=16, pady=(0, 16), sticky="nsew")
        main.grid_columnconfigure(0, weight=1)
        main.grid_rowconfigure(4, weight=1)

        # Splat artwork: densifies as the pipeline progresses.
        self.art_frame = ctk.CTkFrame(main, height=220, fg_color=INK, corner_radius=12)
        self.art_frame.grid(row=0, column=0, padx=14, pady=(14, 0), sticky="ew")
        self.art_frame.grid_propagate(False)
        self.art_lbl = tk.Label(self.art_frame, bg=INK, bd=0, highlightthickness=0)
        self.art_lbl.place(x=6, y=6, relwidth=1, relheight=1, width=-12, height=-12)
        self.art_frame.bind("<Configure>", self._on_art_resize)

        # Stage rail
        self.rail = StageRail(main, self.fonts)
        self.rail.grid(row=1, column=0, padx=22, pady=(16, 6), sticky="ew")

        # Status + actions
        status_row = ctk.CTkFrame(main, fg_color="transparent")
        status_row.grid(row=2, column=0, padx=22, pady=(8, 0), sticky="ew")
        status_row.grid_columnconfigure(0, weight=1)
        self.stage_lbl = ctk.CTkLabel(
            status_row, text="Choose a video to begin.", font=self.fonts["status"],
            text_color=TEXT, anchor="w",
        )
        self.stage_lbl.grid(row=0, column=0, sticky="w")
        self.percent_lbl = ctk.CTkLabel(status_row, text="", font=self.fonts["percent"], text_color=MUTED)
        self.percent_lbl.grid(row=0, column=1, padx=(10, 16))
        self.cancel_btn = ctk.CTkButton(
            status_row, text="Cancel", width=90, height=40, corner_radius=10,
            fg_color="transparent", hover_color="#3A1E2A", text_color=ROSE, border_width=1,
            border_color=LINE, text_color_disabled=FAINT, font=self.fonts["body"], state="disabled",
            command=self._on_cancel,
        )
        self.cancel_btn.grid(row=0, column=2, padx=(0, 8))
        self.start_btn = ctk.CTkButton(
            status_row, text="Build splat", width=150, height=40, corner_radius=10,
            fg_color=SEAFOAM, hover_color=SEAFOAM_HOVER, text_color=INK,
            text_color_disabled=MUTED, font=self.fonts["button"], command=self._on_start,
        )
        self.start_btn.grid(row=0, column=3)

        self.progress_bar = ctk.CTkProgressBar(
            main, height=6, corner_radius=3, fg_color=RAISED, progress_color=SEAFOAM,
        )
        self.progress_bar.grid(row=3, column=0, padx=22, pady=(12, 12), sticky="new")
        self.progress_bar.set(0.0)

        # Log
        self.log_box = ctk.CTkTextbox(
            main, font=self.fonts["mono"], fg_color=INK, text_color=MUTED, corner_radius=10,
            border_width=0, wrap="word", scrollbar_button_color=RAISED,
        )
        self.log_box.grid(row=4, column=0, padx=14, pady=(0, 10), sticky="nsew")
        self.log_box.tag_config("error", foreground=ROSE)
        self.log_box.tag_config("ok", foreground=SEAFOAM)
        self.log_box.tag_config("note", foreground=LAVENDER)
        self.log_box.tag_config("hint", foreground=FAINT)
        self.log_box.insert("end", "Details from each step appear here while a build runs.\n", "hint")
        self.log_box.configure(state="disabled")
        self._log_has_hint = True

        # Result bar
        result = ctk.CTkFrame(main, fg_color="transparent")
        result.grid(row=5, column=0, padx=22, pady=(0, 14), sticky="ew")
        result.grid_columnconfigure(0, weight=1)
        self.result_lbl = ctk.CTkLabel(
            result, text="Nothing built yet.", font=self.fonts["body"], text_color=MUTED, anchor="w",
        )
        self.result_lbl.grid(row=0, column=0, sticky="w")
        self.open_dir_btn = self._ghost_button(result, "Open folder", self._open_output_folder, width=110)
        self.open_dir_btn.grid(row=0, column=1, padx=(8, 0))
        self.open_dir_btn.configure(state="disabled")
        self.copy_blender_btn = self._ghost_button(result, "Copy Blender command", self._copy_blender_cmd, width=170)
        self.copy_blender_btn.grid(row=0, column=2, padx=(8, 0))
        self.copy_blender_btn.configure(state="disabled")

    # ---------------------------------------------------------------- artwork
    def _on_art_resize(self, event) -> None:
        size = (max(8, event.width - 12), max(8, event.height - 12))
        if size != self._art_size:
            self._art_size = size
            self._render_art(force=True)

    def _set_art(self, progress: float, dim: float | None = None) -> None:
        self._art_progress = progress
        if dim is not None:
            self._art_dim = dim
        self._render_art()

    def _render_art(self, force: bool = False) -> None:
        """Re-render the splat art, throttled so fast progress updates stay cheap."""
        now = time.monotonic()
        if not force and now - self._art_last < 0.15:
            if not self._art_pending:
                self._art_pending = True
                self.after(160, self._flush_art)
            return
        self._art_last = now
        w, h = self._art_size
        if w <= 8 or h <= 8:
            return
        img = self.splat_field.render(w, h, self._art_progress, self._art_dim)
        self._art_image = ImageTk.PhotoImage(img)
        self.art_lbl.configure(image=self._art_image)

    def _flush_art(self) -> None:
        self._art_pending = False
        self._render_art(force=True)

    # ---------------------------------------------------------------- helpers
    def _log(self, msg: str) -> None:
        low = msg.lower()
        if "error" in low or "failed" in low:
            tag = "error"
        elif "complete" in low or "ready" in low or "copied" in low:
            tag = "ok"
        elif msg.startswith("Starting") or msg.startswith("Checking"):
            tag = "note"
        else:
            tag = None

        def _append() -> None:
            self.log_box.configure(state="normal")
            if self._log_has_hint:
                self.log_box.delete("1.0", "end")
                self._log_has_hint = False
            self.log_box.insert("end", msg + "\n", tag) if tag else self.log_box.insert("end", msg + "\n")
            self.log_box.see("end")
            self.log_box.configure(state="disabled")

        self.after(0, _append)

    def _toggle_tune(self) -> None:
        self._tune_open = not self._tune_open
        if self._tune_open:
            self.tune_frame.grid(row=self._tune_row, column=0, columnspan=2, padx=4, pady=(4, 0), sticky="ew")
            self.tune_btn.configure(text="▾  Fine-tune settings")
        else:
            self.tune_frame.grid_forget()
            self.tune_btn.configure(text="▸  Fine-tune settings")

    def _select_preset(self, preset_name: str) -> None:
        if preset_name not in PRESETS:
            preset_name = "Balanced (Recommended)"
        preset = PRESETS[preset_name]
        self.preset_var.set(preset_name)
        for name, card in self.preset_cards.items():
            card.set_selected(name == preset_name)
        self.frames_var.set(str(preset.target_frames))
        self.res_var.set(str(preset.max_image_size))
        self.steps_var.set(str(preset.training_steps))
        self.sh_var.set(str(preset.sh_degree))

    # Kept for compatibility with any external callers.
    _apply_preset = _select_preset

    def _refresh_tool_status(self) -> None:
        tools = discover_tools(self.tools_dir)
        if tools.all_ready:
            self.tool_dot.configure(text_color=SEAFOAM)
            self.tool_status_lbl.configure(text="COLMAP and Brush installed")
            self.setup_tools_btn.pack_forget()
            self.tool_status_lbl.pack_configure(padx=(0, 14))
        else:
            missing = ", ".join(tools.missing_names())
            self.tool_dot.configure(text_color=AMBER)
            self.tool_status_lbl.configure(text=f"Missing {missing}")
            self.tool_status_lbl.pack_configure(padx=(0, 8))
            self.setup_tools_btn.pack(side="left", padx=(0, 5), pady=4)
            self.setup_tools_btn.configure(state="normal")

    def _browse_video(self) -> None:
        if self.busy:
            return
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
        name = p.name if len(p.name) <= 34 else p.name[:31] + "…"
        self.video_btn.configure(text=name, border_color=SEAFOAM)
        try:
            meta = probe_video(p)
            self.video_info_lbl.configure(
                text=(
                    f"{meta.width}×{meta.height}, {meta.fps:.0f} fps\n"
                    f"{meta.duration_sec:.1f} s, {meta.frame_count:,} frames"
                ),
                text_color=TEXT,
            )
            self.stage_lbl.configure(text="Ready to build.")
        except Exception as exc:
            self.video_info_lbl.configure(text=f"Can't read this video: {exc}", text_color=ROSE)

    def _browse_output(self) -> None:
        path = filedialog.askdirectory(title="Select Output Folder")
        if path:
            self.output_var.set(path)

    def _set_busy(self, busy: bool) -> None:
        self.busy = busy
        state = "disabled" if busy else "normal"
        self.start_btn.configure(state=state)
        self.setup_tools_btn.configure(state=state)
        self.video_btn.configure(state=state)
        for card in self.preset_cards.values():
            card.enabled = not busy
        self.cancel_btn.configure(
            state="normal" if busy else "disabled",
            border_color="#5A2E3D" if busy else LINE,
        )
        self.start_btn.configure(fg_color=RAISED if busy else SEAFOAM)

    def _set_progress(self, msg: str, overall: float) -> None:
        self.stage_lbl.configure(text=msg)
        self.progress_bar.set(overall)
        self.percent_lbl.configure(text=f"{overall * 100:.0f}%")

    # ---------------------------------------------------------------- actions
    def _on_setup_tools(self) -> None:
        if self.busy:
            return
        self.cancel_event.clear()
        self._set_busy(True)
        self._log("Checking and installing missing Windows tools (COLMAP & Brush)...")

        def _worker() -> None:
            try:
                install_missing_tools(
                    self.tools_dir,
                    has_cuda=self.hw.has_nvidia_cuda,
                    cancel_event=self.cancel_event,
                    progress_cb=lambda msg, p: self.after(0, lambda m=msg, pct=p: self._set_progress(m, pct)),
                )
                self._log("Tool setup complete!")
                self.after(0, lambda: self._set_progress("Tools installed.", 1.0))
            except InterruptedError:
                self.after(0, lambda: self._set_progress("Tool setup cancelled.", 0.0))
            except Exception as exc:
                self._log(f"ERROR installing tools: {exc}")
                self.after(0, lambda: self._set_progress("Tool setup failed.", 0.0))
                self.after(0, lambda e=str(exc): messagebox.showerror("Tool Setup Error", e))
            finally:
                self.after(0, lambda: (self._set_busy(False), self._refresh_tool_status()))

        threading.Thread(target=_worker, daemon=True).start()

    def _on_start(self) -> None:
        if self.busy:
            return
        video_str = self.video_var.get().strip()
        if not video_str or not Path(video_str).is_file():
            messagebox.showwarning("Choose a video", "Pick the video you want to turn into a splat.")
            return

        output_str = self.output_var.get().strip()
        if not output_str:
            messagebox.showwarning("Choose a folder", "Pick a folder to save the project in.")
            return

        try:
            target_frames = max(12, int(self.frames_var.get()))
            max_res = max(256, int(self.res_var.get()))
            steps = max(500, int(self.steps_var.get()))
            sh_deg = max(0, min(3, int(self.sh_var.get())))
        except ValueError:
            messagebox.showwarning("Check fine-tune settings", "Fine-tune settings must be whole numbers.")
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
        self.result_lbl.configure(text="Building…", text_color=MUTED)
        self.rail.set_state(0)
        self._set_progress("Starting…", 0.0)
        self._set_art(0.0, dim=1.0)
        self._log(f"Starting conversion for '{config.video_path.name}' -> project '{project_name}'")

        current = {"stage": 0, "setup": False}

        def _stage_cb(stage: int, msg: str, frac: float) -> None:
            frac = max(0.0, min(1.0, frac))
            if stage == 0:
                current["setup"] = True
            offset = 0.1 if current["setup"] else 0.0
            overall = frac * offset if stage == 0 else offset + (1 - offset) * ((stage - 1) + frac) / 4
            current["stage"] = stage

            def _ui(m=msg, o=overall, s=stage, f=frac) -> None:
                if s == 4:
                    self.cancel_btn.configure(state="disabled")
                self._set_progress(m, o)
                self.rail.set_state(s)
                # The art tracks training most closely: that's where splats appear.
                art = {0: 0.0, 1: 0.04 * f, 2: 0.04 + 0.08 * f, 3: 0.12 + 0.83 * f, 4: 0.95 + 0.05 * f}[s]
                self._set_art(art)

            self.after(0, _ui)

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
                self.after(0, lambda: self._on_stopped("Cancelled. Change settings and build again.", False))
            except Exception as exc:
                self._log(f"ERROR: {exc}")
                self.after(
                    0,
                    lambda e=str(exc): (
                        self._on_stopped("Build failed. The log below shows the cause.", True),
                        messagebox.showerror("Build failed", e),
                    ),
                )
            finally:
                self.after(0, lambda: (self._set_busy(False), self._refresh_tool_status()))

        self._current_stage = current
        self.worker_thread = threading.Thread(target=_worker, daemon=True)
        self.worker_thread.start()

    def _on_stopped(self, text: str, failed: bool) -> None:
        self.stage_lbl.configure(text=text)
        self.rail.set_state(self._current_stage["stage"], failed=failed)
        self.result_lbl.configure(text="Nothing built yet.", text_color=MUTED)
        self._set_art(self._art_progress, dim=0.45)

    def _on_cancel(self) -> None:
        self.cancel_event.set()
        self.cancel_btn.configure(state="disabled")
        self.stage_lbl.configure(text="Cancelling…")

    def _on_close(self) -> None:
        if self.busy:
            self.cancel_event.set()
            self.withdraw()
            self.after(100, self._on_close)
        else:
            self.destroy()

    def _on_success(self, res: PipelineResult) -> None:
        rep = res.blender_report
        self.rail.set_state(4, done_all=True)
        self._set_progress("Your splat is ready for Blender.", 1.0)
        self._set_art(1.0, dim=1.0)
        self.result_lbl.configure(
            text=f"{rep.output_path.name}   {rep.final_splats:,} splats   {rep.file_size_mb:.1f} MB",
            text_color=SEAFOAM,
        )
        self.open_dir_btn.configure(state="normal")
        if rep.blender_script_path:
            self.copy_blender_btn.configure(state="normal")
        self._log(f"Complete: {rep.output_path}")
        if rep.blender_script_path:
            self._log(f"Blender script: {rep.blender_script_path}")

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
        self.copy_blender_btn.configure(text="Copied")
        self.after(1600, lambda: self.copy_blender_btn.configure(text="Copy Blender command"))


def launch_gui() -> None:
    app = SplatterApp()
    app.mainloop()
