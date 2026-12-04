import dataclasses
import html as html_lib
import json
import logging
import re
import shutil
import tempfile
import time
import warnings
import zipfile
from pathlib import Path

import cv2
import gradio as gr
import numpy as np
import pandas as pd
import torch
from PIL import Image

from config import get_config, merge_overrides, profile_config
from hardware import HardwareMonitor, HardwareMonitorConfig, temp_level
from i18n import LANGUAGES, localize_columns, t
from jobs import ACTIVE_STATUSES, JobCancelled, JobConfig, JobManager, RunStore
from model_cache import MODEL_CACHE
from presets import DEFAULT_PRESET, PresetStore
from profiles import DEFAULT_PROFILE, PROFILES, offered
from profiles.base import BOOL, COUNT_STAINS, HSV, ModelUnavailable
from stack import PLAIN_TYPES, STACK_TYPES, load
from superplot import larva_table, superplot
from tracker import Tracker, report

CONFIG = get_config()
APP_CFG = CONFIG["app"]
RETENTION_S = APP_CFG["result_retention_minutes"] * 60
HSV_MAX = (179, 255, 255)  # 8-bit OpenCV hue only spans 0-179
PRESETS = PresetStore()
JOB_CFG = JobConfig.from_app_config(APP_CFG, base_dir=Path(__file__).resolve().parent)
RUN_STORE = RunStore(JOB_CFG)
JOB_MANAGER = JobManager(RUN_STORE, on_idle=lambda: MODEL_CACHE.unload_all(reason="idle"))
HW_CFG = HardwareMonitorConfig.from_app_config(APP_CFG)
HW_MONITOR = HardwareMonitor(HW_CFG)
log = logging.getLogger(__name__)

_TMPDIR = Path(tempfile.mkdtemp(prefix="nhri_"))


def new_run_dir():
    """Private output folder per request, so concurrent users never overwrite each other.
    Folders older than the retention period are removed."""
    now = time.time()
    for d in _TMPDIR.iterdir():
        if now - d.stat().st_mtime > RETENTION_S:
            shutil.rmtree(d, ignore_errors=True)
    return Path(tempfile.mkdtemp(dir=_TMPDIR))


def device_name():
    """GPU the models run on, or None when they run on the CPU (both profiles choose with this same test)."""
    return torch.cuda.get_device_name(0) if torch.cuda.is_available() else None


def make_tracker(progress, lang, units, uses_model):
    """Tracker drawing on a Gradio progress bar. Only analyses that run a model name the device and, without a
    GPU, get the longer stall threshold."""
    gpu = device_name()
    device = "" if not uses_model else t("device_gpu", lang, name=gpu) if gpu else t("device_cpu", lang)
    stall = APP_CFG["stall_warning_cpu_s"] if uses_model and not gpu else APP_CFG["stall_warning_s"]
    return Tracker(lambda fraction, desc: progress(fraction, desc=desc), lang, units, stall, device)


def load_unique(path, taken):
    """Stacks of one upload (see stack.load), renamed where another upload already took the name; updates taken."""
    out = []
    for s in load(path):
        name = f"{s.name}_{len(taken)}" if s.name in taken else s.name
        taken.add(name)
        out.append(dataclasses.replace(s, name=name))
    return out


# Sample table of tabs with "samples": one row per stack, in upload order. Read-only columns come from the file;
# empty pixel size falls back to the Advanced Settings value. Group and larva are pre-filled from the name.
SAMPLE_COLUMNS = ("name", "layers", "z_start", "z_end", "px_um", "z_um", "objective", "analyse", "group", "larva")
SAMPLE_TYPES = ["str", "number", "number", "number", "number", "number", "str", "bool", "str", "str"]
SAMPLE_STATIC = [0, 1, 6]


def number(value):
    """Positive number from an editable table cell, else None (empty cell)."""
    return float(value) if pd.notna(value) and value != "" and float(value) > 0 else None


def text(value):
    return "" if pd.isna(value) else str(value).strip()


def clamp_z_range(z_start, z_end, total):
    """Clamp 1-based [z_start, z_end] to [1, total] and ensure start <= end."""
    start = max(1, min(int(number(z_start) or 1), total))
    end = max(1, min(int(number(z_end) or total), total))
    return (start, end) if start <= end else (end, start)


def apply_z_range(changed, z_start, z_end, df):
    """Sync the global start/end sliders and update every sample row's z_start / z_end within its layer count."""
    start, end = int(z_start), int(z_end)
    if changed == "start" and start > end:
        end = start
    elif changed == "end" and end < start:
        start = end
    if df is not None and not df.empty:
        df = df.copy()
        for i in range(len(df)):
            total = max(1, int(df.iat[i, 1]))
            s, e = clamp_z_range(start, end, total)
            df.iat[i, 2] = s
            df.iat[i, 3] = e
    return start, end, df


def sample_headers(lang):
    return [t(f"col_{c}", lang) for c in SAMPLE_COLUMNS]


def sample_row(s):
    m = re.fullmatch(APP_CFG["sample_pattern"], s.name)
    rounded = lambda v, n: round(v, n) if v else None
    n_layers = len(s.planes)
    return [s.name, n_layers, 1, n_layers, rounded(s.px_um, 4), rounded(s.z_um, 2), s.objective or "", True,
            m["group"] if m else "", m["larva"] if m else ""]


def read_warnings(s):
    """File-reading warnings for one stack: (image, i18n key, args)."""
    return [(s.name, "hint_missing_layers", {"n": s.missing})] if s.missing else []


def render_notes(lang, notes):
    """Render status lines (name=None) and per-image warnings (name set) as Markdown."""
    if not notes:
        return ""
    def line(name, key, args):
        text = t(key, lang, **args)
        return f"- **{name}**: {text}" if name else text
    return "\n\n".join(line(*n) for n in notes)


def stack_profile(names, analyses):
    """First of these profiles whose analyses (of one tab) all take z-stacks, or None."""
    return next((n for n in names if all(PROFILES[n].ANALYSES[a].stacks for a in analyses)), None)


def stained_cell_type(img):
    """Counting cell type whose stain clearly dominates a single-stain image, else None (config app.stain_*).
    A pixel is clearly stained when its stain channel exceeds both other channels by stain_margin."""
    px = img.astype(np.int16)
    counts = {cell_type: int((px[..., ch] - np.delete(px, ch, axis=2).max(axis=2) > APP_CFG["stain_margin"]).sum())
              for cell_type, ch in COUNT_STAINS.items()}
    (top, n), (_, other) = sorted(counts.items(), key=lambda kv: -kv[1])
    return top if n >= APP_CFG["stain_min_px"] and n >= APP_CFG["stain_dominance"] * other else None


def save_image(img, path):
    """Save a BGR array or PIL image as PNG."""
    if not isinstance(img, Image.Image):
        img = Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    img.save(path)
    return str(path)


def upload_status(n_images, n_unreadable):
    """Status notes after reading uploads."""
    return ([(None, "upload_ready", {"n": n_images})] * bool(n_images)
            + [(None, "upload_unreadable", {"n": n_unreadable})] * bool(n_unreadable))


def inspect_uploads(tab, names):
    """Upload handler: previews (a stack's max projection), the upload status and, on tabs with samples, the sample
    table, file-reading warnings, and a switch to a profile that takes z-stacks when one is uploaded."""
    def inspect(lang, profile, *file_lists, progress=gr.Progress()):
        run_dir, taken, previews, rows, notes, unreadable = new_run_dir(), set(), [], [], [], 0
        uploaded = [f for files in file_lists for f in files or []]
        with make_tracker(progress, lang, len(uploaded), uses_model=False) as tracker:
            for i, f in enumerate(uploaded, 1):
                tracker.image([t("progress_file", lang, i=i, n=len(uploaded), name=Path(f).name)], 1)
                report("stage_read", 0.0)
                stacks = load_unique(f, taken)
                unreadable += not stacks
                for k, s in enumerate(stacks):
                    report("stage_preview", (k + 0.5) / len(stacks), name=s.name)
                    previews.append((save_image(s.planes.max(axis=0), run_dir / f"preview_{len(previews)}.png"),
                                     s.name))
                    rows.append(sample_row(s))
                    notes += read_warnings(s)
                tracker.finish_image()
        status = upload_status(len(previews), unreadable)
        ready = [render_notes(lang, status), status]
        if not tab.get("samples"):
            return [previews, *ready]
        target = stack_profile(names, tab["analyses"])
        max_layers = max((row[1] for row in rows), default=1)
        switch = target and target != profile and max_layers > 1
        notes = notes if rows else []
        table = pd.DataFrame(rows, columns=sample_headers(lang)) if rows else None
        has_stacks = max_layers > 1
        slider_max = max(max_layers, 2)
        return [previews, gr.update(value=table, visible=bool(rows)), render_notes(lang, notes), notes,
                gr.update(visible=has_stacks),
                gr.update(minimum=1, maximum=slider_max, value=1),
                gr.update(minimum=1, maximum=slider_max, value=slider_max),
                gr.update(value=target) if switch else gr.update(), *ready]
    return inspect


def parse_settings(spec, defaults, values):
    """Inverse of build_settings: consume UI values from an iterator into a config dict."""
    overrides, scalars = {}, []
    for key, _, kind in spec:
        if kind == HSV:
            for bound in ("lower", "upper"):
                overrides[f"{key}_{bound}"] = [int(next(values)) for _ in range(3)]
        else:
            scalars.append(key)
    for key in scalars:
        value = next(values)  # None (cleared number box) falls back to the config default
        overrides[key] = None if value is None else type(defaults[key])(value)
    return merge_overrides(defaults, overrides)


def flatten_settings(spec, cfg):
    """Convert one analysis's config dict into UI component values, in build_settings order."""
    values, scalars = [], []
    for key, _, kind in spec:
        if kind == HSV:
            for bound in ("lower", "upper"):
                values.extend(min(int(v), mx) for v, mx in zip(cfg[f"{key}_{bound}"], HSV_MAX))
        else:
            scalars.append(key)
    values.extend(cfg[key] for key in scalars)
    return values


class Batch:
    """Collects the outputs of one analysis run."""

    def __init__(self, lang, profile, settings, preset=DEFAULT_PRESET, run_dir=None):
        self.lang = lang
        self.profile = profile
        self.settings = settings
        self.preset = None if preset == DEFAULT_PRESET else preset
        self.dir = Path(run_dir) if run_dir is not None else new_run_dir()
        self.gallery, self.crops, self.summary, self.details, self.warnings = [], [], [], [], []

    def t(self, key, **kwargs):
        return t(key, self.lang, **kwargs)

    def begin(self, src, name, sample=None, image_info=None):
        """Start a new input image: uploaded file src, unique name (result file names derive from it), sample
        columns for every row (group, larva) and image_info columns for its summary row only."""
        self.filename, self.stem = Path(src).name, name
        self.sample = {**({"series": name} if name != Path(src).stem else {}), **(sample or {})}
        self.image_info = image_info or {}
        self.row = {}

    def end(self):
        if self.row:
            self.summary.append({"profile": self.profile, "filename": self.filename, **self.sample,
                                 **self.image_info, **self.row})

    def save(self, img, suffix, caption, gallery=None):
        """Save a result image, show it in a gallery and return its file name for the CSV."""
        path = save_image(img, self.dir / f"{self.stem}_{suffix}.png")
        (self.gallery if gallery is None else gallery).append((path, caption))
        return Path(path).name

    def add(self, r):
        """Record one analysis result (see profiles.base.result) for the current file."""
        names = {suffix: self.save(img, suffix, self.t(caption, name=self.stem, **args))
                 for suffix, caption, img, args in r["images"]}
        crops = r["crops"] or [None] * len(r["cells"])
        for i, (cell, crop) in enumerate(zip(r["cells"], crops)):
            if i % 20 == 0:
                report("stage_save_cells", i=i + 1, n=len(r["cells"]))
            row = {"profile": self.profile, "filename": self.filename, **self.sample, "result_image": names[cell["image"]]}
            row.update({k: v for k, v in cell.items() if k != "image"})
            if crop is not None:
                n_nuc = cell.get("n_nuclei", 1)
                cap = (self.t("cap_cell_multi", name=self.stem, id=cell["cell_id"], n=n_nuc)
                       if n_nuc > 1 else self.t("cap_cell", name=self.stem, id=cell["cell_id"]))
                row["crop_image"] = self.save(crop, f"cell_{cell['cell_id']}", cap, gallery=self.crops)
            self.details.append(row)
        self.row.update(r["summary"])
        self.warn(r["warning"], **r["warning_args"])

    def warn(self, key, **kwargs):
        if key:
            self.warnings.append(f"**{self.filename}**: {self.t(key, **kwargs)}")

    def save_outputs(self, prefix, plots=None):
        """Write CSVs, settings JSON and the ZIP; return JSON-serializable output references for manifest.json.
        plots: {per-cell metric: axis label} to draw as SuperPlots, with a per-larva CSV (needs group and larva)."""
        report("stage_tables")
        cells = pd.DataFrame(self.details)
        tables = {"summary": pd.DataFrame(self.summary).round(4), "cells": cells.round(4)}
        plots = {m: label for m, label in (plots or {}).items() if m in cells and "larva" in cells}
        if plots:
            report("stage_plots")
            tables["larvae"] = larva_table(cells, plots).round(4)
            for metric, label in plots.items():
                path = superplot(cells, metric, label, self.dir / f"{prefix}_superplot_{metric}.png")
                self.gallery.append((path, self.t("cap_superplot", what=self.t(f"col_{metric}"))))
        csvs, table_paths = [], {}
        for name, df in tables.items():
            if not df.empty:
                path = self.dir / f"{prefix}_{name}.csv"
                df.to_csv(path, index=False, encoding="utf-8-sig")  # BOM so Excel reads non-ASCII names
                csvs.append(str(path))
                table_paths[name] = str(path)
        files = [p for p, _ in self.gallery + self.crops] + csvs
        zip_path = None
        if files:
            report("stage_zip", n=len(files), slow_ok=120)
            settings_path = self.dir / f"{prefix}_settings.json"
            settings_meta = {"profile": self.profile, "device": device_name() or "CPU", "settings": self.settings}
            if self.preset:
                settings_meta["preset"] = self.preset
            settings_path.write_text(json.dumps(settings_meta, indent=2, ensure_ascii=False), encoding="utf-8")
            zip_path = str(self.dir / f"{prefix}_results.zip")
            with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zf:
                for p in files + [str(settings_path)]:
                    zf.write(p, Path(p).name)
        return {
            "warnings": "\n".join([self.t("warnings")] + [f"- {w}" for w in self.warnings]) if self.warnings else "",
            "gallery": [[p, cap] for p, cap in self.gallery],
            "crops": [[p, cap] for p, cap in self.crops],
            "summary_csv": table_paths.get("summary"),
            "details_csv": table_paths.get("cells"),
            "csv": csvs,
            "zip": zip_path,
        }

    def outputs(self, prefix, plots=None):
        """Convenience wrapper returning localized DataFrames alongside saved artifacts."""
        saved = self.save_outputs(prefix, plots)
        def _read_loc(path):
            if not path or not Path(path).exists():
                return pd.DataFrame()
            return localize_columns(pd.read_csv(path), self.lang)
        return {
            "warnings": saved["warnings"],
            "gallery": [(p, cap) for p, cap in saved["gallery"]],
            "crops": [(p, cap) for p, cap in saved["crops"]],
            "summary": _read_loc(saved["summary_csv"]),
            "details": _read_loc(saved["details_csv"]),
            "csv": saved["csv"] or None,
            "zip": saved["zip"],
        }


# "uploads": (label i18n key, cell type) per upload box. A box with a cell type takes single-stain images
# whose cells are all of that type (passed to "count" as cell_types); None = any image, every analysis.
# "samples": the tab takes z-stacks (.lif, zipped LAS X exports) too, with a sample table (see SAMPLE_COLUMNS).
# "plots": per-cell metrics drawn as SuperPlots by group and larva, with their axis labels (English, for papers).
UPLOAD_ANY = (("upload", None),)
TABS = [
    {"label": "tab_count", "button": "btn_count", "analyses": ["count"], "prefix": "counting", "columns": 2,
     "uploads": (("upload_neutrophil", "neutrophil"), ("upload_macrophage", "macrophage")),
     "outputs": ["warnings", "gallery", "summary", "details", "csv", "zip"]},
    {"label": "tab_boundary", "button": "btn_boundary", "analyses": ["boundary"], "prefix": "boundary", "columns": 2,
     "outputs": ["warnings", "gallery", "zip"]},
    {"label": "tab_cell", "button": "btn_cell", "analyses": ["cell"], "prefix": "cell_ratio", "columns": 2,
     "uploads": (("upload_stacks", None),), "samples": True,
     "plots": {"nc_ratio": "N/C ratio", "nuclear_area_um2": "Nuclear area (µm²)"},
     "outputs": ["warnings", "gallery", "crops", "summary", "details", "csv", "zip"]},
    {"label": "tab_combined", "button": "btn_combined", "analyses": ["boundary", "count"], "prefix": "combined",
     "columns": 3, "outputs": ["warnings", "gallery", "summary", "details", "csv", "zip"]},
]


def _make_bg_tracker(show, lang, units, uses_model):
    """Tracker whose progress callback writes directly into JobManager instead of a WebSocket Progress bar."""
    gpu = device_name()
    device = "" if not uses_model else t("device_gpu", lang, name=gpu) if gpu else t("device_cpu", lang)
    stall = APP_CFG["stall_warning_cpu_s"] if uses_model and not gpu else APP_CFG["stall_warning_s"]
    return Tracker(show, lang, units, stall, device)


def _execute_tab_run(tab, names, lang, profile, samples, cfgs, preset, run_dir, jobs, is_cancelled, on_progress):
    """Run one tab's analysis inside the background worker, checking cancellation between files/stacks."""
    batch = Batch(lang, profile, cfgs, preset=preset, run_dir=run_dir)
    analyses = PROFILES[profile].ANALYSES
    default_px = next((c["um_conversion"] for c in cfgs.values() if "um_conversion" in c), None)
    taken = set()

    def selected_layers(row):
        total = max(1, int(row["layers"]))
        s, e = clamp_z_range(row["z_start"], row["z_end"], total)
        return e - s + 1

    units = sum(selected_layers(row) for row in samples.values() if row["analyse"]) or max(len(jobs), 1)
    with _make_bg_tracker(on_progress, lang, units, uses_model="cell" in tab["analyses"]) as tracker:
        for file_number, (f, cell_type) in enumerate(jobs, 1):
            if is_cancelled():
                raise JobCancelled()
            file_label = batch.t("progress_file", i=file_number, n=len(jobs), name=Path(f).name)
            tracker.image([file_label], 0)
            report("stage_read")
            stacks = load_unique(f, taken)
            if not stacks:
                batch.begin(f, Path(f).stem)
                batch.warn("warn_read_failed")
            for s in stacks:
                if is_cancelled():
                    raise JobCancelled()
                sample = (samples.get(s.name) or dict(zip(SAMPLE_COLUMNS, sample_row(s)))) \
                    if tab.get("samples") else None
                if sample is None:
                    batch.begin(f, s.name)
                elif not sample["analyse"]:
                    continue
                else:  # table values replace the file's; empty pixel size = Advanced Settings value
                    z_start, z_end = clamp_z_range(sample["z_start"], sample["z_end"], len(s.planes))
                    s = dataclasses.replace(s, planes=s.planes[z_start - 1 : z_end], z_offset=z_start - 1,
                                            px_um=number(sample["px_um"]) or default_px,
                                            z_um=number(sample["z_um"]))
                    batch.begin(f, s.name, {k: text(sample[k]) for k in ("group", "larva")},
                                {"layers": len(s.planes), "px_um": s.px_um, "z_um": s.z_um})
                series = [s.name] if s.name != Path(f).stem else []
                tracker.image([file_label] + series, len(s.planes) if tab.get("samples") else 1 / len(stacks))
                if len(s.planes) > 1 and not all(analyses[a].stacks for a in tab["analyses"]):
                    batch.warn("warn_stack_needs_profile",
                               profile=t(f"profile_{stack_profile(names, tab['analyses'])}", lang))
                    tracker.finish_image()
                    continue
                kwargs = {}
                if cell_type:
                    detected = stained_cell_type(s.planes[0])
                    if detected and detected != cell_type:  # put in the other box: count what it shows
                        batch.warn(f"warn_upload_is_{detected}")
                        cell_type = detected
                    kwargs = {"cell_types": (cell_type,)}
                try:
                    for position, a in enumerate(tab["analyses"]):
                        if is_cancelled():
                            raise JobCancelled()
                        cfg = cfgs[a] if not s.px_um or "um_conversion" not in cfgs[a] else \
                            {**cfgs[a], "um_conversion": s.px_um}
                        report(f"stage_run_{a}", position / len(tab["analyses"]))
                        r = analyses[a].run(s if analyses[a].stacks else s.planes[0], cfg, **kwargs)
                        report("stage_save_results")
                        batch.add(r)
                except JobCancelled:
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()
                    raise
                except ModelUnavailable as e:
                    log.exception("Model unavailable")
                    batch.warn(e.args[0])
                except torch.cuda.OutOfMemoryError:
                    log.exception("GPU out of memory at: %s", tracker.location("en"))
                    batch.warn("warn_gpu_memory", where=tracker.location())
                    torch.cuda.empty_cache()
                except Exception:
                    log.exception("Analysis failed at: %s", tracker.location("en"))
                    batch.warn("warn_unexpected_error_at", where=tracker.location())
                batch.end()
                tracker.finish_image()
        if is_cancelled():
            raise JobCancelled()
        tracker.image([], 0)
        return batch.save_outputs(tab["prefix"], tab.get("plots"))


def _temp_badge(temp_c, warn_c, hot_c, lang):
    """Render a color-coded temperature pill (green / amber / red)."""
    lvl = temp_level(temp_c, warn_c, hot_c)
    if lvl == "na":
        return ""
    palette = {
        "ok": ("#15803d", "#dcfce7", "#86efac"),
        "warn": ("#b45309", "#fef3c7", "#fcd34d"),
        "hot": ("#b91c1c", "#fee2e2", "#fca5a5"),
    }
    fg, bg, bd = palette[lvl]
    hot_tag = f" · {html_lib.escape(t('hw_temp_hot', lang))}" if lvl == "hot" else ""
    return (
        f'<span style="display:inline-flex;align-items:center;padding:1px 7px;border-radius:999px;'
        f'font-weight:600;color:{fg};background:{bg};border:1px solid {bd};">'
        f'{temp_c:.0f}°C{hot_tag}</span>'
    )


def render_hardware_bar(lang, snapshot=None):
    """Render a compact single-line GPU/CPU/RAM status bar for the server."""
    if not HW_CFG.enabled:
        return ""
    snap = snapshot if snapshot is not None else HW_MONITOR.snapshot()
    if not snap.gpus and snap.cpu is None:
        return ""

    pills = []
    pill_style = (
        "display:inline-flex;align-items:center;gap:6px;padding:3px 9px;"
        "border-radius:6px;background:var(--background-fill-primary,#ffffff);"
        "border:1px solid var(--border-color-primary,#e2e8f0);"
        "color:var(--body-text-color,#1e293b);"
    )
    strong_style = "color:var(--body-text-color,#0f172a);font-weight:600;"

    if snap.gpus:
        for g in snap.gpus:
            short_name = g.name.removeprefix("NVIDIA ").strip() or f"GPU {g.index}"
            parts = [f'<span style="{strong_style}">{html_lib.escape(short_name)}</span>']
            t_badge = _temp_badge(g.temp_c, HW_CFG.gpu_temp_warn_c, HW_CFG.gpu_temp_hot_c, lang)
            if t_badge:
                parts.append(t_badge)
            if g.util_pct is not None:
                parts.append(f"Util {g.util_pct:.0f}%")
            if g.vram_used_gb is not None and g.vram_total_gb is not None:
                parts.append(f"VRAM {g.vram_used_gb:.1f}/{g.vram_total_gb:.0f} GB")
            if g.power_w is not None:
                pwr = f"{g.power_w:.0f}/{g.power_limit_w:.0f} W" if g.power_limit_w else f"{g.power_w:.0f} W"
                parts.append(pwr)
            pills.append(f'<span style="{pill_style}">{" · ".join(parts)}</span>')
    else:
        pills.append(
            f'<span style="{pill_style}color:var(--body-text-color-subdued,#64748b);">'
            f'{html_lib.escape(t("hw_no_gpu", lang))}</span>'
        )

    if snap.cpu is not None:
        cpu_parts = [f'<span style="{strong_style}">CPU</span> {snap.cpu.util_pct:.0f}%']
        ct_badge = _temp_badge(snap.cpu.temp_c, HW_CFG.cpu_temp_warn_c, HW_CFG.cpu_temp_hot_c, lang)
        if ct_badge:
            cpu_parts.append(ct_badge)
        pills.append(f'<span style="{pill_style}">{" · ".join(cpu_parts)}</span>')
        pills.append(
            f'<span style="{pill_style}"><span style="{strong_style}">RAM</span> '
            f'{snap.cpu.ram_used_gb:.1f}/{snap.cpu.ram_total_gb:.0f} GB '
            f'({snap.cpu.ram_pct:.0f}%)</span>'
        )

    label = html_lib.escape(t("hw_monitor_title", lang))
    return (
        f'<div style="display:flex;flex-wrap:wrap;align-items:center;gap:8px;padding:6px 10px;'
        f'background:var(--background-fill-secondary,#f8fafc);'
        f'border:1px solid var(--border-color-primary,#e2e8f0);border-radius:8px;font-size:12.5px;'
        f'line-height:1.4;color:var(--body-text-color-subdued,#475569);margin-bottom:4px;">'
        f'<span style="{strong_style}">{label}</span>'
        f'{"".join(pills)}</div>'
    )


def render_job_banner(status_dict, lang):
    """Render a compact HTML progress/status bar for a background job."""
    if not status_dict:
        return ""
    st = status_dict.get("status", "")
    rid = status_dict.get("run_id", "")
    pct = int(round(float(status_dict.get("fraction", 0.0)) * 100))
    detail = status_dict.get("message") or ""
    if st == "queued":
        headline = t("job_status_queued", lang, pos=max(1, int(status_dict.get("queue_pos", 1))), id=rid)
        accent, bg = "#2563eb", "#eff6ff"
    elif st == "running":
        headline = t("job_status_running", lang, pct=pct, id=rid)
        accent, bg = "#2563eb", "#eff6ff"
    elif st == "cancelling":
        headline = t("job_status_cancelling", lang, id=rid)
        accent, bg = "#d97706", "#fffbeb"
    elif st == "done":
        headline = t("job_status_done", lang, time=status_dict.get("created_iso", ""),
                     n=status_dict.get("n_files", 0), id=rid)
        accent, bg = "#16a34a", "#f0fdf4"
        pct = 100
    elif st == "cancelled":
        headline = t("job_status_cancelled", lang, id=rid)
        accent, bg = "#64748b", "#f8fafc"
    elif st == "interrupted":
        headline = t("job_status_interrupted", lang, id=rid)
        accent, bg = "#d97706", "#fffbeb"
    else:
        headline = t("job_status_failed", lang, error=status_dict.get("error") or "unknown", id=rid)
        accent, bg = "#dc2626", "#fef2f2"

    bar = ""
    if st in ("queued", "running", "cancelling"):
        bar = (
            f'<div style="height:8px;background:#e2e8f0;border-radius:999px;overflow:hidden;margin-top:8px;">'
            f'<div style="width:{max(pct, 2)}%;height:100%;background:{accent};transition:width .35s ease;"></div>'
            f'</div>'
        )
    sub = (
        f'<div style="font-size:12.5px;color:#475569;margin-top:4px;word-break:break-word;">{html_lib.escape(detail)}</div>'
        if detail and st in ("running", "cancelling") else ""
    )
    return (
        f'<div style="border:1px solid {accent}33;border-left:4px solid {accent};background:{bg};'
        f'border-radius:8px;padding:10px 14px;font-size:13.5px;color:#0f172a;">'
        f'<div style="font-weight:600;">{html_lib.escape(headline)}</div>{sub}{bar}</div>'
    )


def render_loading_banner(run_id, lang):
    """Render an immediate loading indicator banner while fetching a saved run over slow networks."""
    headline = t("job_loading", lang, id=run_id)
    return (
        '<div style="border:1px solid #2563eb33;border-left:4px solid #2563eb;background:#eff6ff;'
        'border-radius:8px;padding:10px 14px;font-size:13.5px;color:#0f172a;">'
        f'<div style="font-weight:600;">⏳ {html_lib.escape(headline)}</div>'
        '<div style="height:6px;background:#dbeafe;border-radius:999px;overflow:hidden;margin-top:8px;">'
        '<div class="nhri-loading-bar" style="width:40%;height:100%;background:#2563eb;border-radius:999px;"></div>'
        '</div></div>'
    )


def _summarize_run_files(st):
    """Short human-readable hint of groups/filenames for a run dropdown label."""
    meta_label = (st.get("metadata") or {}).get("label")
    if meta_label:
        return str(meta_label)
    names = st.get("file_names") or []
    if not names:
        return ""
    # Extract distinct leading group tokens (e.g. Ctrl-1.lif -> Ctrl) when available
    groups = []
    for n in names:
        stem = Path(n).stem
        grp = stem.split("-")[0].split("_")[0]
        if grp and grp not in groups:
            groups.append(grp)
    if len(groups) >= 2:
        shown = ", ".join(groups[:4])
        return f"{shown}…" if len(groups) > 4 or st.get("n_files", 0) > len(names) else shown
    first = Path(names[0]).name
    return f"{first}…" if st.get("n_files", 0) > 1 else first


def recent_run_choices(browser_runs, tab_prefix, lang, extra_id=None):
    """Build dropdown choices for all recent server runs in one tab (shared across PCs)."""
    statuses = JOB_MANAGER.list_recent(tab_prefix=tab_prefix)
    if extra_id and not any(st["run_id"] == extra_id for st in statuses):
        extra = JOB_MANAGER.get_status(extra_id)
        if extra and extra.get("tab") == tab_prefix:
            statuses.insert(0, extra)
    choices = []
    for st in statuses:
        rid = st["run_id"]
        state_lbl = t(f"job_state_{st.get('status', 'failed')}", lang)
        when = (st.get("created_iso") or "")[5:16]  # MM-DD HH:MM
        n_files = st.get("n_files", 0)
        hint = _summarize_run_files(st)
        hint_part = f" ({hint})" if hint else ""
        label = f"{when} · {n_files} 檔{hint_part} · {state_lbl} [{rid}]" if lang == "zh" else \
            f"{when} · {n_files} file(s){hint_part} · {state_lbl} [{rid}]"
        choices.append((label, rid))
    return choices


def record_browser_run(browser_runs, tab_prefix, run_id):
    """Prepend run_id to this browser's per-tab history, capped at max_browser_history."""
    updated = {k: list(v) for k, v in (browser_runs or {}).items() if isinstance(v, list)}
    hist = [rid for rid in updated.get(tab_prefix, []) if rid != run_id]
    hist.insert(0, run_id)
    updated[tab_prefix] = hist[: JOB_CFG.max_browser_history]
    return updated


# ---------------------------------------------------------------------------
# Build UI
# ---------------------------------------------------------------------------
# Gradio draws gallery tiles as squares as wide as a column, so a single wide image overflows a
# short gallery and only its top shows. In .fit-gallery each row is the gallery's full height
# and object_fit="contain" scales the whole image into it. On phones, .stack-on-phone galleries show
# one column-wide square per row instead, since several images side by side would be tiny.
CSS = """
.fit-gallery .grid-container { height: 100%; grid-template-rows: none !important; grid-auto-rows: 100% !important; }
.fit-gallery .thumbnail-item { aspect-ratio: auto !important; }
@keyframes nhri-indeterminate {
  0% { transform: translateX(-100%); }
  100% { transform: translateX(350%); }
}
.nhri-loading-bar { animation: nhri-indeterminate 1.2s ease-in-out infinite; }
@media (max-width: 640px) {
  .stack-on-phone .grid-container { height: auto; grid-template-columns: 1fr !important; grid-auto-rows: auto !important; }
  .stack-on-phone .thumbnail-item { aspect-ratio: 1 !important; }
}
"""


def stale_page_head():
    """Script that shows a "please refresh" notice on a page left open from an earlier server run, whose event
    numbers may no longer match this server's. It never reloads by itself, so nothing is cleared unasked."""
    message = "\n".join(t("stale_page", lang) for _, lang in LANGUAGES)
    button = " / ".join(t("stale_page_button", lang) for _, lang in LANGUAGES)
    return """<script>
(() => {
  let first;
  const notify = () => {
    if (document.getElementById('stale-page')) return;
    const bar = document.createElement('div');
    bar.id = 'stale-page';
    bar.setAttribute('role', 'alert');
    bar.style.cssText = 'position:fixed;top:0;left:0;right:0;z-index:100000;padding:12px 16px;background:#fff3cd;' +
      'color:#4d3800;border-bottom:2px solid #e0a800;text-align:center;font:15px/1.5 sans-serif';
    const text = document.createElement('div');
    text.style.whiteSpace = 'pre-line';
    text.textContent = %s;
    const reload = document.createElement('button');
    reload.textContent = %s;
    reload.style.cssText = 'margin-top:6px;padding:4px 14px;border:1px solid #8a6d00;border-radius:6px;' +
      'background:#fff;color:#4d3800;cursor:pointer';
    reload.onclick = () => location.reload();
    bar.append(text, reload);
    document.body.appendChild(bar);
  };
  const check = async () => {
    try {
      const id = (await (await fetch('config', {cache: 'no-store'})).json()).app_id;
      if (first === undefined) first = id;
      else if (id !== first) notify();
    } catch (e) {}  // server not reachable: try again later
  };
  check();
  setInterval(check, 5000);
})();
</script>""" % (json.dumps(message), json.dumps(button))


class Translatable:
    """Creates components with text in the current language and remembers them for relabelling."""

    def __init__(self, lang):
        self.lang = lang
        self.entries = []  # (component, lang -> update kwargs)

    def __call__(self, cls, key, prop="label", fmt=None, **kwargs):
        fmt = fmt or {}
        return self.add(cls, lambda lang: {prop: t(key, lang, **fmt)}, **kwargs)

    def add(self, cls, text, **kwargs):
        component = cls(**text(self.lang), **kwargs)
        self.entries.append((component, text))
        return component

    @property
    def components(self):
        return [c for c, _ in self.entries]

    def relabel(self, lang):
        return [gr.update(**text(lang)) for _, text in self.entries]


def build_settings(tr, spec, defaults):
    """Advanced-settings inputs for one analysis, in the order parse_settings reads them."""
    inputs, scalars = [], []
    for key, label, kind in spec:
        if kind == HSV:
            tr(gr.Markdown, label, prop="value")
            for bound in ("lower", "upper"):
                with gr.Row():
                    for ch, mx, v in zip("HSV", HSV_MAX, defaults[f"{key}_{bound}"]):
                        inputs.append(tr(gr.Slider, f"hsv_{bound}", fmt={"ch": ch},
                                         minimum=0, maximum=mx, value=min(v, mx), step=1))
        else:
            scalars.append((key, label, kind))
    with gr.Row():
        for key, label, kind in scalars:
            # Own column per control: Gradio packs adjacent inputs into one block that squeezes instead of wrapping
            with gr.Column(min_width=220):
                if kind is None:
                    inputs.append(tr(gr.Number, label, value=defaults[key]))
                elif kind == BOOL:
                    inputs.append(tr(gr.Checkbox, label, value=defaults[key]))
                else:
                    inputs.append(tr(gr.Slider, label, minimum=kind[0], maximum=kind[1], step=kind[2], value=defaults[key]))
    return inputs


def describe(lang, profile):
    return t(f"profile_desc_{profile or DEFAULT_PROFILE}", lang)


def preset_choices(scope, lang):
    return [(t("preset_default", lang), DEFAULT_PRESET)] + [(n, n) for n in PRESETS.list_names(scope)]


def build_preset_bar(tr, scope):
    """Preset selector, save and delete controls at the top of an Advanced Settings panel."""
    with gr.Row():
        dropdown = tr.add(
            gr.Dropdown,
            lambda l, sc=scope: {"label": t("preset", l), "choices": preset_choices(sc, l)},
            value=DEFAULT_PRESET, scale=2, min_width=180,
        )
        name_box = tr(gr.Textbox, "preset_name", scale=2, min_width=160)
        save_btn = tr(gr.Button, "preset_save", prop="value", scale=0, min_width=80)
        delete_btn = tr(gr.Button, "preset_delete", prop="value", variant="stop", scale=0, min_width=80)
    return dropdown, name_box, save_btn, delete_btn


def wire_preset_bar(controls, lang, scope, analyses, profile_name, panel_settings):
    """Bind select / save / delete handlers for one (tab, profile) preset bar."""
    dropdown, name_box, save_btn, delete_btn = controls

    def values_for(selected):
        saved = PRESETS.get(scope, selected) or {}
        flat = []
        for a in analyses:
            cfg = merge_overrides(profile_config(profile_name, a), saved.get(a))
            flat.extend(flatten_settings(PROFILES[profile_name].ANALYSES[a].settings, cfg))
        return flat

    def on_select(selected):
        label = "" if selected == DEFAULT_PRESET else selected
        return [label, *values_for(selected)]

    def on_save(cur_lang, raw_name, *vals):
        clean = (raw_name or "").strip()
        if not clean or clean == DEFAULT_PRESET:
            gr.Warning(t("preset_name_required", cur_lang))
            return gr.update(), gr.update()
        it = iter(vals)
        parsed = {a: parse_settings(PROFILES[profile_name].ANALYSES[a].settings, profile_config(profile_name, a), it)
                  for a in analyses}
        saved_name = PRESETS.save(scope, clean, parsed)
        gr.Info(t("preset_saved", cur_lang, name=saved_name))
        return gr.update(choices=preset_choices(scope, cur_lang), value=saved_name), saved_name

    def on_delete(cur_lang, selected):
        if not selected or selected == DEFAULT_PRESET:
            gr.Warning(t("preset_cannot_delete_default", cur_lang))
            return [gr.update(), gr.update()] + [gr.update()] * len(panel_settings)
        PRESETS.delete(scope, selected)
        gr.Info(t("preset_deleted", cur_lang, name=selected))
        return [gr.update(choices=preset_choices(scope, cur_lang), value=DEFAULT_PRESET),
                "", *values_for(DEFAULT_PRESET)]

    dropdown.input(on_select, inputs=[dropdown], outputs=[name_box, *panel_settings])
    save_btn.click(on_save, inputs=[lang, name_box, *panel_settings], outputs=[dropdown, name_box])
    delete_btn.click(on_delete, inputs=[lang, dropdown], outputs=[dropdown, name_box, *panel_settings])


def build_tab(app, tr, lang, browser_runs, tab):
    names = offered(tab["analyses"])
    uploads = tab.get("uploads", UPLOAD_ANY)
    prefix = tab["prefix"]
    output_keys = tab["outputs"]

    with tr(gr.Tab, tab["label"]):
        with gr.Row(visible=len(names) > 1):  # method selector only where there is a choice
            profile = tr.add(gr.Dropdown, lambda lang: {"label": t("profile", lang),
                                                        "choices": [(t(f"profile_{n}", lang), n) for n in names]},
                             value=DEFAULT_PROFILE, scale=0, min_width=260)
            with gr.Column(min_width=320):  # wraps below the selector on phones
                description = gr.Markdown(describe(tr.lang, DEFAULT_PROFILE))
        with gr.Row():
            with gr.Column(scale=4):
                with gr.Row():
                    file_types = PLAIN_TYPES + (STACK_TYPES if tab.get("samples") else [])
                    files = [tr(gr.File, label, file_count="multiple", file_types=file_types, min_width=240)
                             for label, _ in uploads]
                preview = tr(gr.Gallery, "preview", columns=4, height=150, object_fit="contain",
                             elem_classes="fit-gallery", interactive=False)
            button = tr(gr.Button, tab["button"], prop="value", variant="primary", scale=0)
        status = [gr.Markdown(""), gr.State([])]  # upload status line and its notes, kept for re-rendering
        samples, z_controls = [], []
        if tab.get("samples"):
            with gr.Row(visible=False) as z_row:
                z_start = tr(gr.Slider, "z_start_range", minimum=1, maximum=2, value=1, step=1)
                z_end = tr(gr.Slider, "z_end_range", minimum=1, maximum=2, value=2, step=1)
            z_controls = [z_row, z_start, z_end]
            samples = [tr(gr.Dataframe, "samples", headers=sample_headers(tr.lang), datatype=SAMPLE_TYPES,
                          static_columns=SAMPLE_STATIC, interactive=True, visible=False, column_count=len(SAMPLE_COLUMNS)),
                       gr.Markdown(""), gr.State([])]  # table, notes, notes kept for re-rendering
            z_start.input(lambda s, e, df: apply_z_range("start", s, e, df),
                          inputs=[z_start, z_end, samples[0]], outputs=[z_start, z_end, samples[0]])
            z_end.input(lambda s, e, df: apply_z_range("end", s, e, df),
                        inputs=[z_start, z_end, samples[0]], outputs=[z_start, z_end, samples[0]])
        for box in files:
            # Progress covers the preview only: on the sample table, hidden until now, it could stay on screen
            box.change(inspect_uploads(tab, names), inputs=[lang, profile, *files],
                       outputs=[preview, *(samples + z_controls + [profile] if samples else []), *status],
                       show_progress_on=[preview])

        panels, preset_dds, settings = {}, [], []
        with tr(gr.Accordion, "advanced", open=False):
            for name in names:
                with gr.Column(visible=name == DEFAULT_PROFILE) as panels[name]:
                    scope = f"{prefix}:{name}"
                    preset_controls = build_preset_bar(tr, scope)
                    panel_settings = []
                    for a in tab["analyses"]:
                        if len(tab["analyses"]) > 1:
                            tr(gr.Markdown, f"section_{a}", prop="value")
                        panel_settings += build_settings(tr, PROFILES[name].ANALYSES[a].settings, profile_config(name, a))
                    wire_preset_bar(preset_controls, lang, scope, tab["analyses"], name, panel_settings)
                    preset_dds.append(preset_controls[0])
                    settings += panel_settings

        # Background job status bar, cancel button, and server-shared recent runs selector
        with gr.Row(equal_height=True):
            job_banner = gr.HTML(value="", visible=False, scale=5)
            cancel_btn = tr(gr.Button, "job_cancel", prop="value", variant="stop", scale=0, min_width=110, visible=False)
        with gr.Row(equal_height=True):
            recent_dd = tr.add(gr.Dropdown, lambda l: {"label": t("job_recent", l)},
                               choices=[], value=None, visible=False, interactive=True, scale=5)
            refresh_recent_btn = tr(gr.Button, "job_refresh", prop="value", variant="secondary",
                                    scale=0, min_width=110, visible=False)
        active_run = gr.State(None)
        loaded_run = gr.State(None)
        poll_timer = gr.Timer(value=JOB_CFG.poll_interval_s, active=False)

        outputs = {
            "warnings": gr.Markdown(""),
            "gallery": tr(gr.Gallery, "results", columns=tab["columns"], height=600,
                          object_fit="contain", elem_classes=["fit-gallery", "stack-on-phone"], interactive=False),
        }
        if "crops" in output_keys:
            outputs["crops"] = tr(gr.Gallery, "crops", columns=6, object_fit="contain", interactive=False)
        if "summary" in output_keys:
            outputs["summary"] = tr(gr.Dataframe, "summary_table")
            outputs["details"] = tr(gr.Dataframe, "details_table")
        with gr.Row():
            if "csv" in output_keys:
                outputs["csv"] = tr(gr.File, "csv", file_count="multiple")
            outputs["zip"] = tr(gr.File, "zip")
        output_components = [outputs[k] for k in output_keys]

        def _render_state(run_id, cur_lang, cur_loaded, cur_browser, force_load=False):
            """Sync banner, cancel button, timer, recent list, and result outputs for one run_id."""
            choices = recent_run_choices(cur_browser, prefix, cur_lang, extra_id=run_id)
            has_recent = bool(choices)
            dd_update = gr.update(choices=choices, value=run_id if any(v == run_id for _, v in choices) else None,
                                  visible=has_recent, interactive=True)
            ref_update = gr.update(visible=has_recent, interactive=True)
            no_change = [gr.update()] * len(output_components)
            st = JOB_MANAGER.get_status(run_id)
            if not st:
                return [
                    gr.update(value="", visible=False),
                    gr.update(visible=False),
                    gr.Timer(active=False),
                    dd_update,
                    ref_update,
                    cur_loaded,
                    *no_change,
                ]
            status_str = st.get("status", "")
            is_active = status_str in ACTIVE_STATUSES
            banner = gr.update(value=render_job_banner(st, cur_lang), visible=True)
            cancel_upd = gr.update(visible=status_str in ("queued", "running"))
            timer_upd = gr.Timer(active=is_active)

            if status_str == "done" and (force_load or cur_loaded != run_id):
                loaded = JOB_MANAGER.load_outputs(run_id, cur_lang, localize_columns)
                if loaded is not None:
                    return [
                        banner, cancel_upd, timer_upd, dd_update, ref_update, run_id,
                        *[loaded[k] for k in output_keys],
                    ]
            return [banner, cancel_upd, timer_upd, dd_update, ref_update, cur_loaded, *no_change]

        def on_submit(cur_lang, cur_profile, cur_browser, *inputs):
            jobs = [(f, cell_type) for (_, cell_type), flist in zip(uploads, inputs) for f in flist or []]
            if not jobs:
                gr.Warning(t("job_no_files", cur_lang))
                return [
                    cur_browser, gr.update(), gr.update(),
                    gr.update(), gr.update(), gr.Timer(active=False), gr.update(), gr.update(),
                ]
            values = iter(inputs[len(uploads):])
            table = next(values) if tab.get("samples") else None
            samples_map = {} if table is None else \
                {row[0]: dict(zip(SAMPLE_COLUMNS, row)) for row in table.itertuples(index=False)}
            selected_presets = {name: next(values) for name in names}
            cfgs = {name: {a: parse_settings(PROFILES[name].ANALYSES[a].settings, profile_config(name, a), values)
                           for a in tab["analyses"]}
                    for name in names}[cur_profile]
            preset_name = selected_presets[cur_profile]

            def worker(run_dir, staged_jobs, is_cancelled, on_progress):
                return _execute_tab_run(
                    tab, names, cur_lang, cur_profile, samples_map, cfgs, preset_name,
                    run_dir, staged_jobs, is_cancelled, on_progress,
                )

            try:
                run_id = JOB_MANAGER.submit(prefix, cur_profile, jobs, worker, metadata={"preset": preset_name})
            except OSError as exc:
                log.exception("Failed to submit job for tab=%s", prefix)
                gr.Warning(t("job_submit_failed", cur_lang, error=str(exc)))
                return [
                    cur_browser, gr.update(), gr.update(),
                    gr.update(), gr.update(), gr.Timer(active=False), gr.update(), gr.update(),
                ]
            new_browser = record_browser_run(cur_browser, prefix, run_id)
            st = JOB_MANAGER.get_status(run_id)
            choices = recent_run_choices(new_browser, prefix, cur_lang, extra_id=run_id)
            return [
                new_browser,
                run_id,
                None,
                gr.update(value=render_job_banner(st, cur_lang), visible=True),
                gr.update(visible=True),
                gr.Timer(active=True),
                gr.update(choices=choices, value=run_id, visible=bool(choices), interactive=True),
                gr.update(visible=bool(choices), interactive=True),
            ]

        def on_poll(run_id, cur_lang, cur_loaded, cur_browser):
            return _render_state(run_id, cur_lang, cur_loaded, cur_browser, force_load=False)

        def on_cancel(run_id, cur_lang, cur_loaded, cur_browser):
            if run_id:
                JOB_MANAGER.cancel(run_id)
            return _render_state(run_id, cur_lang, cur_loaded, cur_browser, force_load=False)

        def _loading_frame(target_id, cur_lang, cur_loaded):
            return [
                target_id,
                gr.update(value=render_loading_banner(target_id, cur_lang), visible=True),
                gr.update(visible=False),
                gr.Timer(active=False),
                gr.update(interactive=False),
                gr.update(interactive=False),
                cur_loaded,
                *([gr.update()] * len(output_components)),
            ]

        def on_select_recent(selected_id, cur_lang, cur_loaded, cur_browser):
            if not selected_id:
                yield [None, *_render_state(None, cur_lang, cur_loaded, cur_browser, force_load=False)]
                return
            yield _loading_frame(selected_id, cur_lang, cur_loaded)
            yield [selected_id, *_render_state(selected_id, cur_lang, cur_loaded, cur_browser, force_load=True)]

        def on_refresh_recent(run_id, cur_lang, cur_loaded, cur_browser):
            return _render_state(run_id, cur_lang, cur_loaded, cur_browser, force_load=False)

        def on_load(cur_lang, cur_browser, request: gr.Request):
            query_id = request.query_params.get("run") if request else None
            target_id = None
            if query_id:
                q_st = JOB_MANAGER.get_status(query_id)
                if q_st and q_st.get("tab") == prefix:
                    target_id = query_id
            if target_id is None:
                valid = JOB_MANAGER.list_statuses(list((cur_browser or {}).get(prefix, [])), tab_prefix=prefix)
                if valid:
                    target_id = valid[0]["run_id"]
            if target_id is None:
                yield [None, *_render_state(None, cur_lang, None, cur_browser, force_load=False)]
                return
            st = JOB_MANAGER.get_status(target_id)
            if st and st.get("status") == "done":
                yield _loading_frame(target_id, cur_lang, None)
            yield [target_id, *_render_state(target_id, cur_lang, None, cur_browser, force_load=True)]

        quiet = {"queue": False, "show_progress": "hidden"}
        poll_outputs = [job_banner, cancel_btn, poll_timer, recent_dd, refresh_recent_btn, loaded_run, *output_components]

        button.click(
            on_submit,
            inputs=[lang, profile, browser_runs, *files, *samples[:1], *preset_dds] + settings,
            outputs=[browser_runs, active_run, loaded_run, job_banner, cancel_btn, poll_timer, recent_dd, refresh_recent_btn],
            show_progress="hidden",
        )
        poll_timer.tick(
            on_poll,
            inputs=[active_run, lang, loaded_run, browser_runs],
            outputs=poll_outputs,
            show_progress="hidden",
        )
        cancel_btn.click(
            on_cancel,
            inputs=[active_run, lang, loaded_run, browser_runs],
            outputs=poll_outputs,
            **quiet,
        )
        recent_dd.input(
            on_select_recent,
            inputs=[recent_dd, lang, loaded_run, browser_runs],
            outputs=[active_run, *poll_outputs],
            show_progress="hidden",
        )
        refresh_recent_btn.click(
            on_refresh_recent,
            inputs=[active_run, lang, loaded_run, browser_runs],
            outputs=poll_outputs,
            **quiet,
        )
        app.load(
            on_load,
            inputs=[lang, browser_runs],
            outputs=[active_run, *poll_outputs],
            show_progress="hidden",
        )

        profile.change(describe, inputs=[lang, profile], outputs=[description], **quiet)
        profile.change(lambda selected: [gr.update(visible=name == selected) for name in panels],
                       inputs=[profile], outputs=list(panels.values()), **quiet)

        # Return language-refresh hook so build_app() can fire ONE consolidated lang.change event.
        tab_lang_inputs = [status[1], profile, active_run, loaded_run, browser_runs]
        tab_lang_outputs = [status[0], description, *poll_outputs]
        if samples:
            tab_lang_inputs += [samples[0], samples[2]]
            tab_lang_outputs += [samples[0], samples[1]]

        def on_tab_lang(cur_lang, *vals):
            st_notes, cur_prof, run_id, cur_loaded, cur_browser = vals[:5]
            updates = [
                render_notes(cur_lang, st_notes),
                describe(cur_lang, cur_prof),
                *_render_state(run_id, cur_lang, cur_loaded, cur_browser, force_load=bool(cur_loaded)),
            ]
            if samples:
                df, sample_notes = vals[5], vals[6]
                if isinstance(df, pd.DataFrame) and len(df.columns) == len(SAMPLE_COLUMNS):
                    df_upd = df.set_axis(sample_headers(cur_lang), axis=1)
                else:
                    df_upd = gr.update()
                updates += [df_upd, render_notes(cur_lang, sample_notes)]
            return updates

        return tab_lang_inputs, tab_lang_outputs, on_tab_lang


def _merge_component_update(base, extra):
    """Combine two updates targeting the same Gradio component in a single event handler."""
    def _is_noop(u):
        return isinstance(u, dict) and u.get("__type__") == "update" and len(u) == 1

    if _is_noop(extra):
        return base
    if _is_noop(base):
        return extra
    if isinstance(base, dict) and base.get("__type__") == "update":
        if isinstance(extra, dict) and extra.get("__type__") == "update":
            return {**base, **extra}
        return {**base, "value": extra}
    return extra


def build_app():
    default_lang = APP_CFG["default_language"]
    tr = Translatable(default_lang)
    with gr.Blocks(title="Zebrafish Liver Analysis Tool v2 (Cellpose-SAM)", delete_cache=(RETENTION_S, RETENTION_S),
                   analytics_enabled=False) as app:  # no usage reports to Gradio / Hugging Face
        browser_runs = gr.BrowserState(
            default_value={},
            storage_key="nhri_recent_runs",
            secret=RUN_STORE.browser_secret(),
        )
        with gr.Row(equal_height=True):
            with gr.Column(scale=1, min_width=320):  # wraps the language toggle below the title on phones
                tr(gr.Markdown, "title", prop="value")
            lang = gr.Radio(LANGUAGES, value=default_lang, show_label=False, container=False, scale=0, min_width=200)
        hw_bar = None
        if HW_CFG.enabled:
            hw_bar = gr.HTML(value=render_hardware_bar(default_lang))
            hw_timer = gr.Timer(value=HW_CFG.poll_interval_s, active=True)
            hw_timer.tick(render_hardware_bar, inputs=[lang], outputs=[hw_bar],
                          queue=False, show_progress="hidden")
        tab_hooks = [build_tab(app, tr, lang, browser_runs, tab) for tab in TABS]

        # Consolidate every language-dependent update into ONE non-queued request to avoid
        # saturating browser HTTP/1.1 connection pools when toggling Chinese / English.
        all_lang_inputs = [lang]
        all_lang_outputs = []
        out_index = {}

        def _register_out(comp):
            cid = id(comp)
            if cid not in out_index:
                out_index[cid] = len(all_lang_outputs)
                all_lang_outputs.append(comp)
            return out_index[cid]

        hw_idx = _register_out(hw_bar) if hw_bar is not None else None
        tr_indices = [_register_out(c) for c in tr.components]
        hook_slices = []
        for h_in, h_out, h_fn in tab_hooks:
            start = len(all_lang_inputs)
            all_lang_inputs.extend(h_in)
            end = len(all_lang_inputs)
            hook_slices.append((start, end, [_register_out(c) for c in h_out], h_fn))

        def on_lang_change(*args):
            cur_lang = args[0]
            out = [gr.update()] * len(all_lang_outputs)
            if hw_idx is not None:
                out[hw_idx] = render_hardware_bar(cur_lang)
            for idx, upd in zip(tr_indices, tr.relabel(cur_lang)):
                out[idx] = _merge_component_update(out[idx], upd)
            for start, end, idxs, fn in hook_slices:
                for idx, upd in zip(idxs, fn(cur_lang, *args[start:end])):
                    out[idx] = _merge_component_update(out[idx], upd)
            return out

        lang.change(
            on_lang_change,
            inputs=all_lang_inputs,
            outputs=all_lang_outputs,
            queue=False,
            show_progress="hidden",
        )
    return app


def get_lan_ip():
    """Best-effort detection of this PC's LAN IP (no packets are sent)."""
    import socket
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        s.connect(("10.255.255.255", 1))
        return s.getsockname()[0]
    except OSError:
        return None
    finally:
        s.close()


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    # Deliberately hidden log noise; keep in sync with CHANGELOG.md ("Suppressed messages").
    # cpsam does not use the optional CPDINO (DINOv3) backbone.
    logging.getLogger("cellpose.vit").addFilter(lambda r: "CPDINO" not in r.getMessage())
    # Cellpose's own sparse tensors are valid; the invariant checks only cost speed.
    warnings.filterwarnings("ignore", message="Sparse invariant checks")
    logging.getLogger("httpx").setLevel(logging.WARNING)  # Gradio's internal HTTP requests
    PORT, HOST = APP_CFG["server_port"], APP_CFG["server_name"]
    app = build_app()
    print(f"\nLocal access:   http://localhost:{PORT}")
    # Other PCs can connect only when the server listens beyond this PC (0.0.0.0 = all networks)
    lan_ip = get_lan_ip() if HOST == "0.0.0.0" else None if HOST in ("127.0.0.1", "localhost") else HOST
    if lan_ip:
        print(f"Network access: http://{lan_ip}:{PORT}\n")
    gpu = device_name()
    print(f"Models run on: GPU ({gpu})\n" if gpu else
          "Models run on: CPU (no usable GPU found; cell analysis will be much slower)\n")
    app.launch(
        server_name=HOST,
        server_port=PORT,
        quiet=True,
        css=CSS,
        head=stale_page_head(),
        allowed_paths=[str(RUN_STORE.root)],
    )
