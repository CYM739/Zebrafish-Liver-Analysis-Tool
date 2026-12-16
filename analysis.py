"""One tab's analysis of its uploaded files, and saving the results (images, CSVs, settings JSON, ZIP).

Free of Gradio and of the server's state (JobManager, RunStore, presets on disk), so that the model worker
process (model_worker.py) can import it without side effects. app.py runs it in-process for analyses without a
neural network and through the worker for the others.
"""
import dataclasses
import json
import logging
import re
import shutil
import tempfile
import time
import zipfile
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from PIL import Image

from config import get_config
from i18n import localize_columns, t
from jobs import JobCancelled
from presets import DEFAULT_PRESET
from profiles import PROFILES
from profiles.base import COUNT_STAINS, MODEL_ANALYSES, ModelUnavailable
from stack import load
from superplot import larva_table, superplot
from torch_runtime import device_name, is_cuda_oom, release_cuda_cache
from tracker import Tracker, report

APP_CFG = get_config()["app"]
RETENTION_S = APP_CFG["result_retention_minutes"] * 60
log = logging.getLogger(__name__)
_TMPDIR = None


def new_run_dir():
    """Private output folder per request, so concurrent users never overwrite each other.
    Folders older than the retention period are removed."""
    global _TMPDIR
    if _TMPDIR is None:  # created on first use, not on import (the model worker process never needs it)
        _TMPDIR = Path(tempfile.mkdtemp(prefix="nhri_"))
    now = time.time()
    for d in _TMPDIR.iterdir():
        if now - d.stat().st_mtime > RETENTION_S:
            shutil.rmtree(d, ignore_errors=True)
    return Path(tempfile.mkdtemp(dir=_TMPDIR))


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


def sample_row(s):
    m = re.fullmatch(APP_CFG["sample_pattern"], s.name)
    rounded = lambda v, n: round(v, n) if v else None
    n_layers = len(s.planes)
    return [s.name, n_layers, 1, n_layers, rounded(s.px_um, 4), rounded(s.z_um, 2), s.objective or "", True,
            m["group"] if m else "", m["larva"] if m else ""]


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
            row.update({k: v for k, v in cell.items() if k not in ("image", "crop_caption")})
            if crop is not None:
                n_nuc = cell.get("n_nuclei", 1)
                cap = (self.t(cell["crop_caption"], name=self.stem, id=cell["cell_id"]) if "crop_caption" in cell
                       else self.t("cap_cell_multi", name=self.stem, id=cell["cell_id"], n=n_nuc)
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


def _make_bg_tracker(show, lang, units, uses_model):
    """Tracker whose progress callback writes directly into JobManager instead of a WebSocket Progress bar."""
    gpu = device_name() if uses_model else None
    device = "" if not uses_model else t("device_gpu", lang, name=gpu) if gpu else t("device_cpu", lang)
    stall = APP_CFG["stall_warning_cpu_s"] if uses_model and not gpu else APP_CFG["stall_warning_s"]
    return Tracker(show, lang, units, stall, device)


def execute_tab_run(tab, names, lang, profile, samples, cfgs, preset, run_dir, jobs, is_cancelled, on_progress):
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
    uses_model = bool(MODEL_ANALYSES & set(tab["analyses"]))
    with _make_bg_tracker(on_progress, lang, units, uses_model=uses_model) as tracker:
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
                    release_cuda_cache()
                    raise
                except ModelUnavailable as e:
                    log.exception("Model unavailable")
                    batch.warn(e.args[0])
                except Exception as e:
                    if is_cuda_oom(e):
                        log.exception("GPU out of memory at: %s", tracker.location("en"))
                        batch.warn("warn_gpu_memory", where=tracker.location())
                        release_cuda_cache()
                    else:
                        log.exception("Analysis failed at: %s", tracker.location("en"))
                        batch.warn("warn_unexpected_error_at", where=tracker.location())
                batch.end()
                tracker.finish_image()
        if is_cancelled():
            raise JobCancelled()
        tracker.image([], 0)
        return batch.save_outputs(tab["prefix"], tab.get("plots"))
