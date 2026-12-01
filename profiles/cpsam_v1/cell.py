"""Nuclear-to-cytoplasmic ratio from Cellpose-SAM cell and nucleus segmentation.

Unlike dhcl8881 (cell/main.py), both areas come from segmented shapes instead of a fitted circle.
The N/C denominator follows config `nc_denominator` (see profiles.base.nc_ratio).
"""
import functools
import statistics
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
import torch
from scipy import ndimage

from annotate import depth_coded, draw_labels, orthogonal
from profiles.base import ModelUnavailable, means, nc_ratio, result
from stack import CHANNELS
from tracker import report

_EXCLUDED_COLOR = (128, 128, 128)
_CELL_COLOR = (0, 255, 0)
_NUCLEUS_COLOR = (0, 255, 255)
_CROP_MARGIN = 15
_BG_GAP = 8  # px between a nucleus and the background sampled around it
_SEGMENT_SHARE = 0.9
_MEASUREMENTS = ("cell_area_um2", "nuclear_area_um2", "cytoplasmic_area_um2", "nc_ratio")


@functools.cache
def _model(name):
    from cellpose import models  # heavy import, only when this profile is used
    if (models.MODEL_DIR / name).exists() or Path(name).exists():
        report("stage_model_load", slow_ok=120)
    else:
        report("stage_model_download", slow_ok=900)
    try:
        return models.CellposeModel(gpu=torch.cuda.is_available(), pretrained_model=name)
    except Exception as e:  # weights are downloaded on first use
        raise ModelUnavailable("warn_model_download_failed") from e


def _channels_only(img, *stains):
    """Copy of the image keeping only these stains' channels."""
    out = np.zeros_like(img)
    for stain in stains:
        out[..., CHANNELS[stain]] = img[..., CHANNELS[stain]]
    return out


def _segment(model, bgr, cfg):
    masks, *_ = model.eval(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), channel_axis=2, diameter=cfg["diameter"] or None,
                           flow_threshold=cfg["flow_threshold"], cellprob_threshold=cfg["cellprob_threshold"])
    return masks


def _refine_nuclei(nuclei, stain, edge):
    """Shrink each Cellpose nucleus to its brightness edge, since Cellpose includes the blurred glow around it.
    Edge = background + edge × (peak − background); peak = 90th percentile inside the nucleus,
    background = median of nucleus-free pixels 8–16 px around it (edge 0.5 = half maximum)."""
    stain = cv2.GaussianBlur(stain, (3, 3), 0).astype(np.float32)
    refined = np.zeros_like(nuclei)
    h, w = nuclei.shape
    for label, box in enumerate(ndimage.find_objects(nuclei), 1):
        if box is None:
            continue
        win = tuple(slice(max(s.start - 2 * _BG_GAP, 0), min(s.stop + 2 * _BG_GAP, n)) for s, n in zip(box, (h, w)))
        nucleus, value = nuclei[win] == label, stain[win]
        around = (nuclei[win] == 0) & ~ndimage.binary_dilation(nucleus, iterations=_BG_GAP)
        peak = np.percentile(value[nucleus], 90)
        bg = np.median(value[around]) if around.any() else value.min()
        core, n = ndimage.label(nucleus & (value > bg + edge * (peak - bg)))
        if n:  # keep the largest piece
            refined[win][core == np.argmax(np.bincount(core.ravel())[1:]) + 1] = label
    return refined


def _nuclei_per_cell(cells, nuclei, overlap_min):
    """cell label -> [(nucleus label, nucleus pixels inside the cell)], each nucleus going to the cell
    that holds most of it, provided that is at least overlap_min of the nucleus."""
    both = (cells > 0) & (nuclei > 0)
    base = int(nuclei.max()) + 1
    keys, overlap = np.unique(cells[both].astype(np.int64) * base + nuclei[both], return_counts=True)
    nucleus_area = np.bincount(nuclei.ravel())
    best = {}
    for key, px in zip(keys, overlap):
        cell, nucleus = divmod(int(key), base)
        if px > best.get(nucleus, (0, 0))[1]:
            best[nucleus] = (cell, int(px))
    owned = defaultdict(list)
    for nucleus, (cell, px) in best.items():
        if px >= overlap_min * nucleus_area[nucleus]:
            owned[cell].append((nucleus, px))
    return owned


def _outline(img, labels, keep, color):
    edge = cv2.morphologyEx(np.where(np.isin(labels, keep), labels, 0).astype(np.uint16),
                            cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8)) > 0
    img[edge] = color


def _layer(model, img, cfg, z, n):
    """Cells and refined nuclei of layer z of n."""
    # Segmentation is almost all of the run time: it fills the first _SEGMENT_SHARE of the image's progress
    report("stage_segment_cells", _SEGMENT_SHARE * z / n, z=z + 1, n=n)
    # cell_membrane_only: where bright nuclei outshine faint membranes, Cellpose outlines nucleus + glow as the cell
    cells = _segment(model, _channels_only(img, cfg["cell_channel"]) if cfg["cell_membrane_only"] else img, cfg)
    report("stage_segment_nuclei", _SEGMENT_SHARE * (z + 0.5) / n, z=z + 1, n=n)
    nuclei = _refine_nuclei(_segment(model, _channels_only(img, cfg["nucleus_channel"]), cfg),
                            img[..., CHANNELS[cfg["nucleus_channel"]]], cfg["nucleus_edge"])
    return cells, nuclei


def cell(stack, cfg):
    """N/C of every cell with exactly one nucleus. In a z-stack the nuclei are linked across layers and each
    cell is measured in the layer where its nucleus is largest (its equator); a nucleus largest in the first
    or last layer may extend beyond the stack and is skipped."""
    model = _model(cfg["model"])
    planes = stack.planes
    z_offset = stack.z_offset
    single, last = len(planes) == 1, len(planes) - 1
    cells, nuclei = map(np.stack, zip(*(_layer(model, img, cfg, z, len(planes)) for z, img in enumerate(planes))))
    if not single:
        report("stage_stitch", _SEGMENT_SHARE, n=len(planes))
        from cellpose.utils import stitch3D
        nuclei = stitch3D(nuclei, stitch_threshold=cfg["stitch_threshold"])
    area = np.stack([np.bincount(n.ravel(), minlength=int(nuclei.max()) + 1) for n in nuclei])  # [layer, nucleus]
    largest = area.argmax(axis=0)

    vis = planes.max(axis=0)  # a single image's own plane; a stack's max projection, for display only
    orig = vis.copy()
    if not cells.any():
        return result(images=[("segmentation", "cap_cells_nuclei", vis, {"n": 0}),
                              ("original", "cap_original", orig, {})],
                      summary={"n_segmented": 0, "n_cells": 0}, warning="warn_no_cells_found")

    um2 = cfg["um_conversion"] ** 2
    h, w = vis.shape[:2]
    records, crops, n_seen = [], [], 0
    excluded = dict.fromkeys(("n_excluded_edge", "n_excluded_dim", "n_excluded_nucleus", "n_excluded_nucleus_only")
                             + (() if single else ("n_excluded_stack_end",)), 0)
    for z, (img, layer_cells, layer_nuclei) in enumerate(zip(planes, cells, nuclei)):
        owned = _nuclei_per_cell(layer_cells, layer_nuclei, cfg["nucleus_overlap_min"])
        labels = [l for l in np.unique(layer_cells)[1:]  # in a stack, only cells at one of their nuclei's equator
                  if single or any(largest[n] == z for n, _ in owned[l])]
        if not labels:
            continue
        report("stage_measure", _SEGMENT_SHARE + 0.06 * z / len(planes), z=z + 1, n=len(planes))
        n_seen += len(labels)
        border = set(np.unique(np.concatenate([layer_cells[0], layer_cells[-1], layer_cells[:, 0], layer_cells[:, -1]]))) \
            if cfg["exclude_border"] else set()
        cell_px = np.bincount(layer_cells.ravel())
        centres = ndimage.center_of_mass(np.ones_like(layer_cells), layer_cells, labels)
        boxes = ndimage.find_objects(layer_cells)
        # Mean cell-stain brightness per cell; dim (out-of-focus) cells have unreliable outlines
        brightness = np.asarray(ndimage.mean(img[..., CHANNELS[cfg["cell_channel"]]], layer_cells, labels))
        min_brightness = cfg["min_relative_brightness"] * np.median(brightness)
        kept, kept_nuclei = [], []
        for label, (cy, cx), bright in zip(labels, centres, brightness):
            if label in border:
                excluded["n_excluded_edge"] += 1
                continue
            if bright < min_brightness:
                excluded["n_excluded_dim"] += 1
                continue
            if len(owned[label]) != 1:
                excluded["n_excluded_nucleus"] += 1
                continue
            nucleus, nuclear_px = owned[label][0]
            if nuclear_px > cfg["max_nucleus_fraction"] * cell_px[label]:  # outline drawn around the nucleus only
                excluded["n_excluded_nucleus_only"] += 1
                continue
            if not single and largest[nucleus] in (0, last):
                excluded["n_excluded_stack_end"] += 1
                continue
            kept.append(label)
            kept_nuclei.append(nucleus)
            orig_z = z + z_offset
            records.append({"image": "segmentation", "cell_id": len(records) + 1, "x": int(cx), "y": int(cy),
                            **({} if single else {"z_layer": orig_z, "depth_um": orig_z * stack.z_um if stack.z_um else None,
                                                  "n_layers": int((area[:, nucleus] > 0).sum())}),
                            "cell_area_um2": cell_px[label] * um2, "nuclear_area_um2": nuclear_px * um2,
                            "cytoplasmic_area_um2": (cell_px[label] - nuclear_px) * um2,
                            "nc_ratio": nc_ratio(nuclear_px, cell_px[label], cfg["nc_denominator"])})

        layer_vis = img.copy()  # crops show each cell in its own layer
        if single:
            _outline(layer_vis, layer_cells, [l for l in labels if l not in kept], _EXCLUDED_COLOR)
            vis = layer_vis
        for out in (layer_vis,) if single else (layer_vis, vis):
            _outline(out, layer_cells, kept, _CELL_COLOR)
            _outline(out, layer_nuclei, kept_nuclei, _NUCLEUS_COLOR)
        for label in kept:
            ys, xs = boxes[label - 1]
            crops.append(layer_vis[max(ys.start - _CROP_MARGIN, 0):min(ys.stop + _CROP_MARGIN, h),
                                   max(xs.start - _CROP_MARGIN, 0):min(xs.stop + _CROP_MARGIN, w)].copy())
    draw_labels(vis, [(r["cell_id"], (r["x"], r["y"])) for r in records])

    images = [("segmentation", "cap_cells_nuclei", vis, {"n": len(records)}),
              ("original", "cap_original", orig, {})]
    if not single:
        report("stage_3d_views", 0.96)
        nucleus_ch = CHANNELS[cfg["nucleus_channel"]]
        busiest = statistics.mode(r["z_layer"] - z_offset for r in records) if records else len(planes) // 2
        images += [("depth", "cap_depth", depth_coded(planes, nucleus_ch, stack.z_um, z_offset), {}),
                   ("orthogonal", "cap_orthogonal",
                    orthogonal(planes, stack.z_um / cfg["um_conversion"] if stack.z_um else 1, busiest),
                    {"z": busiest + z_offset})]
    return result(
        images=images, cells=records, crops=crops,
        summary={"n_segmented": n_seen, "n_cells": len(records), **excluded, **means(records, _MEASUREMENTS),
                 "median_nc_ratio": statistics.median(r["nc_ratio"] for r in records) if records else None},
        warning=None if records else "warn_no_cells_passed_qc", n=n_seen)
