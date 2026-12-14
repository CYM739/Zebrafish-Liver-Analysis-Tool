"""Nuclear-to-cytoplasmic ratio from Cellpose-SAM cell and nucleus segmentation.

Unlike dhcl8881 (cell/main.py), both areas come from segmented shapes instead of a fitted circle.
The N/C denominator follows config `nc_denominator` (see profiles.base.nc_ratio).
"""
import logging
import math
import statistics
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
from scipy import ndimage

from annotate import depth_coded, draw_labels, orthogonal
from model_cache import MODEL_CACHE
from profiles.base import ModelUnavailable, means, nc_ratio, result
from profiles.cpsam_v1.qc import (
    CellCandidate,
    CellQCConfig,
    EvaluatedCandidate,
    evaluate_candidate,
    summarize_exclusions,
)
from stack import CHANNELS
from torch_runtime import import_torch
from tracker import report

log = logging.getLogger(__name__)
_EXCLUDED_COLOR = (128, 128, 128)
_CELL_COLOR = (0, 255, 0)
_NUCLEUS_COLOR = (0, 255, 255)
_CROP_MARGIN = 15
_BG_GAP = 8  # px between a nucleus and the background sampled around it
_SEGMENT_SHARE = 0.9
_MEASUREMENTS = ("cell_area_um2", "nuclear_area_um2", "cytoplasmic_area_um2", "nc_ratio")


def _model(name):
    def _load():
        torch = import_torch()  # thread limits before the first torch work
        from cellpose import models  # heavy import, only when this profile is used
        if (models.MODEL_DIR / name).exists() or Path(name).exists():
            report("stage_model_load", slow_ok=120)
        else:
            report("stage_model_download", slow_ok=900)
        try:
            return models.CellposeModel(gpu=torch.cuda.is_available(), pretrained_model=name)
        except Exception as e:  # weights are downloaded on first use
            raise ModelUnavailable("warn_model_download_failed") from e
    return MODEL_CACHE.get_or_load(f"cpsam:{name}", _load)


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


def _segment_3d(model, planes, cfg, anisotropy):
    """Native Cellpose 3D segmentation on a (Z, Y, X, 3) BGR stack."""
    rgb = planes[..., ::-1].copy()
    masks, *_ = model.eval(rgb, z_axis=0, channel_axis=3, diameter=cfg["diameter"] or None,
                           flow_threshold=cfg["flow_threshold"], cellprob_threshold=cfg["cellprob_threshold"],
                           do_3D=True, anisotropy=anisotropy)
    return masks


def _bridge_z_gaps(labels_3d, max_gap, iou_thresh):
    """Merge 3D tracks split by up to max_gap missing slices or a coarse-Z low-IoU boundary."""
    max_id = int(labels_3d.max())
    if max_gap <= 0 or max_id <= 1:
        return labels_3d

    # Record each track's Z span and its end-slice geometry (mask bbox, area, centroid, equiv radius)
    spans = {}
    for z, plane in enumerate(labels_3d):
        boxes = ndimage.find_objects(plane)
        for lid, box in enumerate(boxes, 1):
            if box is None:
                continue
            mask = plane[box] == lid
            area = int(mask.sum())
            ys, xs = np.nonzero(mask)
            cy, cx = box[0].start + float(ys.mean()), box[1].start + float(xs.mean())
            info = (z, box, mask, area, cy, cx, math.sqrt(area / math.pi))
            if lid not in spans:
                spans[lid] = [info, info]  # [first_slice_info, last_slice_info]
            else:
                spans[lid][1] = info

    parent = {lid: lid for lid in spans}

    def root(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    ordered = sorted(spans.keys(), key=lambda lid: spans[lid][0][0])
    for i, b in enumerate(ordered):
        bz, b_box, b_mask, b_area, b_cy, b_cx, b_r = spans[b][0]
        best_a, best_score = None, -1.0
        for a in ordered[:i]:
            ra = root(a)
            az, a_box, a_mask, a_area, a_cy, a_cx, a_r = spans[ra][1]
            gap = bz - az
            if gap <= 0 or gap > max_gap + 1:
                continue
            # Fast bounding-box / centroid pre-check
            dist = math.hypot(a_cy - b_cy, a_cx - b_cx)
            y0, y1 = max(a_box[0].start, b_box[0].start), min(a_box[0].stop, b_box[0].stop)
            x0, x1 = max(a_box[1].start, b_box[1].start), min(a_box[1].stop, b_box[1].stop)
            iou = 0.0
            if y0 < y1 and x0 < x1:
                sub_a = a_mask[y0 - a_box[0].start:y1 - a_box[0].start, x0 - a_box[1].start:x1 - a_box[1].start]
                sub_b = b_mask[y0 - b_box[0].start:y1 - b_box[0].start, x0 - b_box[1].start:x1 - b_box[1].start]
                inter = int(np.logical_and(sub_a, sub_b).sum())
                iou = inter / (a_area + b_area - inter) if inter else 0.0
            close_xy = dist <= 0.5 * min(a_r, b_r)
            if iou >= iou_thresh or close_xy:
                score = iou + (1.0 / (1.0 + dist))
                if score > best_score:
                    best_a, best_score = ra, score
        if best_a is not None:
            parent[b] = best_a
            spans[best_a][1] = spans[b][1]

    lut = np.arange(max_id + 1, dtype=labels_3d.dtype)
    merged = 0
    for lid in spans:
        r = root(lid)
        if r != lid:
            lut[lid] = r
            merged += 1
    if merged:
        log.info("Merged %d fragmented 3D nucleus tracks across Z gaps", merged)
        return lut[labels_3d]
    return labels_3d


def _layer_background(stain, layer_cells):
    """Robust (median, MAD-sigma) of the cell stain outside segmented cells."""
    bg_px = stain[layer_cells == 0]
    if bg_px.size == 0:
        bg_px = stain.ravel()
    med = float(np.median(bg_px))
    mad = 1.4826 * float(np.median(np.abs(bg_px.astype(np.float32) - med)))
    return med, mad


def _membrane_ring_mask(cell_mask, nuc_mask, ring_px):
    """Inward boundary ring of a cell (excluding nuclei), suited for membrane stains and vacuolated cells."""
    if ring_px > 0:
        ring = cell_mask & ~ndimage.binary_erosion(cell_mask, iterations=ring_px)
    else:
        ring = cell_mask
    cyto_ring = ring & ~nuc_mask
    if cyto_ring.any():
        return cyto_ring
    cyto = cell_mask & ~nuc_mask
    return cyto if cyto.any() else cell_mask


def _cyto_net_brightness(stain, layer_cells, layer_nuclei, labels, bg_median, boxes, ring_px=0):
    """Background-subtracted mean stain intensity on each cell's membrane ring (or cytoplasm if ring_px == 0)."""
    out = np.empty(len(labels), dtype=np.float64)
    for i, label in enumerate(labels):
        box = boxes[label - 1]
        if box is None:
            out[i] = 0.0
            continue
        roi = _membrane_ring_mask(layer_cells[box] == label, layer_nuclei[box] > 0, ring_px)
        px = stain[box][roi]
        out[i] = max(0.0, float(px.mean()) - bg_median) if px.size else 0.0
    return out


def _cyto_coverage(stain, layer_cells, layer_nuclei, labels, signal_floor, boxes, ring_px=0):
    """Fraction of each cell's membrane-ring pixels (or cytoplasm if ring_px == 0) exceeding signal_floor."""
    out = np.empty(len(labels), dtype=np.float64)
    for i, label in enumerate(labels):
        box = boxes[label - 1]
        if box is None:
            out[i] = 0.0
            continue
        roi = _membrane_ring_mask(layer_cells[box] == label, layer_nuclei[box] > 0, ring_px)
        px = stain[box][roi]
        out[i] = float((px > signal_floor).mean()) if px.size else 0.0
    return out


def _best_layers(nuclei, stain_planes, focus_weight):
    """Return (area[z, id], best_z[id]) picking each 3D nucleus's sharpest equator layer."""
    n_ids = int(nuclei.max()) + 1
    area = np.stack([np.bincount(n.ravel(), minlength=n_ids) for n in nuclei])
    if focus_weight <= 0 or len(nuclei) == 1:
        return area, area.argmax(axis=0)
    score = area.astype(np.float64)
    for z, (plane_n, stain) in enumerate(zip(nuclei, stain_planes)):
        present = np.nonzero(area[z, 1:])[0] + 1
        if len(present):
            mean_int = np.asarray(ndimage.mean(stain, plane_n, present), dtype=np.float64)
            score[z, present] *= np.power(np.maximum(mean_int, 1.0), focus_weight)
    return area, score.argmax(axis=0)


@dataclass(frozen=True)
class RawSegmentation:
    """Output of Stage 1 (expensive Cellpose segmentation + stitch3D, before toggleable QC steps)."""

    cells: np.ndarray
    nuclei: np.ndarray


@dataclass(frozen=True)
class EvaluatedStack:
    """Output of Stage 2 + Stage 3 (toggleable 3D tracking, feature extraction, and non-short-circuit QC)."""

    qc: CellQCConfig
    cells: np.ndarray
    nuclei: np.ndarray
    area: np.ndarray
    best_z: np.ndarray
    boxes_by_layer: list[list | None]
    evaluated: list[EvaluatedCandidate]
    ref_bright: float
    min_brightness: float


def segment_raw(stack, cfg, model=None) -> RawSegmentation:
    """Stage 1: Segment cells and refined nuclei for a single plane or z-stack (2D+stitch or native do_3D).

    Returns stitched 3D masks before gap-bridging and Z-clustering so Stage 2/3 can be re-evaluated
    quickly under different QC toggle combinations without re-running Cellpose.
    """
    model = model or _model(cfg["model"])
    planes = stack.planes
    if len(planes) > 1 and cfg.get("segmentation_3d"):
        anisotropy = cfg.get("anisotropy") or (stack.z_um / cfg["um_conversion"] if stack.z_um else 1.0)
        if anisotropy > 6.0:
            log.warning("Native 3D segmentation with high anisotropy (%.1f); 2D+stitch may be more accurate", anisotropy)
        report("stage_segment_cells", 0.0, z=1, n=len(planes))
        cell_input = np.stack([_channels_only(p, cfg["cell_channel"]) for p in planes]) if cfg["cell_membrane_only"] else planes
        cells = _segment_3d(model, cell_input, cfg, anisotropy)
        report("stage_segment_nuclei", _SEGMENT_SHARE * 0.5, z=1, n=len(planes))
        nuc_input = np.stack([_channels_only(p, cfg["nucleus_channel"]) for p in planes])
        raw_nuclei = _segment_3d(model, nuc_input, cfg, anisotropy)
        nuc_ch = CHANNELS[cfg["nucleus_channel"]]
        nuclei = np.stack([_refine_nuclei(n, p[..., nuc_ch], cfg["nucleus_edge"]) for n, p in zip(raw_nuclei, planes)])
        return RawSegmentation(cells=cells, nuclei=nuclei)

    cells, nuclei = map(np.stack, zip(*(_layer(model, img, cfg, z, len(planes)) for z, img in enumerate(planes))))
    if len(planes) > 1:
        report("stage_stitch", _SEGMENT_SHARE, n=len(planes))
        from cellpose.utils import stitch3D
        thresh = cfg["stitch_threshold"]
        nuclei = stitch3D(nuclei, stitch_threshold=thresh)
        cells = stitch3D(cells, stitch_threshold=thresh)
    return RawSegmentation(cells=cells, nuclei=nuclei)


def _max_multinuc_z_layers(qc: CellQCConfig, z_um):
    """Convert max_multinuc_z_um (physical Z span) into a layer count for clustering nuclei within a 3D cell."""
    if not qc.split_z_multinuc or qc.max_multinuc_z_um is None:
        return None
    if z_um and z_um > 0:
        return max(0, int(math.floor(qc.max_multinuc_z_um / z_um + 1e-3)))
    return 2


def _cluster_nuclei_by_z(nids, best_z, max_z_layers):
    """Split a 3D cell's nuclei into Z-span-bounded clusters so vertically stacked cells stitched
    into one column are measured as separate cells rather than merged as false multinucleated cells."""
    ordered = sorted(nids, key=lambda n: (int(best_z[n]), int(n)))
    if max_z_layers is None or len(ordered) <= 1:
        return [ordered]
    clusters = [[ordered[0]]]
    for nid in ordered[1:]:
        if int(best_z[nid]) - int(best_z[clusters[-1][0]]) <= max_z_layers:
            clusters[-1].append(nid)
        else:
            clusters.append([nid])
    return clusters


def _resolve_cell_layers(cells, layer_owned, best_z, single, max_z_layers=None):
    """Map each 3D cell (split along Z when vertically stacked cells stitch together) to its owned nuclei
    and choose one representative measurement layer per cell cluster. For multi-nucleated cells whose nuclei
    peak in different layers within max_z_layers, picks the nucleus-equator layer with the largest 2D cell area."""
    owned_3d = defaultdict(set)
    nuc_px_by_layer = {}  # (z, cid, nid) -> nuclear px inside cell at layer z
    cell_px_by_layer = [np.bincount(lc.ravel()) for lc in cells]
    for z, owned in enumerate(layer_owned):
        for cid, nucs in owned.items():
            for nid, px in nucs:
                owned_3d[cid].add(nid)
                nuc_px_by_layer[(z, cid, nid)] = px

    if single:
        owned_by_layer = {(0, int(cid)): sorted(owned_3d[int(cid)]) for cid in np.unique(cells[0])[1:]}
        labels_by_layer = {0: sorted(cid for _, cid in owned_by_layer)}
        return owned_by_layer, labels_by_layer, cell_px_by_layer, nuc_px_by_layer

    owned_by_layer = {}  # (rep_z, cid) -> sorted list of nids in that cell cluster
    labels_by_layer = defaultdict(list)
    for cid, nids in owned_3d.items():
        for cluster in _cluster_nuclei_by_z(nids, best_z, max_z_layers):
            eq_layers = [z for z in {int(best_z[n]) for n in cluster}
                         if cid < len(cell_px_by_layer[z]) and cell_px_by_layer[z][cid] > 0]
            if not eq_layers:
                continue
            rz = max(eq_layers, key=lambda z: int(cell_px_by_layer[z][cid]))
            owned_by_layer[(rz, cid)] = sorted(cluster)
            labels_by_layer[rz].append(cid)
    return owned_by_layer, labels_by_layer, cell_px_by_layer, nuc_px_by_layer


def evaluate_stack(stack, raw_seg: RawSegmentation, cfg) -> EvaluatedStack:
    """Stage 2 + Stage 3: Apply toggleable 3D tracking/measurement rules and evaluate all QC gates."""
    qc = CellQCConfig.from_dict(cfg)
    planes = stack.planes
    single, last = len(planes) == 1, len(planes) - 1
    cells = raw_seg.cells
    nuclei = raw_seg.nuclei
    if not single and qc.effective_z_gap > 0:
        nuclei = _bridge_z_gaps(nuclei.copy(), qc.effective_z_gap, cfg["stitch_threshold"])

    nuc_ch = CHANNELS[cfg["nucleus_channel"]]
    area, best_z = _best_layers(nuclei, planes[..., nuc_ch], qc.effective_focus_weight)

    layer_owned = [_nuclei_per_cell(lc, ln, cfg["nucleus_overlap_min"]) for lc, ln in zip(cells, nuclei)]
    max_z_layers = _max_multinuc_z_layers(qc, stack.z_um)
    owned_by_layer, labels_by_layer, cell_px_by_layer, nuc_px_by_layer = _resolve_cell_layers(
        cells, layer_owned, best_z, single, max_z_layers=max_z_layers)

    cell_ch = CHANNELS[cfg["cell_channel"]]
    ring_px = qc.effective_ring_px
    layer_candidates = []
    boxes_by_layer = []
    all_brightness = []
    for z, (img, layer_cells, layer_nuclei) in enumerate(zip(planes, cells, nuclei)):
        labels = sorted(labels_by_layer.get(z, ()))
        if not labels:
            layer_candidates.append((labels, np.array([]), None, 0.0, 0.0))
            boxes_by_layer.append(None)
            continue
        stain = img[..., cell_ch]
        boxes = ndimage.find_objects(layer_cells)
        bg_med, bg_mad = _layer_background(stain, layer_cells)
        bright = _cyto_net_brightness(stain, layer_cells, layer_nuclei, labels, bg_med, boxes, ring_px=ring_px)
        layer_candidates.append((labels, bright, boxes, bg_med, bg_mad))
        boxes_by_layer.append(boxes)
        all_brightness.append(bright)

    ref_bright = (
        float(np.percentile(np.concatenate(all_brightness), qc.brightness_reference_percentile))
        if all_brightness else 0.0
    )
    min_brightness = qc.min_relative_brightness * ref_bright

    evaluated: list[EvaluatedCandidate] = []
    for z, (img, layer_cells, layer_nuclei, cell_px, (labels, brightness, boxes, bg_med, bg_mad)) in enumerate(
            zip(planes, cells, nuclei, cell_px_by_layer, layer_candidates)):
        if not labels:
            continue
        border = set(np.unique(np.concatenate([layer_cells[0], layer_cells[-1], layer_cells[:, 0], layer_cells[:, -1]])))
        centres = ndimage.center_of_mass(np.ones_like(layer_cells), layer_cells, labels)
        # On confocal stacks >50% of background pixels can be 0 (bg_mad == 0), so keep a positive floor
        # independent of whether the qc_brightness gate is enabled (preserves clean ablation isolation).
        floor_fallback = 0.5 * min_brightness if min_brightness > 0 else 1.0
        signal_floor = bg_med + max(qc.cyto_bg_sigma * bg_mad, floor_fallback)
        coverages = _cyto_coverage(
            img[..., cell_ch], layer_cells, layer_nuclei, labels, signal_floor, boxes, ring_px=ring_px
        )
        for label, (cy, cx), bright, cov in zip(labels, centres, brightness, coverages):
            nids = tuple(owned_by_layer[(z, label)])
            c_px = int(cell_px[label])
            nuclear_px = sum(
                nuc_px_by_layer.get((int(best_z[nid]), label, nid), int(area[int(best_z[nid]), nid]))
                for nid in nids
            )
            n_layers = int((area[:, list(nids)].sum(axis=1) > 0).sum()) if nids else 0
            cand = CellCandidate(
                label=int(label),
                z=z,
                cy=float(cy),
                cx=float(cx),
                nids=nids,
                cell_px=c_px,
                nuclear_px=nuclear_px,
                n_layers=n_layers,
                brightness=float(bright),
                coverage=float(cov),
                on_border=label in border,
                at_stack_end=(not single) and any(int(best_z[nid]) in (0, last) for nid in nids),
                bg_median=bg_med,
                bg_mad=bg_mad,
                signal_floor=signal_floor,
            )
            evaluated.append(evaluate_candidate(cand, qc, min_brightness, single))

    return EvaluatedStack(
        qc=qc,
        cells=cells,
        nuclei=nuclei,
        area=area,
        best_z=best_z,
        boxes_by_layer=boxes_by_layer,
        evaluated=evaluated,
        ref_bright=ref_bright,
        min_brightness=min_brightness,
    )


def cell(stack, cfg):
    """N/C of every cell passing enabled QC gates. In a z-stack, nuclei and cells are linked across layers,
    each cell is measured once at its largest nucleus-equator cross-section (summing each nucleus's own equator area)."""
    planes = stack.planes
    z_offset = stack.z_offset
    single = len(planes) == 1
    raw_seg = segment_raw(stack, cfg)

    vis = planes.max(axis=0)  # a single image's own plane; a stack's max projection, for display only
    orig = vis.copy()
    if not raw_seg.cells.any():
        return result(images=[("segmentation", "cap_cells_nuclei", vis, {"n": 0}),
                              ("original", "cap_original", orig, {})],
                      summary={"n_segmented": 0, "n_cells": 0}, warning="warn_no_cells_found")

    ev = evaluate_stack(stack, raw_seg, cfg)
    by_layer: dict[int, list[EvaluatedCandidate]] = defaultdict(list)
    for item in ev.evaluated:
        by_layer[item.candidate.z].append(item)

    um2 = cfg["um_conversion"] ** 2
    h, w = vis.shape[:2]
    records, crops = [], []
    vis_nuclei_by_layer = defaultdict(list)  # z -> [nid, ...] to draw every kept nucleus at its own equator on MIP
    for z, (img, layer_cells, layer_nuclei) in enumerate(zip(planes, ev.cells, ev.nuclei)):
        items = by_layer.get(z)
        if not items:
            continue
        report("stage_measure", _SEGMENT_SHARE + 0.06 * z / len(planes), z=z + 1, n=len(planes))
        kept, kept_nuclei_here = [], []
        for item in items:
            if not item.kept:
                continue
            cand = item.candidate
            kept.append(cand.label)
            kept_nuclei_here.extend(cand.nids)
            for nid in cand.nids:
                vis_nuclei_by_layer[int(ev.best_z[nid])].append(nid)
            orig_z = z + z_offset
            records.append({
                "image": "segmentation",
                "cell_id": len(records) + 1,
                "x": int(cand.cx),
                "y": int(cand.cy),
                **({} if single else {
                    "z_layer": orig_z,
                    "depth_um": orig_z * stack.z_um if stack.z_um else None,
                    "n_layers": cand.n_layers,
                }),
                "n_nuclei": cand.n_nuclei,
                "cell_area_um2": cand.cell_px * um2,
                "nuclear_area_um2": cand.nuclear_px * um2,
                "cytoplasmic_area_um2": max(cand.cell_px - cand.nuclear_px, 0) * um2,
                "nc_ratio": nc_ratio(cand.nuclear_px, cand.cell_px, cfg["nc_denominator"]),
                "membrane_brightness": round(cand.brightness, 2),
                "membrane_coverage": round(cand.coverage, 4),
            })

        layer_vis = img.copy()  # crops show each cell in its own representative layer
        if single:
            _outline(layer_vis, layer_cells, [it.candidate.label for it in items if not it.kept], _EXCLUDED_COLOR)
            vis = layer_vis
        _outline(layer_vis, layer_cells, kept, _CELL_COLOR)
        _outline(layer_vis, layer_nuclei, kept_nuclei_here, _NUCLEUS_COLOR)
        if not single:
            _outline(vis, layer_cells, kept, _CELL_COLOR)
        boxes = ev.boxes_by_layer[z]
        for label in kept:
            ys, xs = boxes[label - 1]
            crops.append(layer_vis[max(ys.start - _CROP_MARGIN, 0):min(ys.stop + _CROP_MARGIN, h),
                                   max(xs.start - _CROP_MARGIN, 0):min(xs.stop + _CROP_MARGIN, w)].copy())

    if not single:
        for nz, nids in vis_nuclei_by_layer.items():
            _outline(vis, ev.nuclei[nz], nids, _NUCLEUS_COLOR)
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
    n_seen = len(ev.evaluated)
    excluded = summarize_exclusions(ev.evaluated, single)
    n_multi = sum(1 for r in records if r["n_nuclei"] > 1)
    return result(
        images=images, cells=records, crops=crops,
        summary={"n_segmented": n_seen, "n_cells": len(records),
                 "n_multinucleated": n_multi,
                 "multinucleated_rate": n_multi / len(records) if records else None,
                 "mean_n_nuclei": statistics.mean(r["n_nuclei"] for r in records) if records else None,
                 **excluded, **means(records, _MEASUREMENTS),
                 "median_nc_ratio": statistics.median(r["nc_ratio"] for r in records) if records else None},
        warning=None if records else "warn_no_cells_passed_qc", n=n_seen)
