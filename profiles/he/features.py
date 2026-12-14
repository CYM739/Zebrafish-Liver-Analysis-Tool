"""Per-cell features for the paper's QuPath object classifier (Lombardi et al. 2026, suppl. p.22).

Interpretation of "RGB vectors, H&E OD channels, multi-scale sigma features (1, 2, 4, 8) and
difference-of-Gaussian-derived metrics (Laplacian, weighted deviation, gradient magnitude)":
  * QuPath's standard cell measurements: nucleus/cell shape, nucleus/cytoplasm/cell H & E OD
    mean/std/min/max, nucleus/cell area ratio;
  * for channels R, G, B, H OD, E OD and sigma 1, 2, 4, 8 px (at 0.5 um/px): Gaussian, Laplacian of
    Gaussian, Gaussian-weighted std dev and gradient magnitude images, averaged over nucleus and cell.
Everything is computed at the detection resolution (0.5 um/px), as QuPath does.
"""
import numpy as np
from scipy import ndimage as ndi
from skimage import measure

SIGMAS = (1, 2, 4, 8)
CHANNELS = ("R", "G", "B", "H", "E")


def _filters(img, s):
    g = ndi.gaussian_filter(img, s, mode="nearest")
    g2 = ndi.gaussian_filter(img * img, s, mode="nearest")
    return {"gauss": g, "log": ndi.gaussian_laplace(img, s, mode="nearest"),
            "wstd": np.sqrt(np.maximum(g2 - g * g, 0)),
            "gradmag": ndi.gaussian_gradient_magnitude(img, s, mode="nearest")}


def _shape(labels, idx, prefix):
    props = measure.regionprops_table(labels, properties=("label", "area", "perimeter", "eccentricity", "solidity",
                                                          "major_axis_length", "minor_axis_length"))
    pos = {l: i for i, l in enumerate(props["label"])}
    order = [pos.get(l, -1) for l in idx]
    out = {}
    for k in ("area", "perimeter", "eccentricity", "solidity", "major_axis_length", "minor_axis_length"):
        v = np.asarray(props[k], float)
        out[f"{prefix}{k}"] = np.array([v[o] if o >= 0 else np.nan for o in order])
    a, p = out[f"{prefix}area"], out[f"{prefix}perimeter"]
    out[f"{prefix}circularity"] = 4 * np.pi * a / np.maximum(p * p, 1e-9)
    return out


def _stats(img, labels, idx, prefix):
    return {f"{prefix}mean": np.asarray(ndi.mean(img, labels, idx)),
            f"{prefix}std": np.asarray(ndi.standard_deviation(img, labels, idx)),
            f"{prefix}min": np.asarray(ndi.minimum(img, labels, idx)),
            f"{prefix}max": np.asarray(ndi.maximum(img, labels, idx))}


def cell_features(rgb, hed, nuclei, cells):
    """rgb uint8 (H,W,3), hed float (H,W,3), nuclei/cells int labels (same ids), all at 0.5 um/px.

    Returns (ids, X, names) with one row per nucleus id present in `nuclei`.
    """
    idx = np.unique(nuclei)
    idx = idx[idx > 0]
    if not len(idx):
        return idx, np.zeros((0, 0)), []
    cyto = np.where(nuclei > 0, 0, cells)
    f = {}
    f.update(_shape(nuclei, idx, "nuc_"))
    f.update(_shape(cells, idx, "cell_"))
    f["nuc_cell_area_ratio"] = f["nuc_area"] / np.maximum(f["cell_area"], 1)
    for ci, ch in ((0, "H"), (1, "E")):
        for lab, comp in ((nuclei, "nuc"), (cyto, "cyto"), (cells, "cell")):
            s = _stats(hed[..., ci], lab, idx, f"{comp}_{ch}_")
            if comp == "cyto":   # cells without cytoplasm (fully touching neighbours) -> fall back to cell
                fb = _stats(hed[..., ci], cells, idx, "")
                s = {k: np.where(np.isfinite(v), v, fb[k.split("_")[-1]]) for k, v in s.items()}
            f.update(s)
    chans = {"R": rgb[..., 0] / 255.0, "G": rgb[..., 1] / 255.0, "B": rgb[..., 2] / 255.0,
             "H": hed[..., 0].astype(float), "E": hed[..., 1].astype(float)}
    for ch in CHANNELS:
        for s in SIGMAS:
            for name, im in _filters(chans[ch], s).items():
                f[f"nuc_{ch}_s{s}_{name}"] = np.asarray(ndi.mean(im, nuclei, idx))
                f[f"cell_{ch}_s{s}_{name}"] = np.asarray(ndi.mean(im, cells, idx))
    names = list(f)
    X = np.stack([np.asarray(f[n], float) for n in names], axis=1)
    return idx, np.nan_to_num(X), names
