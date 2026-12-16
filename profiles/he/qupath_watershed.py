"""QuPath 0.5.0 WatershedCellDetection (brightfield H&E) in Python, with the parameters of
Lombardi et al., J Hepatol 2026 (supplementary methods p.21-22): Hematoxylin OD at 0.5 µm/px,
background radius 8 µm, median 1 µm, sigma 1.5 µm, threshold 0.1, max background 2, split by shape,
nucleus area 7-500 µm², cell expansion 2 µm, smoothed boundaries.

Follows qupath-core-processing/.../WatershedCellDetection.java (v0.5.0) step by step. QuPath's own
helpers (regional maxima, priority-queue watershed) and ImageJ's EDM.toWatershed are ported exactly
(see imagej_edm.py). On PanNuke liver tiles it finds the same nuclei as QuPath (F1 0.996, mean outline
IoU 0.95); outlines differ slightly because QuPath's polygon smoothing and simplification are approximated.
"""
from dataclasses import dataclass

import numpy as np
from scipy import ndimage as ndi
from skimage import draw, measure, morphology, segmentation, transform

from profiles.he import imagej_edm

# QuPath StainVector defaults ("H&E default")
H_DEFAULT = np.array([0.65, 0.70, 0.29])
E_DEFAULT = np.array([0.2159, 0.8012, 0.5581])
LAPLACE = np.array([[0, -1, 0], [-1, 4, -1], [0, -1, 0]], float)
DETECTION_UM = 0.5  # µm/px at which QuPath runs the detection ("requestedPixelSizeMicrons")


@dataclass(frozen=True)
class Params:
    background_radius: float = 8.0   # µm
    median_radius: float = 1.0       # µm
    sigma: float = 1.5               # µm
    threshold: float = 0.1           # Hematoxylin OD
    max_background: float = 2.0
    min_area: float = 7.0            # µm²
    max_area: float = 500.0          # µm²
    cell_expansion: float = 2.0      # µm
    split_by_shape: bool = True
    smooth_boundaries: bool = True


def stain_matrix(h=H_DEFAULT, e=E_DEFAULT):
    h = h / np.linalg.norm(h)
    e = e / np.linalg.norm(e)
    r = np.cross(h, e)
    return np.stack([h, e, r / np.linalg.norm(r)])


def deconvolve(rgb, stains=None, max_rgb=(255, 255, 255)):
    """QuPath colour deconvolution: OD = max(0, -log10(max(v,1)/max)) then OD @ inv(stains) -> H, E, residual."""
    stains = stain_matrix() if stains is None else stains
    od = np.maximum(0, -np.log10(np.maximum(rgb.astype(np.float64), 1) / np.asarray(max_rgb, float)))
    conc = od.reshape(-1, 3) @ np.linalg.inv(stains)
    return conc.reshape(*rgb.shape[:2], 3).astype(np.float32)


def resample(rgb, input_um, target_um=DETECTION_UM):
    """RGB at target_um µm/px, as QuPath reads a downsampled region: an exact 2x/3x/... downsample is the
    mean of each block, rounded half up (identical to QuPath on PanNuke); other factors use bilinear."""
    f = target_um / input_um
    k = int(round(f))
    if k >= 2 and abs(f - k) < 1e-6:
        h, w = (rgb.shape[0] // k) * k, (rgb.shape[1] // k) * k
        return np.floor(rgb[:h, :w].reshape(h // k, k, w // k, k, 3).mean((1, 3)) + 0.5).astype(np.uint8)
    if abs(f - 1) < 1e-6:
        return rgb
    return transform.rescale(rgb, 1 / f, order=1, channel_axis=-1, anti_aliasing=f > 1,
                             preserve_range=True).round().astype(np.uint8)


def _disk(r):
    """ImageJ RankFilters circular kernel (r^2 + 1 rule)."""
    n = int(np.floor(r + 1e-9))
    y, x = np.mgrid[-n:n + 1, -n:n + 1]
    return (x * x + y * y) <= r * r + 1


def _estimate_background(img, radius, max_background):
    """Opening by reconstruction; areas whose background exceeds max_background (and 2x radius around) are masked."""
    bg = ndi.minimum_filter(img, footprint=_disk(radius))
    mask = None
    if max_background > 0 and np.any(bg > max_background):
        mask = ndi.maximum_filter(bg > max_background, footprint=_disk(radius * 2))
        bg = np.where(mask, img.min(), bg)
    bg = morphology.reconstruction(np.minimum(bg, img), img, method="dilation")
    return bg, mask


def _log(img, sigma):
    """ImageJ blurGaussian + 3x3 Laplacian kernel (edges replicated)."""
    return ndi.convolve(ndi.gaussian_filter(img, sigma, mode="nearest", truncate=4.0), LAPLACE, mode="nearest")


def _regional_maxima(ip, threshold=0.001):
    """QuPath MorphologicalReconstruction.findRegionalMaxima (non-binary) + 4-connected labelling.

    Seeds are 3x3 local maxima >= threshold (image border excluded); pushed to -inf and reconstructed under
    the image, every dome above its saddle becomes one labelled region.
    """
    ip = ip.astype(np.float32)
    c = ip[1:-1, 1:-1]
    seed = c >= threshold
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            if dy or dx:
                seed &= c >= ip[1 + dy: ip.shape[0] - 1 + dy, 1 + dx: ip.shape[1] - 1 + dx]
    marker = ip.copy()
    marker[1:-1, 1:-1][seed] = ip.min() - 1
    rec = morphology.reconstruction(marker, ip, method="dilation")
    return measure.label(np.abs(ip - rec) > 0, connectivity=1)


def _watershed(ip, labels, min_threshold=0.0):
    """QuPath Watershed.doWatershed (4-connected): priority flood, highest value first, FIFO on ties.

    Pixels <= min_threshold are never flooded; a pixel touching two labels stays 0 and is not expanded from.
    """
    import heapq
    h, w = ip.shape
    v = ip.astype(np.float32).ravel()
    lab = labels.astype(np.int32).ravel().copy()
    queued = (v <= min_threshold) | (lab != 0)
    nb = np.zeros((h, w), bool)
    has = labels != 0
    nb[:, :-1] |= has[:, 1:]; nb[:, 1:] |= has[:, :-1]; nb[:-1, :] |= has[1:, :]; nb[1:, :] |= has[:-1, :]
    # FloatProcessor.getPixelValue is NaN outside the image (NaN != 0), so QuPath queues every border pixel
    # up front; one popped before a label reaches it is marked queued and never labelled.
    nb[0, :] = nb[-1, :] = nb[:, 0] = nb[:, -1] = True
    start = np.flatnonzero(nb.ravel() & ~queued)
    queued[start] = True
    heap = [(-float(v[i]), k, int(i)) for k, i in enumerate(start)]
    heapq.heapify(heap)
    cnt = len(heap)
    while heap:
        _, _, i = heapq.heappop(heap)
        y, x = divmod(i, w)
        last, conflict = 0, False
        for ok, j in ((x > 0, i - 1), (x < w - 1, i + 1), (y > 0, i - w), (y < h - 1, i + w)):
            if ok and lab[j] != 0:
                if last == 0:
                    last = lab[j]
                elif lab[j] != last:
                    conflict = True
                    break
        if conflict or last == 0:
            continue
        lab[i] = last
        for ok, j in ((y > 0, i - w), (x > 0, i - 1), (x < w - 1, i + 1), (y < h - 1, i + w)):
            if ok and not queued[j]:
                queued[j] = True
                cnt += 1
                heapq.heappush(heap, (-float(v[j]), cnt, j))
    return lab.reshape(h, w)


def _fill_holes_labels(labels):
    out = labels.copy()
    for r in measure.regionprops(labels):
        filled = ndi.binary_fill_holes(r.image)
        view = out[r.slice]
        view[filled & (view == 0)] = r.label
    return out


def _interp_polygon(pts, step):
    """ImageJ Roi.getInterpolatedPolygon(step, false) on a closed polygon: points every `step` along the outline."""
    closed = np.vstack([pts, pts[:1]])
    seg = np.hypot(*np.diff(closed, axis=0).T)
    total = seg.sum()
    if total <= 0:
        return pts
    t = np.arange(0, total, step)
    cum = np.concatenate([[0], np.cumsum(seg)])
    return np.stack([np.interp(t, cum, closed[:, 0]), np.interp(t, cum, closed[:, 1])], axis=1)


def _smooth_polygon(pts):
    """Interpolate at 1 px, smoothPolygonRoi (every 2nd point = mean of 3), interpolate at <= 2 px."""
    pts = _interp_polygon(pts, 1.0)
    n = len(pts)
    if n < 3:
        return pts
    idx = np.arange(0, n, 2)
    pts = (pts[(idx - 1) % n] + pts[idx] + pts[(idx + 1) % n]) / 3
    return _interp_polygon(pts, min(2.0, len(pts) * 0.1))


def upsample_labels(labels, shape, factor, smooth=True):
    """Labels at detection resolution -> `shape`: each object is traced, smoothed like QuPath's ROI, scaled
    by `factor` and filled, as QuPath rasterises its polygon objects at full resolution. Ids are kept."""
    if abs(factor - 1) < 1e-6 and not smooth:
        return labels.copy()
    out = np.zeros(shape, np.int32)
    for r in measure.regionprops(labels):
        y0, x0, _, _ = r.bbox
        cs = measure.find_contours(np.pad(r.image, 1).astype(float), 0.5)
        if not cs:
            continue
        c = max(cs, key=len)[:, ::-1] + [x0 - 1 + 0.5, y0 - 1 + 0.5]   # (x, y), pixel-corner convention
        if smooth:
            c = _smooth_polygon(c)
        c = c * factor  # no half-pixel shift: matched QuPath's centroids (mean offset ~0) and outlines best
        rr, cc = draw.polygon(c[:, 1], c[:, 0], shape)
        free = out[rr, cc] == 0
        out[rr[free], cc[free]] = r.label
    return out


def detect_lowres(work, p=Params(), stains=None):
    """Nuclei and cells (same ids) on an RGB image already at DETECTION_UM µm/px; also returns its H/E/residual OD."""
    hed = deconvolve(work, stains)
    det = hed[..., 0]
    px = 1.0 / DETECTION_UM
    bg_r, med_r, sigma = p.background_radius * px, p.median_radius * px, p.sigma * px
    min_a, max_a = p.min_area * px * px, p.max_area * px * px

    # 1) median, background subtraction (opening by reconstruction)
    fp = det.copy()
    if med_r > 0:
        fp = ndi.median_filter(fp, footprint=_disk(med_r), mode="nearest")
    bg_mask = None
    if bg_r > 0:
        bg, bg_mask = _estimate_background(fp, bg_r, p.max_background)
        fp = fp - bg
    to_measure = fp.copy()

    # 2) LoG + watershed from regional maxima -> over-segmented candidate regions
    log = _log(fp, sigma)
    bp_log = log > 0
    cand = _fill_holes_labels(_watershed(log, _regional_maxima(log, 0.001), 0.0))

    # 3) keep candidates with mean > threshold and outside the high-background mask
    idx = np.arange(cand.max() + 1)
    keep = np.asarray(ndi.mean(to_measure, cand, idx)) > p.threshold
    if bg_mask is not None:
        keep &= np.asarray(ndi.maximum(bg_mask, cand, idx)) == 0
    keep[0] = False
    bp = keep[cand]

    # 4) merge all: 3x3 dilate, AND with LoG > 0, fill holes, split by shape (ImageJ EDM watershed)
    bp = ndi.binary_dilation(bp, np.ones((3, 3), bool)) & bp_log
    if p.split_by_shape:
        bp = imagej_edm.to_watershed(ndi.binary_fill_holes(bp))

    # 5) boundary refinement (sigma > 1.5 px): LoG sigma 1 on the unfiltered detection channel
    if sigma > 1.5:
        bp = ndi.binary_erosion(bp, np.ones((3, 3), bool), border_value=1) | ((_log(det, 1.0) > 0) & bp)

    # 6) nuclei = filled 4-connected components, filtered by area and mean
    nuclei = _fill_holes_labels(measure.label(bp, connectivity=1))
    idx = np.arange(nuclei.max() + 1)
    area = np.bincount(nuclei.ravel(), minlength=len(idx))
    means = np.asarray(ndi.mean(to_measure, nuclei, idx))
    ok = (area >= min_a) & (area <= max_a) & (means >= p.threshold)
    ok[0] = False
    nuclei = segmentation.relabel_sequential(np.where(ok[nuclei], nuclei, 0))[0]

    # 7) cells: nucleus expanded by cell_expansion, ties split half-way (QuPath's EDM-limited watershed)
    cells = segmentation.expand_labels(nuclei, distance=p.cell_expansion * px) if p.cell_expansion > 0 else nuclei
    return nuclei, cells, hed
