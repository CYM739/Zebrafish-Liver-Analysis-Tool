"""Hepatocyte nuclear phenotypes on H&E, by rules on the detected nuclei (no trained model):

* hepatocyte nuclei: nuclei at least hep_min_area_um2 in area and not elongated (eccentricity at most
  hep_max_eccentricity); this leaves out lymphocytes, the elongated nuclei of endothelial cells and, in
  zebrafish, the nucleated red blood cells. They are the denominator of every rate.
* karyomegaly: a hepatocyte nucleus whose equivalent diameter is at least karyo_diameter_factor times that of
  the reference nucleus: the median hepatocyte nucleus of the image, or karyo_ref_area_um2 when set (enter the
  control median, from the summary of a control run, so that disease images are measured against controls).
* bi- / tri- / multinucleated hepatocytes: hepatocyte nuclei at most multi_gap_um apart (edge to edge), with no
  unstained gap (sinusoid, lumen) on the line between them, grouped; a group spanning more than
  multi_max_span_um is crowding, not one cell, and is not counted. Hepatocyte membranes are rarely visible on
  H&E, so these are candidates; a section also shows only some of a cell's nuclei, so counts are low.
* mitotic figures: nuclei much darker than the image's median hepatocyte nucleus (mean hematoxylin OD at
  least mitosis_h_ratio times its) with uneven staining inside (standard deviation of hematoxylin OD within
  the nucleus at least mitosis_h_std_ratio times that median). On NuCLS breast-cancer
  nuclei this rule finds about half of the mitotic figures, with about as many false ones (tumour nuclei,
  lymphocytes, apoptotic bodies); in tissue where mitoses are rare most candidates will be false, so the
  candidates are shown as crops to confirm by eye.
"""
import numpy as np
from scipy import ndimage as ndi
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from skimage import segmentation
from skimage.measure import regionprops

from profiles.he import qupath_watershed as qw

# Outline colours (BGR)
COLORS = {"other": (150, 150, 150), "hepatocyte": (230, 200, 60), "karyomegaly": (230, 60, 230),
          "binucleate": (60, 220, 230), "trinucleate": (0, 140, 255), "multinucleate": (0, 90, 160),
          "mitosis": (40, 40, 230)}
GROUP_KIND = {2: "binucleate", 3: "trinucleate"}  # 4 or more: "multinucleate"


def measure(rgb, nuc, px_um):
    """Per-nucleus measurements: list of dicts (label, centroid, area_um2, diameter_um, eccentricity, solidity,
    hematoxylin OD mean and standard deviation)."""
    h = qw.deconvolve(rgb)[..., 0]
    a_um2 = px_um ** 2
    rows = []
    for r in regionprops(nuc, intensity_image=h):
        vals = h[r.slice][r.image]
        rows.append({"label": r.label, "cy": r.centroid[0], "cx": r.centroid[1], "area_um2": r.area * a_um2,
                     "diameter_um": r.equivalent_diameter_area * px_um, "eccentricity": float(r.eccentricity),
                     "solidity": float(r.solidity), "h_od": float(vals.mean()), "h_std": float(vals.std())})
    return rows


def _touching_pairs(labels):
    pairs = set()
    for a, b in ((labels[:, :-1], labels[:, 1:]), (labels[:-1, :], labels[1:, :])):
        m = (a != b) & (a > 0) & (b > 0)
        pairs.update(zip(np.minimum(a[m], b[m]).tolist(), np.maximum(a[m], b[m]).tolist()))
    return pairs


def _gap_on_line(p, q, nuc, background):
    """Whether the straight line between centroids p and q crosses unstained background outside nuclei."""
    n = int(max(abs(q[0] - p[0]), abs(q[1] - p[1]))) + 1
    rr = np.clip(np.round(np.linspace(p[0], q[0], n)).astype(int), 0, nuc.shape[0] - 1)
    cc = np.clip(np.round(np.linspace(p[1], q[1], n)).astype(int), 0, nuc.shape[1] - 1)
    out = nuc[rr, cc] == 0
    return bool((background[rr, cc] & out).any())


def nucleus_groups(rows, hep, nuc, background, px_um, gap_um, max_span_um):
    """{label: (group id, group size)} for hepatocyte nuclei in groups of 2 or more (see module doc)."""
    ids = [r["label"] for r in rows if hep[r["label"]]]
    if len(ids) < 2:
        return {}
    keep = np.zeros(nuc.max() + 1, bool)
    keep[ids] = True
    grown = segmentation.expand_labels(np.where(keep[nuc], nuc, 0), distance=gap_um / px_um / 2)
    at = {r["label"]: (r["cy"], r["cx"]) for r in rows}
    edges = [(a, b) for a, b in _touching_pairs(grown) if not _gap_on_line(at[a], at[b], nuc, background)]
    if not edges:
        return {}
    idx = {v: i for i, v in enumerate(ids)}
    e = np.array([(idx[a], idx[b]) for a, b in edges])
    graph = coo_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), shape=(len(ids), len(ids)))
    _, comp = connected_components(graph, directed=False)
    sizes = np.bincount(comp)
    groups = {}
    for c in np.flatnonzero(sizes >= 2):
        members = [ids[i] for i in np.flatnonzero(comp == c)]
        pts = np.array([at[m] for m in members])
        span = np.sqrt(((pts[:, None] - pts[None]) ** 2).sum(-1)).max() * px_um
        if span <= max_span_um:
            groups.update({m: (int(c) + 1, len(members)) for m in members})
    return groups


def analyse(rgb, nuc, px_um, cfg, tissue_od_threshold):
    """Phenotype of every nucleus: (rows with flags added, summary, colour key per label)."""
    rows = measure(rgb, nuc, px_um)
    hep = np.zeros(nuc.max() + 1, bool)
    for r in rows:
        hep[r["label"]] = r["area_um2"] >= cfg["hep_min_area_um2"] and r["eccentricity"] <= cfg["hep_max_eccentricity"]
    hep_rows = [r for r in rows if hep[r["label"]]]
    median_area = float(np.median([r["area_um2"] for r in hep_rows])) if hep_rows else None
    median_h = float(np.median([r["h_od"] for r in hep_rows])) if hep_rows else None
    ref_area = cfg["karyo_ref_area_um2"] or median_area
    ref_diameter = 2 * np.sqrt(ref_area / np.pi) if ref_area else None

    od = -np.log10(np.maximum(rgb.astype(np.float32), 1) / 255).sum(axis=2)
    background = ndi.gaussian_filter(od, 1) < tissue_od_threshold
    groups = nucleus_groups(rows, hep, nuc, background, px_um, cfg["multi_gap_um"], cfg["multi_max_span_um"])

    kind = {}
    for r in rows:
        lab = r["label"]
        r["hepatocyte"] = bool(hep[lab])
        r["h_ratio"] = r["h_od"] / median_h if median_h else None
        r["h_std_ratio"] = r["h_std"] / median_h if median_h else None
        r["karyomegaly"] = bool(hep[lab] and ref_diameter and r["diameter_um"] >= cfg["karyo_diameter_factor"] * ref_diameter)
        g, size = groups.get(lab, (0, 1))
        r["nuclei_group"], r["group_size"] = g, size
        r["mitosis_candidate"] = bool(r["h_ratio"] is not None and r["area_um2"] >= cfg["mitosis_min_area_um2"]
                                      and r["h_ratio"] >= cfg["mitosis_h_ratio"]
                                      and r["h_std_ratio"] >= cfg["mitosis_h_std_ratio"])
        kind[lab] = ("mitosis" if r["mitosis_candidate"] else "karyomegaly" if r["karyomegaly"]
                     else GROUP_KIND.get(size, "multinucleate") if size > 1
                     else "hepatocyte" if r["hepatocyte"] else "other")

    sizes = {}
    for g, size in groups.values():
        sizes[g] = size
    n_by_size = np.bincount(list(sizes.values()), minlength=5)
    n_hep = len(hep_rows)
    # hepatocytes = hepatocyte nuclei, counting each group of nuclei once
    n_cells = n_hep - sum(s - 1 for s in sizes.values())
    n_karyo = sum(r["karyomegaly"] for r in rows)
    n_mit = sum(r["mitosis_candidate"] for r in rows)
    per_1000 = lambda n: round(1000 * n / n_cells, 2) if n_cells else None
    summary = {
        "n_nuclei": len(rows), "n_hepatocyte_nuclei": n_hep, "n_hepatocytes": n_cells,
        "median_hepatocyte_nuclear_area_um2": round(median_area, 2) if median_area else None,
        "karyomegaly_reference_area_um2": round(ref_area, 2) if ref_area else None,
        "n_karyomegaly": n_karyo, "karyomegaly_percent": round(100 * n_karyo / n_hep, 2) if n_hep else None,
        "n_binucleate": int(n_by_size[2]),
        "binucleate_percent": round(float(100 * n_by_size[2] / n_cells), 2) if n_cells else None,
        "n_trinucleate": int(n_by_size[3]), "trinucleate_per_1000": per_1000(int(n_by_size[3])),
        "n_multinucleate_4plus": int(n_by_size[4:].sum()),
        "n_mitosis_candidates": n_mit, "mitosis_candidates_per_1000": per_1000(n_mit),
    }
    return rows, summary, kind


def overlay(bgr, nuc, kind):
    """Nucleus outlines coloured by phenotype (COLORS)."""
    out = bgr.copy()
    edges = segmentation.find_boundaries(nuc, mode="inner")
    ids = np.where(edges, nuc, 0)
    width = max(1, round(max(nuc.shape) / 1500))
    if width > 1:
        ids = ndi.grey_dilation(ids, size=(width, width))
        edges = ids > 0
    lut = np.zeros((nuc.max() + 1, 3), np.uint8)
    for lab, k in kind.items():
        lut[lab] = COLORS[k]
    out[edges] = lut[ids[edges]]
    return out


def crop(bgr_overlay, cy, cx, half):
    """Square crop (2*half px) of the overlay around (cy, cx), padded white at the image edge."""
    pad = np.pad(bgr_overlay, ((half, half), (half, half), (0, 0)), constant_values=255)
    cy, cx = int(round(cy)) + half, int(round(cx)) + half
    return pad[cy - half:cy + half, cx - half:cx + half].copy()
