"""Convert public H&E nucleus datasets (HuggingFace parquet mirrors) into tile folders (see tilesets.py). Tiles
keep each dataset's own classes; tilesets.CLASS_MAP maps them to the paper's three when training.

| dataset | tissue | download | licence |
|---|---|---|---|
| pannuke | 19 organs (liver: tissue 9) | RationAI/PanNuke data/fold{1,2,3}-*.parquet | CC BY-NC-SA 4.0 |
| conic   | colon (Lizard, 20x)  | MedOtter/CoNIC2022 data/train-*.parquet | CC BY-NC-SA 4.0 |
| monusac | breast, kidney, lung, prostate | RationAI/MoNuSAC data/{train,test}-*.parquet | CC BY-NC-SA 4.0 |
| nucls   | breast (TCGA)        | MedOtter/NuCLS data/train-*.parquet | CC0 1.0 |
| puma    | melanoma             | MedOtter/PUMA data/train-*.parquet + 01_training_dataset_geojson_nuclei.zip | CC0 1.0 |

A classifier trained on any CC BY-NC-SA set is for non-commercial use only, so models stay in models/.

Usage: python scripts/he/datasets.py <dataset> <out dir> <parquet> [<parquet> ...] [--geojson <zip>] [--tissue 9]
"""
import io
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parent))
import tilesets  # noqa: E402

# Each dataset's own classes, by the code stored in <stem>_cls.npy (tilesets.CLASS_MAP maps them to the paper's)
CODES = {
    "pannuke": {1: "neoplastic", 2: "inflammatory", 3: "connective", 4: "dead", 5: "epithelial"},  # category + 1
    "conic": {1: "neutrophil", 2: "epithelial", 3: "lymphocyte", 4: "plasma", 5: "eosinophil", 6: "connective"},
    "monusac": {1: "ambiguous", 2: "epithelial", 3: "lymphocyte", 4: "macrophage", 5: "neutrophil"},  # + 1
    "nucls": {1: "tumor", 2: "fibroblast", 3: "lymphocyte", 4: "plasma_cell", 5: "macrophage", 6: "mitotic_figure",
              7: "vascular_endothelium", 8: "myoepithelium", 9: "apoptotic_body", 10: "neutrophil",
              11: "ductal_epithelium", 12: "eosinophil", 99: "unlabeled"},  # mask R channel
    "puma": {1: "lymphocyte", 2: "tumor", 3: "stroma", 4: "plasma_cell", 5: "histiocyte", 6: "melanophage",
             7: "endothelium", 8: "epithelium", 9: "neutrophil", 10: "apoptosis"},  # geojson nuclei_<name>
}
LICENCE = {"pannuke": "CC BY-NC-SA 4.0", "conic": "CC BY-NC-SA 4.0", "monusac": "CC BY-NC-SA 4.0",
           "nucls": "CC0 1.0", "puma": "CC0 1.0"}


def _img(cell, mode=None):
    im = Image.open(io.BytesIO(cell["bytes"]))
    return np.array(im.convert(mode) if mode else im)


def _rows(parquets, columns=None):
    import pyarrow.parquet as pq
    for f in parquets:
        pf = pq.ParquetFile(f)
        for g in range(pf.num_row_groups):
            yield from pf.read_row_group(g, columns=columns).to_pylist()


def _from_masks(rgb_shape, masks, labels):
    """Instance and class-code maps from one mask per nucleus; codes are the 0-based categories + 1."""
    inst = np.zeros(rgb_shape[:2], np.int32)
    cls = np.zeros(rgb_shape[:2], np.uint8)
    for i, (m, c) in enumerate(zip(masks, labels), 1):
        inst[m] = i
        cls[m] = c + 1
    return inst, cls


def pannuke(parquets, out, tissue=9):
    k = 0
    for r in _rows(parquets):
        if r["tissue"] != tissue:
            continue
        rgb = _img(r["image"], "RGB")
        inst, cls = _from_masks(rgb.shape, (_img(m) > 0 for m in r["instances"]), r["categories"])
        tilesets.save_tile(out, f"liver_{k:04d}" if tissue == 9 else f"tile_{k:04d}", rgb, inst, cls)
        k += 1
    return {"pixel_um": 0.25, "match": "iou", "tissue": tissue}


def monusac(parquets, out):
    # MoNuSAC does not give the scan resolution; its tiles are 40x, so 0.25 µm/px as for the other 40x sets
    k = 0
    for r in _rows(parquets):
        rgb = _img(r["image"], "RGB")
        if min(rgb.shape[:2]) < 32:
            continue
        inst, cls = _from_masks(rgb.shape, (_img(m) > 0 for m in r["instances"]), r["categories"])
        tilesets.save_tile(out, f"tile_{k:04d}", rgb, inst, cls)
        k += 1
    return {"pixel_um": 0.25, "match": "iou"}


def conic(parquets, out):
    for r in _rows(parquets, ["image", "inst_map", "class_map", "patch_id"]):
        inst = _img(r["inst_map"]).astype(np.int32)
        tilesets.save_tile(out, f"tile_{r['patch_id']:04d}", _img(r["image"], "RGB"), inst,
                           _img(r["class_map"]) * (inst > 0))
    return {"pixel_um": 0.5, "match": "iou"}


def nucls(parquets, out):
    for k, r in enumerate(_rows(parquets, ["image", "mask"])):
        m = _img(r["mask"])
        nucleus = (m[..., 0] >= 1) & (m[..., 0] <= 99)
        inst = np.where(nucleus, m[..., 2], 0).astype(np.int32)
        tilesets.save_tile(out, f"tile_{k:04d}", _img(r["image"], "RGB"), inst, np.where(nucleus, m[..., 0], 0))
    # Most NuCLS nuclei are bounding boxes, so detected nuclei are matched by centroid (tilesets.match_centroid)
    return {"pixel_um": 0.2, "match": "centroid"}


def puma(parquets, out, geojson):
    import zipfile
    z = zipfile.ZipFile(geojson)
    shapes = {Path(n).name.removesuffix("_nuclei.geojson"): n for n in z.namelist() if n.endswith(".geojson")}
    code = {n: c for c, n in CODES["puma"].items()}
    mpp = []
    for r in _rows(parquets, ["case_id", "image", "mpp"]):
        rgb = _img(r["image"], "RGB")
        inst_im = Image.new("I", rgb.shape[1::-1], 0)
        cls_im = Image.new("L", rgb.shape[1::-1], 0)
        di, dc = ImageDraw.Draw(inst_im), ImageDraw.Draw(cls_im)
        for i, f in enumerate(json.loads(z.read(shapes[r["case_id"]]))["features"], 1):
            name = f["properties"]["classification"]["name"].removeprefix("nuclei_")
            g = f["geometry"]
            for poly in ([g["coordinates"]] if g["type"] == "Polygon" else g["coordinates"]):
                ring = [tuple(p) for p in poly[0]]
                if len(ring) >= 3:
                    di.polygon(ring, fill=i)
                    dc.polygon(ring, fill=code[name])
        tilesets.save_tile(out, r["case_id"].removeprefix("training_set_"), rgb, np.array(inst_im, np.int32),
                           np.array(cls_im, np.uint8))
        mpp.append(r["mpp"])
    return {"pixel_um": round(float(np.median(mpp)), 4), "match": "iou"}


def main(args):
    name, out = args[0], Path(args[1])
    opt = {a.lstrip("-"): args[i + 1] for i, a in enumerate(args) if a.startswith("--")}
    parquets = [a for i, a in enumerate(args[2:], 2) if not a.startswith("--") and not args[i - 1].startswith("--")]
    out.mkdir(parents=True, exist_ok=True)
    if name == "pannuke":
        m = pannuke(parquets, out, int(opt.get("tissue", 9)))
    elif name == "puma":
        m = puma(parquets, out, opt["geojson"])
    else:
        m = {"conic": conic, "monusac": monusac, "nucls": nucls}[name](parquets, out)
    tilesets.write_meta(out, dataset=name, classes=CODES[name], licence=LICENCE[name],
                        source=[Path(p).name for p in parquets], **m)
    n = np.zeros(256, int)
    k = 0
    for _, _, inst, cls in tilesets.tiles(out):
        for c in tilesets.gt_classes(inst, cls).values():
            n[c] += 1
        k += 1
    print(f"{name}: {k} tiles, nuclei {dict((CODES[name].get(c, c), int(n[c])) for c in np.flatnonzero(n))}")


if __name__ == "__main__":
    if len(sys.argv) < 4:
        sys.exit(__doc__)
    main(sys.argv[1:])
