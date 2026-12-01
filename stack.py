"""Uploads as image stacks: plain images, Leica LAS X .lif files and zipped LAS X export folders.

Every upload becomes one Stack per image series, so analyses see the same thing whatever the source;
a plain image is a stack of one plane. Leica metadata (pixel size, z step, channel colours, objective)
comes from the same XML in both Leica sources.
"""
import logging
import re
import zipfile
import zlib
import xml.etree.ElementTree as ET
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path, PurePosixPath

import cv2
import numpy as np

from tracker import report

CHANNELS = {"blue": 0, "green": 1, "red": 2}  # BGR index of each stain colour
PLAIN_TYPES = [".tif", ".tiff", ".png", ".jpg", ".jpeg", ".bmp"]
STACK_TYPES = [".lif", ".zip"]
log = logging.getLogger(__name__)
_UM = {"m": 1e6, "um": 1.0, "µm": 1.0}
# LAS X export file names: <series>[_z<layer>][_ch<channel> | _overlay].tif
_EXPORT = re.compile(r"(?P<series>.+?)(?:_z(?P<z>\d+))?(?:_ch(?P<ch>\d+)|_overlay)?\.tiff?", re.I)


@dataclass(frozen=True)
class Stack:
    name: str                 # file stem, plus the series name when one upload holds several series
    planes: np.ndarray        # (z, y, x, 3) uint8 BGR; each Leica channel placed by its LUT colour
    px_um: float | None = None
    z_um: float | None = None
    objective: str | None = None
    na: float | None = None
    unused: tuple = ()        # LUT names of channels with no blue / green / red place
    missing: int = 0          # layers that could not be read (left black)
    z_offset: int = 0         # original 0-based index of planes[0] when sliced


def read_image(path):
    """BGR image from a file path (Unicode-safe), or None."""
    return cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_COLOR)


def load(path):
    """Stacks in one uploaded file; empty when it cannot be read."""
    reader = {".lif": _lif, ".zip": _export}.get(Path(path).suffix.lower())
    if reader:
        try:
            return reader(path)
        except Exception:  # corrupt or unexpected file: reported to the user as unreadable
            log.exception("Could not read %s", path)
            return []
    img = read_image(path)
    return [] if img is None else [Stack(Path(path).stem, img[None])]


def _leica(xml):
    """Metadata from a Leica image XML element (the .lif image node or an export's MetaData/<series>.xml)."""
    dims = {d.get("DimID"): d for d in xml.iter("DimensionDescription")}

    def step(dim_id):
        d = dims.get(dim_id)
        n = int(d.get("NumberOfElements")) if d is not None else 1
        return abs(float(d.get("Length"))) / (n - 1) * _UM[d.get("Unit")] if n > 1 else None

    objective = next((s for s in xml.iter("ATLConfocalSettingDefinition") if s.get("ObjectiveName")), None)
    return {"px_um": step("1"), "z_um": step("3"),
            "luts": [c.get("LUTName", "") for c in xml.iter("ChannelDescription")],
            "objective": " ".join(objective.get("ObjectiveName").split()) if objective is not None else None,
            "na": float(objective.get("NumericalAperture")) if objective is not None else None}


def _compose(name, channels, meta, missing=0):
    """Stack from per-channel (z, y, x) arrays of any integer depth, scaled to 8 bits by their dtype range."""
    planes = np.zeros((*channels[0].shape, 3), np.uint8)
    unused = []
    for data, lut in zip(channels, meta["luts"]):
        idx = CHANNELS.get(lut.lower())
        if idx is None:
            unused.append(lut)
            continue
        shift = max(data.dtype.itemsize * 8 - 8, 0)
        planes[..., idx] = np.maximum(planes[..., idx], (data >> shift).astype(np.uint8))
    return Stack(name, planes, meta["px_um"], meta["z_um"], meta["objective"], meta["na"], tuple(unused), missing)


def _fill(imgs):
    """Layers stacked into one array, unreadable ones (None) left black; also returns how many were unreadable."""
    ref = next(i for i in imgs if i is not None)
    return np.stack([np.zeros_like(ref) if i is None else i for i in imgs]), sum(i is None for i in imgs)


def _lif(path):
    import liffile  # only needed for .lif uploads
    stem, out = Path(path).stem, []
    with liffile.LifFile(path) as lif:
        images = [im for im in lif.images if {"Y", "X"} <= set(im.dims) <= {"Z", "C", "Y", "X"}]
        for i, im in enumerate(images, 1):
            report("stage_read_series", i=i, n=len(images), name=im.name)
            data, dims = im.asarray(), im.dims
            for d in "CZ":
                if d not in dims:
                    data, dims = data[None], (d, *dims)
            data = data.transpose([dims.index(d) for d in "CZYX"])
            name = stem if len(images) == 1 else f"{stem}_{im.name}"
            out.append(_compose(name, list(data), _leica(im.xml_element)))
    return out


def _export(path):
    """Series of a zipped LAS X export folder: per-channel TIFs (preferred) or RGB overlays per layer."""
    out = []
    with zipfile.ZipFile(path) as zf:
        names = set(zf.namelist())
        series = defaultdict(list)  # (folder, series) -> [(layer, channel or None, member)]
        for member in names:
            m = _EXPORT.fullmatch(PurePosixPath(member).name)
            if m and "MetaData" not in PurePosixPath(member).parts:
                key = (str(PurePosixPath(member).parent), m["series"])
                series[key].append((int(m["z"] or 0), None if m["ch"] is None else int(m["ch"]), member))
        per_folder = defaultdict(int)
        for folder, _ in series:
            per_folder[folder] += 1
        for (folder, name), files in sorted(series.items()):
            xml = str(PurePosixPath(folder, "MetaData", f"{name}.xml"))
            meta = _leica(ET.fromstring(zf.read(xml))) if xml in names else \
                {"px_um": None, "z_um": None, "luts": [], "objective": None, "na": None}
            label = PurePosixPath(folder).name or Path(path).stem
            label = Path(path).stem if len(series) == 1 else label if per_folder[folder] == 1 else f"{label}_{name}"
            layers = sorted({z for z, _, _ in files})
            channels = sorted({c for _, c, _ in files if c is not None})
            found = {(z, c): m for z, c, m in files}

            def read(key, flag):
                report("stage_read_layer", i=layers.index(key[0]) + 1, n=len(layers), name=label)
                try:  # a damaged or missing layer stays black instead of losing the series
                    return cv2.imdecode(np.frombuffer(zf.read(found[key]), np.uint8), flag)
                except (KeyError, zipfile.BadZipFile, zlib.error, EOFError):
                    return None

            if channels and len(meta["luts"]) > channels[-1]:
                filled = [_fill([read((z, c), cv2.IMREAD_UNCHANGED) for z in layers]) for c in channels]
                out.append(_compose(label, [f for f, _ in filled], {**meta, "luts": [meta["luts"][c] for c in channels]},
                                    sum(n for _, n in filled)))
            else:  # RGB overlays are already blue / green / red
                planes, missing = _fill([read((z, None), cv2.IMREAD_COLOR) for z in layers])
                out.append(Stack(label, planes, meta["px_um"], meta["z_um"], meta["objective"], meta["na"], (), missing))
    return out
