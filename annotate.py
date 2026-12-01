import cv2
import numpy as np
from config import get_config

_FONT = cv2.FONT_HERSHEY_SIMPLEX


def draw_labels(img, labels, above=False):
    """Draw outlined ID labels on a BGR image, in place.

    Args:
        img: BGR numpy array
        labels: iterable of (text, (x, y))
        above: False centres each label on its point; True places it just above the point
    """
    cfg = get_config()["annotation"]
    scale = max(img.shape[:2]) / 1000 * cfg["font_scale_per_1000px"]
    thickness = max(1, round(scale * 2))
    for text, (x, y) in labels:
        text = str(text)
        (w, h), _ = cv2.getTextSize(text, _FONT, scale, thickness)
        org = (int(x - w / 2), int(y - h / 2) if above else int(y + h / 2))
        cv2.putText(img, text, org, _FONT, scale, (0, 0, 0), thickness + 2, cv2.LINE_AA)
        cv2.putText(img, text, org, _FONT, scale, tuple(cfg["label_color"]), thickness, cv2.LINE_AA)
    return img


def contour_records(contours, prefix):
    """One record per contour, located at its mean contour point; IDs are prefix + 1-based index."""
    records = []
    for n, c in enumerate(contours, start=1):
        x, y = np.mean(c, axis=0).astype(np.int32)[0]
        records.append({"cell_id": f"{prefix}{n}", "x": int(x), "y": int(y), "area_px": float(cv2.contourArea(c))})
    return records


def draw_contours(img, contours, records, flagged=()):
    """Copy of img with each contour outlined and labelled with its cell_id.

    Contours whose index is in flagged are outlined in the configured flag colour instead of white.
    """
    flag_color = tuple(get_config()["annotation"]["flag_color"])
    out = img.copy()
    labels = []
    for i, (c, record) in enumerate(zip(contours, records)):
        cv2.drawContours(out, [c], -1, flag_color if i in flagged else (255, 255, 255), 5)
        bx, by, bw, _ = cv2.boundingRect(c)
        labels.append((record["cell_id"], (bx + bw / 2, by)))
    return draw_labels(out, labels, above=True)


def _stretch(planes):
    """8-bit display copy of a z-stack with each channel stretched to its brightest 0.3% over all layers."""
    top = np.percentile(planes.reshape(-1, planes.shape[-1])[::7], 99.7, axis=0)
    return np.clip(planes * (255 / np.maximum(top, 1)), 0, 255).astype(np.uint8)


def depth_coded(planes, channel, z_um, z_offset=0):
    """Max projection of one channel with each layer coloured by its depth (turbo colour map), above a depth scale."""
    colours = cv2.applyColorMap(np.linspace(0, 255, len(planes)).astype(np.uint8)[:, None], cv2.COLORMAP_TURBO)
    layers = _stretch(planes[..., channel:channel + 1]).astype(np.float32) / 255
    out = (layers * colours.astype(np.float32)[:, None]).max(axis=0).astype(np.uint8)  # (z,y,x,1)*(z,1,1,3)
    h, w = out.shape[:2]
    bar_h = max(h // 25, 12)
    bar = cv2.resize(colours.transpose(1, 0, 2), (w, bar_h), interpolation=cv2.INTER_NEAREST)
    shallowest = f"{z_offset * z_um:.0f} um" if z_um else f"z{z_offset}"
    deepest = f"{(z_offset + len(planes) - 1) * z_um:.0f} um" if z_um else f"z{z_offset + len(planes) - 1}"
    scale = np.full((bar_h * 2, w, 3), 255, np.uint8)
    for text, x, align in ((shallowest, 4, 0), (deepest, w - 4, 1)):
        (tw, th), _ = cv2.getTextSize(text, _FONT, bar_h / 25, 1)
        cv2.putText(scale, text, (x - align * tw, bar_h + th // 2), _FONT, bar_h / 25, (0, 0, 0), 1, cv2.LINE_AA)
    return np.vstack([out, bar, scale])


def orthogonal(planes, z_scale, z):
    """Orthogonal views through the image centre: XY at layer z, XZ below it and YZ to its right, with depth drawn
    z_scale px per layer (z step ÷ pixel size, so true to scale) and yellow lines where the views cross."""
    shown = _stretch(planes)
    n, h, w = shown.shape[:3]
    y, x, depth = h // 2, w // 2, max(round(n * z_scale), n)
    xy = shown[z].copy()
    xz = cv2.resize(shown[:, y], (w, depth), interpolation=cv2.INTER_NEAREST)
    yz = cv2.resize(shown[:, :, x].transpose(1, 0, 2), (depth, h), interpolation=cv2.INTER_NEAREST)
    zc, gap, yellow = int((z + 0.5) * depth / n), max(w // 200, 3), (0, 255, 255)
    for img, row, col in ((xy, y, x), (xz, zc, x), (yz, y, zc)):
        cv2.line(img, (0, row), (img.shape[1], row), yellow, 1)
        cv2.line(img, (col, 0), (col, img.shape[0]), yellow, 1)
    out = np.full((h + gap + depth, w + gap + depth, 3), 255, np.uint8)
    out[:h, :w], out[h + gap:, :w], out[:h, w + gap:] = xy, xz, yz
    return out
