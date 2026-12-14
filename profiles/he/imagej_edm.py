"""Port of ImageJ 1.54f EDM.toWatershed (MaximumFinder SEGMENTED, isEDM=true, tolerance 0.5).

QuPath's WatershedCellDetection uses this for "Split by shape". The code follows
ij/plugin/filter/MaximumFinder.java line by line (findMaxima -> getSortedMaxPoints ->
analyzeAndMarkMaxima -> make8bit -> cleanupMaxima -> watershedSegment -> watershedPostProcess),
including Java float32 arithmetic and the order in which pixels are visited, because the
segmentation lines depend on that order. The EDM itself is scipy's exact EDT (ImageJ's is a
near-exact two-pass approximation).
"""
import numpy as np
from scipy import ndimage as ndi

F = np.float32
SQRT2 = F(1.4142135624)
DX = (0, 1, 1, 1, 0, -1, -1, -1)
DY = (-1, -1, 0, 1, 1, 1, 0, -1)
MAXIMUM, LISTED, PROCESSED, MAX_AREA, EQUAL, MAX_POINT, ELIMINATED = 1, 2, 4, 8, 16, 32, 64


def _fate_table():
    table = [0] * 256
    for item in range(256):
        s = [(item >> i) & 1 == 1 for i in range(8)]
        for i in range(8):
            if s[(i + 4) % 8]:
                table[item] |= 1 << i
        for i in range(0, 8, 2):
            if s[i]:
                s[(i + 1) % 8] = True
                s[(i + 7) % 8] = True
        if sum(s[i] != s[(i + 1) % 8] for i in range(8)) >= 4:
            table[item] = 0
    return table


FATE = _fate_table()


def to_watershed(bp):
    """bp: bool array (foreground True). Returns bool array split by 1-px watershed lines.

    Each 8-connected particle is processed in its own crop (1 px of background around it, none beyond the
    image edge, which ImageJ does not treat as background), so the pure-Python loops only visit particles.
    Same result as one call on the whole image except for ties in the maxima sort order, which ImageJ breaks
    by pixel offset.
    """
    bp = np.asarray(bp, bool)
    out = np.zeros_like(bp)
    lab, n = ndi.label(bp, structure=np.ones((3, 3), bool))
    H, W = bp.shape
    for i, sl in enumerate(ndi.find_objects(lab), 1):
        y0, y1 = max(sl[0].start - 1, 0), min(sl[0].stop + 1, H)
        x0, x1 = max(sl[1].start - 1, 0), min(sl[1].stop + 1, W)
        part = lab[y0:y1, x0:x1] == i
        out[y0:y1, x0:x1] |= _whole(part)
    return out


def _whole(bp):
    h, w = bp.shape
    if not bp.any() or bp.all():
        return bp.copy()
    edm = ndi.distance_transform_edt(bp).astype(F)
    return bp & _find_maxima_segmented(edm, w, h)


def _find_maxima_segmented(edm, w, h, tolerance=0.5):
    ep = edm.ravel().tolist()                      # python floats hold float32 values exactly
    n = w * h
    gmin, gmax = F(edm.min()), F(edm.max())
    if not gmax > gmin:
        return np.ones((h, w), bool)
    off = (-w, -w + 1, 1, w + 1, w, w - 1, -1, -w - 1)

    def within(x, y, d):
        return (y > 0, x < w - 1 and y > 0, x < w - 1, x < w - 1 and y < h - 1,
                y < h - 1, x > 0 and y < h - 1, x > 0, x > 0 and y > 0)[d]

    def true_h(x, y):
        o = x + y * w
        v = F(ep[o])
        if x == 0 or y == 0 or x == w - 1 or y == h - 1 or v == 0:
            return v
        t = F(v + F(0.5) * SQRT2)
        ridge = False
        for d in range(4):
            v1, v2 = F(ep[o + off[d]]), F(ep[o + off[(d + 4) % 8]])
            if v >= v1 and v >= v2:
                ridge = True
                hh = F((v1 + v2) / F(2))
            else:
                hh = min(v1, v2)
            hh = F(hh + (F(1) if d % 2 == 0 else SQRT2))
            if t > hh:
                t = hh
        return t if ridge else v

    th = [F(0)] * n
    for y in range(h):
        for x in range(w):
            th[x + y * w] = true_h(x, y)

    # getSortedMaxPoints
    types = [0] * n
    maxp = []
    vfac = F(F(2e9) / F(gmax - gmin))
    for y in range(h):
        for x in range(w):
            i = x + y * w
            v = ep[i]
            if v == gmin:
                continue
            vt = th[i]
            inner = 0 < y < h - 1 and 0 < x < w - 1
            is_max = True
            for d in range(8):
                if inner or within(x, y, d):
                    j = i + off[d]
                    if ep[j] > v and th[j] > vt:
                        is_max = False
                        break
            if is_max:
                types[i] = MAXIMUM
                maxp.append((int(F(F(vt - gmin) * vfac)), i))
    maxp.sort()

    # analyzeAndMarkMaxima
    mse = F(F(1.1) * (SQRT2 / F(2)))
    tol = F(tolerance)
    plist = [0] * n
    for _, o0 in reversed(maxp):
        if types[o0] & PROCESSED:
            continue
        x0, y0 = o0 % w, o0 // w
        v0 = th[o0]
        while True:
            plist[0] = o0
            types[o0] |= EQUAL | LISTED
            ln, li = 1, 0
            sorting_error = False
            max_possible = True
            xe, ye, ne = float(x0), float(y0), 1
            while True:
                o = plist[li]
                x, y = o % w, o // w
                inner = 0 < y < h - 1 and 0 < x < w - 1
                for d in range(8):
                    o2 = o + off[d]
                    if (inner or within(x, y, d)) and not types[o2] & LISTED:
                        if ep[o2] <= 0:
                            continue
                        if types[o2] & PROCESSED:
                            max_possible = False
                            break
                        x2, y2 = x + DX[d], y + DY[d]
                        v2 = th[o2]
                        if v2 > F(v0 + mse):
                            max_possible = False
                            break
                        elif v2 >= F(v0 - tol):
                            if v2 > v0:
                                sorting_error = True
                                o0, v0, x0, y0 = o2, v2, x2, y2
                            plist[ln] = o2
                            ln += 1
                            types[o2] |= LISTED
                            if v2 == v0:
                                types[o2] |= EQUAL
                                xe += x2; ye += y2; ne += 1
                li += 1
                if li >= ln:
                    break
            if sorting_error:
                for k in range(ln):
                    types[plist[k]] = 0
                continue
            reset = ~(LISTED if max_possible else (LISTED | EQUAL))
            xe /= ne; ye /= ne
            best, nearest = 1e20, 0
            for k in range(ln):
                o = plist[k]
                types[o] &= reset
                types[o] |= PROCESSED
                if max_possible:
                    types[o] |= MAX_AREA
                    if types[o] & EQUAL:
                        x, y = o % w, o // w
                        d2 = (xe - x) ** 2 + (ye - y) ** 2
                        if d2 < best:
                            best, nearest = d2, k
            if max_possible:
                types[plist[nearest]] |= MAX_POINT
            break
    if not maxp:
        types = [PROCESSED | MAX_AREA] * n

    # make8bit (EDM: threshold 0.5, minValue 1)
    gmax_d, minv = float(gmax), 1.0
    offset = minv - (gmax_d - minv) * (1.0 / 253 / 2 - 1e-6)
    factor = 253 / (gmax_d - minv) if gmax_d != minv else float("inf")
    if factor > 1:
        factor = 1.0
    pix = [0] * n
    for i in range(n):
        raw = float(ep[i])
        if raw < 0.5:
            pix[i] = 0
        elif types[i] & MAX_AREA:
            pix[i] = 255
        else:
            v = 1 + int(np.floor((raw - offset) * factor + 0.5))
            pix[i] = 1 if v < 1 else (v if v <= 254 else 254)

    # cleanupMaxima
    for _, o0 in reversed(maxp):
        if types[o0] & (MAX_AREA | ELIMINATED):
            continue
        level = pix[o0]
        lo = level + 1
        plist[0] = o0
        types[o0] |= LISTED
        ln = last = 1
        saddle = False
        while not saddle and lo > 0:
            lo -= 1
            last = ln
            li = 0
            while True:
                o = plist[li]
                x, y = o % w, o // w
                inner = 0 < y < h - 1 and 0 < x < w - 1
                for d in range(8):
                    o2 = o + off[d]
                    if (inner or within(x, y, d)) and not types[o2] & LISTED:
                        if types[o2] & MAX_AREA or (types[o2] & ELIMINATED and pix[o2] >= lo):
                            saddle = True
                            break
                        elif pix[o2] >= lo and not types[o2] & ELIMINATED:
                            plist[ln] = o2
                            ln += 1
                            types[o2] |= LISTED
                if saddle:
                    break
                li += 1
                if li >= ln:
                    break
        for k in range(ln):
            types[plist[k]] &= ~LISTED
        for k in range(last):
            pix[plist[k]] = lo
            types[plist[k]] |= ELIMINATED

    _watershed_segment(pix, w, h)
    return (np.array(pix, np.int32) == 255).reshape(h, w)


def _watershed_segment(pix, w, h):
    hist = [0] * 256
    for v in pix:
        hist[v] += 1
    coords = [0] * (w * h - hist[0] - hist[255])
    level_start = [0] * 256
    highest, offset = 0, 0
    for v in range(1, 255):
        level_start[v] = offset
        offset += hist[v]
        if hist[v] > 0:
            highest = v
    level_off = [0] * (highest + 1)
    for i, v in enumerate(pix):
        if 0 < v < 255:
            coords[level_start[v] + level_off[v]] = i
            level_off[v] += 1
    seq = (7, 3, 1, 5, 0, 4, 2, 6)
    xmax, ymax = w - 1, h - 1

    def process_level(pas, start, npts):
        changed, unchanged = [], 0
        mask = 1 << pas
        for k in range(start, start + npts):
            o = coords[k]
            x, y = o % w, o // w
            idx = 0
            if y > 0 and pix[o - w] == 255: idx ^= 1
            if x < xmax and y > 0 and pix[o - w + 1] == 255: idx ^= 2
            if x < xmax and pix[o + 1] == 255: idx ^= 4
            if x < xmax and y < ymax and pix[o + w + 1] == 255: idx ^= 8
            if y < ymax and pix[o + w] == 255: idx ^= 16
            if x > 0 and y < ymax and pix[o + w - 1] == 255: idx ^= 32
            if x > 0 and pix[o - 1] == 255: idx ^= 64
            if x > 0 and y > 0 and pix[o - w - 1] == 255: idx ^= 128
            if FATE[idx] & mask == mask:
                changed.append(o)
            else:
                coords[start + unchanged] = o
                unchanged += 1
        for o in changed:
            pix[o] = 255
        return len(changed)

    for level in range(highest, 0, -1):
        remaining = hist[level]
        idle = 0
        while remaining > 0 and idle < 8:
            d = 0
            while True:
                nchg = process_level(seq[d % 8], level_start[level], remaining)
                remaining -= nchg
                if nchg > 0:
                    idle = 0
                d += 1
                if remaining <= 0:          # Java: remaining>0 && idle++<8 (short-circuit)
                    break
                go = idle < 8
                idle += 1
                if not go:
                    break
        if remaining > 0 and level > 1:
            nxt = level
            while True:
                nxt -= 1
                if not (nxt > 1 and hist[nxt] == 0):
                    break
            if nxt > 0:
                end = level_start[nxt] + hist[nxt]
                for k in range(level_start[level], level_start[level] + remaining):
                    o = coords[k]
                    x, y = o % w, o // w
                    add = x == 0 or y == 0 or x == w - 1 or y == h - 1
                    if not add:
                        for dd in range(8):
                            if pix[o + (-w, -w + 1, 1, w + 1, w, w - 1, -1, -w - 1)[dd]] == 0:
                                add = True
                                break
                    if add:
                        coords[end] = o
                        end += 1
                hist[nxt] = end - level_start[nxt]
