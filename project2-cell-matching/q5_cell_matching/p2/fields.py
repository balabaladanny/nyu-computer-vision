"""Group regions whose in-vivo images are crops of the same field, with pixel offsets."""
import numpy as np, cv2


def _prep(img):
    x = img.astype(np.float32); return (x - x.mean()) / (x.std() + 1e-6)


def match_offset(a, b, frac=0.6):
    """Offset (ox, oy) such that b pixel (x, y) corresponds to a pixel (x + ox, y + oy); NCC score."""
    a, b = _prep(a), _prep(b)
    h, w = b.shape; ch, cw = int(h * frac), int(w * frac); y0, x0 = (h - ch) // 2, (w - cw) // 2
    tmpl = b[y0:y0 + ch, x0:x0 + cw]
    if tmpl.shape[0] > a.shape[0] or tmpl.shape[1] > a.shape[1]:
        return None, 0.0
    res = cv2.matchTemplate(a, tmpl, cv2.TM_CCOEFF_NORMED)
    py, px = np.unravel_index(res.argmax(), res.shape)
    return (int(px - x0), int(py - y0)), float(res.max())


def group_fields(images: dict, thr=0.9):
    """images: {sample_id: invivo array}. Returns {sample_id: (field_id, (ox, oy))} where offsets map
    region pixels into the field's reference frame (reference region has offset (0, 0))."""
    out = {}; refs = []   # refs: list of (field_id, sample_id, image)
    for sid, img in images.items():
        best = None
        for fid, rsid, rimg in refs:
            off, sc = match_offset(rimg, img)
            if off is None:
                off2, sc2 = match_offset(img, rimg)
                if off2 is not None:
                    off, sc = (-off2[0], -off2[1]), sc2
            if off is not None and sc > thr and (best is None or sc > best[2]):
                best = (fid, off, sc)
        if best is None:
            fid = len(refs); refs.append((fid, sid, img)); out[sid] = (fid, (0, 0))
        else:
            out[sid] = (best[0], best[1])
    return out
