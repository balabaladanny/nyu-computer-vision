"""Run-length encoding exactly as specified on the competition page."""
import numpy as np


def encode_rle(mask: np.ndarray) -> str:
    """Convert a binary 2-D mask to zero-based, row-major RLE."""
    mask = np.asarray(mask, dtype=bool)
    if mask.ndim != 2:
        raise ValueError("mask must be a 2-D array")
    flat = mask.ravel(order="C")
    edges = np.flatnonzero(np.diff(np.concatenate(([False], flat, [False]))))
    return " ".join(f"{start} {end - start}" for start, end in edges.reshape(-1, 2))


def decode_rle(rle: str, shape: tuple) -> np.ndarray:
    """Convert RLE to a binary mask; shape is (height, width)."""
    if len(shape) != 2 or any(
        not isinstance(n, (int, np.integer)) or n <= 0 for n in shape
    ):
        raise ValueError("shape must contain two positive integers")
    flat = np.zeros(int(shape[0]) * int(shape[1]), dtype=bool)
    values = [int(v) for v in rle.split()]
    if len(values) % 2:
        raise ValueError("RLE must contain start/length pairs")
    previous_end = 0
    for start, length in zip(values[::2], values[1::2]):
        end = start + length
        if start < previous_end or length <= 0 or end > flat.size:
            raise ValueError("Invalid, overlapping, unsorted, or out-of-bounds run")
        flat[start:end] = True
        previous_end = end
    return flat.reshape(shape, order="C")


def labels_to_rles(label_map: np.ndarray, prefix: str) -> dict:
    """Convert positive instance labels to cell-ID/RLE entries (IVP / EXP)."""
    label_map = np.asarray(label_map)
    if label_map.ndim != 2 or not np.issubdtype(label_map.dtype, np.integer):
        raise ValueError("label_map must be a 2-D integer array")
    if np.any(label_map < 0):
        raise ValueError("Use 0 for background and positive labels for cells")
    out = {}
    labels = np.unique(label_map[label_map > 0])
    for n, label in enumerate(labels, start=1):
        out[f"{prefix}_{n:06d}"] = encode_rle(label_map == label)
    return out


def labels_to_rles_with_map(label_map: np.ndarray, prefix: str):
    """Same as labels_to_rles but also returns {label_value: cell_id}."""
    label_map = np.asarray(label_map)
    out, id_of = {}, {}
    labels = np.unique(label_map[label_map > 0])
    for n, label in enumerate(labels, start=1):
        cid = f"{prefix}_{n:06d}"
        out[cid] = encode_rle(label_map == label)
        id_of[int(label)] = cid
    return out, id_of


def rles_to_layers(instances: dict, shape: tuple):
    """Decode a {cell_id: rle} dict into non-overlapping integer label layers.

    Returns (layers, ids) where layers is a list of int32 label maps and ids is
    the list of cell ids; instance k (1-based label k) lives in exactly one
    layer.  Overlapping instances are pushed to later layers so that pixel
    counts are exact for every instance.
    """
    ids = list(instances.keys())
    layers = [np.zeros(shape, dtype=np.int32)]
    for k, cid in enumerate(ids, start=1):
        m = decode_rle(instances[cid], shape)
        placed = False
        for layer in layers:
            if not np.any(layer[m]):
                layer[m] = k
                placed = True
                break
        if not placed:
            layer = np.zeros(shape, dtype=np.int32)
            layer[m] = k
            layers.append(layer)
    return layers, ids
