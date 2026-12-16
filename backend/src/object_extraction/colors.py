"""Dominant object colors from a mask-only histogram in the shared Lab palette."""

import numpy as np

from src.color_retrieval.palette import COLOR_NAMES, PALETTE_LAB, rgb_to_lab


def _masked_pixels(rgb, mask):
    """Crop to all foreground components, preserving row-major pixel order."""
    rows = np.flatnonzero(mask.any(axis=1))
    if not rows.size:
        return np.empty((0, 3), dtype=rgb.dtype)
    y = slice(rows[0], rows[-1] + 1)
    cols = np.flatnonzero(mask[y].any(axis=0))
    x = slice(cols[0], cols[-1] + 1)
    return rgb[y, x][mask[y, x]]


def extract_colors(rgb, mask, max_colors=3, max_pixels=4096):
    if max_colors < 1 or max_pixels < 1:
        raise ValueError("Color and pixel limits must be positive")
    pixels = _masked_pixels(np.asarray(rgb), np.asarray(mask, dtype=bool))
    if len(pixels) < 16:
        return "unknown", [{"name": "unknown", "ratio": 1.0}]
    if len(pixels) > max_pixels:
        rng = np.random.default_rng(0)
        pixels = pixels[rng.choice(len(pixels), max_pixels, replace=False)]

    lab = rgb_to_lab(pixels)
    # Squared Lab distances without materializing a pixels x colors x 3 array.
    distances = np.sum(PALETTE_LAB ** 2, axis=1) - 2 * (lab @ PALETTE_LAB.T)
    counts = np.bincount(distances.argmin(axis=1), minlength=len(COLOR_NAMES))
    ranked = (
        (int(count), name.replace("grey", "gray"))
        for name, count in zip(COLOR_NAMES, counts) if count
    )
    top = sorted(ranked, key=lambda pair: (-pair[0], pair[1]))[:max_colors]
    total = sum(count for count, _ in top)
    colors = [{"name": name, "ratio": count / total} for count, name in top]
    return colors[0]["name"], colors
