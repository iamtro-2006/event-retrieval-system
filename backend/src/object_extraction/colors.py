"""Deterministic mask-only K-means in Lab; reuse the existing palette."""
import numpy as np
from src.color_retrieval.palette import rgb_to_lab, PALETTE_LAB, COLOR_NAMES


def extract_colors(rgb, mask, clusters=3, max_pixels=4096):
    from sklearn.cluster import KMeans
    pixels = np.asarray(rgb)[np.asarray(mask, dtype=bool)]
    if len(pixels) < 16:
        return 'unknown', [{'name': 'unknown', 'ratio': 1.0}]
    rng = np.random.default_rng(0)
    if len(pixels) > max_pixels:
        pixels = pixels[rng.choice(len(pixels), max_pixels, replace=False)]
    lab = rgb_to_lab(pixels)
    k = min(clusters, len(np.unique(pixels, axis=0)))
    model = KMeans(n_clusters=k, random_state=0, n_init=3).fit(lab)
    names = np.argmin(((model.cluster_centers_[:, None] - PALETTE_LAB[None]) ** 2).sum(-1), axis=1)
    totals = {}
    for index, count in enumerate(np.bincount(model.labels_, minlength=k)):
        name = COLOR_NAMES[names[index]].replace('grey', 'gray')
        totals[name] = totals.get(name, 0) + int(count)
    colors = [{'name': n, 'ratio': c / len(pixels)} for n, c in sorted(totals.items(), key=lambda pair: (-pair[1], pair[0]))]
    return colors[0]['name'], colors
