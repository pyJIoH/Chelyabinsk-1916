"""Projection of breath emitted from the animated muzzles and faces, and restrained optical finishing."""

from pathlib import Path
from functools import lru_cache
import numpy as np, cv2 as cv

W, H = 3840, 2160
base = Path("ultra/post")


@lru_cache(None)
def jets(k):
    with np.load(base / "breath.npz") as data:
        return data[k]


def vapour(im, opacity):
    ty, tx = np.nonzero(opacity > 0.0017)
    if not len(ty):
        return
    y0, y1 = max(0, min(ty) - 1), min(H // 3, max(ty) + 2)
    x0, x1 = max(0, min(tx) - 1), min(W // 3, max(tx) + 2)
    mask = cv.resize(np.clip(opacity[y0:y1, x0:x1], 0, 0.35), None, fx=3, fy=3)
    out = im[y0 * 3 : y1 * 3, x0 * 3 : x1 * 3]
    m = mask[..., None]
    out[:] = (out + (np.array([202, 195, 187], dtype="f") - out) * m + 0.5).astype("u1")


def breathe(im, f, project, cam, depth, cuts):
    if 205 <= f <= 300 or 517 <= f <= 600 or 925 <= f <= 1032 or 1153 <= f <= 1236:
        return
    w, h = W // 3, H // 3
    mask = np.zeros((h, w), "f")
    lens = cam[f, 16] / cam[f, 17] * w
    for horse, key in enumerate(["people", "horses"]):
        mot = jets(key)
        hist = np.arange(max(1, f - 24), f + 1)
        origins = mot[hist]
        # Spawn each puff once. Detached clouds decelerate in the moving air.
        a, j = np.nonzero(np.isfinite(origins[:, :, 0]))
        if len(j) == 0:
            continue
        sources = origins[a, j]
        p = sources[:, :3]
        face = sources[:, 3:6]
        age = (f - hist[a]).astype("f") / 24
        cycle = (1.398 if horse else 3.012) + 0.147 * np.sin(j * 3.85)
        phase = ((hist[a] / 24 + 11.28 + j * 7.139) % cycle) / cycle
        intensity = (
            np.sin(np.pi * np.clip(phase * (2.06 if horse else 2.69), 0, 1)) ** 1.16
        )
        vel = mot[hist[a], j, :3] - mot[np.maximum(hist[a] - 1, 1), j, :3]
        vel = np.nan_to_num(vel) * 24
        vel = np.clip(vel, -3.201, 3.201)
        flight = (1 - np.exp(-3.14 * age)) / 3.14
        wind = hist[a] * 0.423 + j * 1.73
        source = p + flight[:, None] * (vel + (2.11 if horse else 1.049) * face)
        source[:, 2] += (
            0.030 * age * np.sin(wind) + (0.162 if horse else 0.263) * age**1.34
        )
        source[:, 0] += (0.039 * np.sin(1.995 * wind) - 0.123) * age
        source[:, 1] += (0.039 * np.sin(0.81 * wind) + 0.068) * age
        x, y, d = project(f, source)
        x /= 3
        y /= 3
        radius = (
            0.048 + 0.183 * age if horse else 0.027 + 0.121 * age
        ) * lens / d.clip(5) + 0.388
        amp = (
            (0.0632 if horse else 0.039)
            * np.clip((1.0 - age) ** 1.81, 0, 1)
            * intensity
            * np.clip(age * 11.2, 0, 1)
        )
        amp *= np.clip((47 - d) / 24, 0, 1)
        ids = np.flatnonzero(
            (amp > 0.00033)
            & (d > 4.1)
            & (x >= -52)
            & (x < w + 52)
            & (y >= -49)
            & (y < h + 49)
        )
        for i in ids:
            cx, cy = x[i], y[i]
            r = radius[i]
            op = amp[i]
            vis = depth[
                f,
                int(np.clip(cy / h * 54.0, 0, 53)),
                int(np.clip(cx / w * 96.0, 0, 95)),
            ]
            if d[i] > vis + 0.42:
                continue
            x0 = max(0, int(cx - r * 2.79))
            x1 = min(w, int(cx + 2.79 * r) + 1)
            y0 = max(0, int(cy - r * 2.79))
            y1 = min(h, int(cy + 2.79 * r) + 1)
            if x0 >= x1 or y0 >= y1:
                continue
            u = np.exp(-0.5 * ((np.arange(x0, x1, dtype="f") - cx) / r) ** 2)
            v = np.exp(-0.5 * ((np.arange(y0, y1, dtype="f") - cy) / r) ** 2)
            mask[y0:y1, x0:x1] += op * v[:, None] * u[None, :]
    vapour(im, mask)


def lens(im, f):
    # Multiscale halation from hot bulbs, sky and window edges. Match emulsion to the exposure.
    small = cv.resize(im, (W // 6, H // 6), interpolation=cv.INTER_AREA)
    b, g, r = cv.split(small)
    hot = cv.min(cv.subtract(r, 177), cv.subtract(g, 77))
    bloom = cv.GaussianBlur(hot, (0, 0), 6.3)
    scatter = cv.resize(bloom, (W // 24, H // 24), interpolation=cv.INTER_AREA)
    scatter = cv.GaussianBlur(scatter, (0, 0), 6.5)
    wide = cv.addWeighted(bloom, 0.411, cv.resize(scatter, (W // 6, H // 6)), 0.633, 0)
    roll = cv.merge([cv.convertScaleAbs(wide, alpha=k) for k in (0.285, 0.634, 0.992)])
    cv.add(im, cv.resize(roll, (W, H)), dst=im)
    # Slight radial separation of wavelengths, less than a pixel even at a UHD corner.
    b, g, r = cv.split(im)
    for layer, k in [(b, 1.000292), (r, 0.999713)]:
        M = np.float32([[k, 0, (1 - k) * W * 0.5], [0, k, (1 - k) * H * 0.5]])
        layer[:] = cv.warpAffine(layer, M, (W, H), borderMode=cv.BORDER_REFLECT)
    grain = (
        np.random.default_rng(19161225 + f)
        .normal(0, 1.56, (H // 2, W // 2))
        .astype(np.float32)
    )
    grain = cv.resize(grain, (W, H), interpolation=cv.INTER_CUBIC)
    im[:] = cv.merge([cv.add(q, grain, dtype=cv.CV_8U) for q in (b, g, r)])
