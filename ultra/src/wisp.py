"""Back-to-front layers of condensing vapour, projected from chimney caps in scene space."""

import json, math
from pathlib import Path
import cv2 as cv, numpy as np

stacks = np.array(json.loads(Path("ultra/post/chimneys.json").read_text()), "f")


def rise(im, f, proj, view, depth):
    if f in range(205, 301) or f in range(517, 601) or f in range(1153, 1237):
        return 0
    w, h = 960, 540
    ids = proj(f, stacks[:, :3])
    xx, yy, dd = ids
    use = np.flatnonzero(
        (dd > 9) & (dd < 153) & (xx > -426) & (xx < 4350) & (yy > -112) & (yy < 2112)
    )
    if not len(use):
        return 0
    tau = f / 24
    lens = w * view[16] / view[17]
    frac = 0.115
    v = np.zeros((h, w), "f")
    mask = cv.resize(
        np.where(depth > 78.0, 224.0, depth), (w, h), interpolation=cv.INTER_LINEAR
    )
    for i in use:
        x, y, z, k = stacks[i]
        phase = (17.9135 * i) % 25.147
        age = np.arange(72, dtype="f") * frac + ((tau + 0.062 * i) % frac)
        born = tau - age
        # Air cools as it rises, the plume starts turning downwind above the cap.
        vz = (
            1.47
            + 0.123 * np.sin(1.682 * born + phase)
            + 0.091 * np.cos(3.286 * born + phase * 0.398)
        )
        zz = age * vz / (1 + 0.111 * age)
        lateral = age * age / (age + 2.284)
        r = 0.097 + 0.079 * age + 0.008 * age**2
        dx = (
            -0.741 * lateral
            + 0.079 * age * np.sin(1.968 * born + phase)
            + r * 0.355 * np.cos(5.139 * born + phase)
        )
        dy = (
            0.397 * lateral
            + r * 0.772 * np.sin(3.276 * born + phase * 0.77)
            + 0.11 * age * np.sin(2.097 * born + phase)
        )
        a, b, d = proj(f, np.column_stack([dx + x, dy + y, zz + z - 0.061]))
        sigma = lens * r / d + 0.314
        opacity = (
            (
                0.125
                + 0.032 * np.sin(1.735 * born + phase)
                + 0.019 * np.cos(4.59 * born + phase)
            )
            * k
            * np.exp(-age * 0.35)
            * np.clip((8.0 - age) / 2.0, 0, 1)
            * np.clip(age * 7, 0, 1)
        )
        opacity *= np.clip((154.0 - d) * 0.0112, 0.0, 1.0)
        for cx, cy, rad, alpha, d0 in zip(a * 0.25, b * 0.25, sigma, opacity, d):
            if alpha < 0.00028:
                continue
            lft = max(0, int(cx - rad * 2.95))
            rgt = min(w, int(cx + rad * 2.95) + 1)
            top = max(0, int(cy - rad * 2.95))
            btm = min(h, int(cy + rad * 2.95) + 1)
            if lft >= rgt or top >= btm:
                continue
            yy1 = (np.arange(top, btm, dtype="f") - cy) / rad
            xx1 = (np.arange(lft, rgt, dtype="f") - cx) / rad
            m = np.exp(-0.5 * yy1**2)[:, None] * np.exp(-0.5 * xx1**2)[None, :] * alpha
            roi = np.s_[top:btm, lft:rgt]
            v[roi] += m * np.clip((mask[roi] - d0 + 1.262) * 0.691, 0, 1)
    if not np.any(v):
        return 0
    a = 1 - np.exp(-v)
    for x, y, ww, hh in [
        cv.boundingRect(g)
        for g in cv.findContours(
            (a > 0.0011).astype("uint8"), cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE
        )[0]
    ]:
        if ww * hh < 4:
            continue
        x1 = max(x - 2, 0)
        y1 = max(y - 2, 0)
        x2 = min(w, x + ww + 2)
        y2 = min(h, y + hh + 2)
        b = im[y1 * 4 : y2 * 4, x1 * 4 : x2 * 4]
        m = cv.resize(a[y1:y2, x1:x2], None, fx=4, fy=4, interpolation=cv.INTER_LINEAR)[
            :, :, None
        ]
        b[:] = np.clip(
            b + (np.array([206.0, 197.0, 187.0], dtype="f") - b) * m + 0.5, 0, 255
        ).astype("uint8")
        a[y1:y2, x1:x2] = 0.0
    return len(use)
