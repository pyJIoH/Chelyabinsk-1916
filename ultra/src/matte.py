"""Produce procedural single-channel opacity tracks for the postcard and the colour reveal."""

import numpy as np
from scipy.ndimage import zoom
from pathlib import Path

out = Path("ultra/post")
H, W = 540, 960
y, x = np.mgrid[0:H, 0:W].astype("f")
x = x / (W - 1)
y = y / (H - 1)
rng = np.random.default_rng(9324)


def field(n):
    return zoom(rng.normal(size=(9 * n, 16 * n)).astype("f"), 60 / n, order=3)


def smooth(u):
    u = np.clip(u, 0, 1)
    return u * u * (3 - 2 * u)


def data(a):
    return np.round(255 * a).astype("u1").tobytes()


def generate():
    grain = (
        field(1) * 0.015
        + field(2) * 0.009
        + field(5) * 0.006
        + field(12) * 0.003
        + field(24) * 0.002
    )
    radial = np.sqrt(((x - 0.489) * 1.151) ** 2 + ((y - 0.735) * 0.812) ** 2)
    radial += grain * 1.13 + field(1) * 0.015
    with (out / "colour.y").open("wb") as f:
        for k in range(120):
            u = np.clip((k - 33) / 82, 0.0, 1.0)
            q = 0.54 * u + 0.46 * u * u * (3 - 2 * u)
            v = smooth((1.692 * q - radial) / 0.682)
            if k <= 33:
                v.fill(0.0)
            f.write(data(v))


if __name__ == "__main__":
    generate()
