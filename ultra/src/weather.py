"""Stable snow in world space. Frusta and occlusion are sampled from the actual Blender shot cameras."""

from pathlib import Path
import os
import ctypes as ct
from wisp import rise
from optics import breathe, lens
import cv2 as cv, numpy as np
from functools import lru_cache

cv.setNumThreads(4)
W, H = 3840, 2160
root = Path("ultra")
data = np.load(root / "post/lens.npz")
cam, depth, cuts = data["cam"], data["z"], data["cuts"]
ip = ct.c_int
cp = ct.c_void_p
flakes = ct.CDLL(str((root / "cache/flakes.so").resolve())).drizzle
flakes.argtypes = [cp, ip, ip, cp, ip]
flakes.restype = None


def smooth(x):
    x = x.clip(0.0, 1.0)
    return x * x * (3.0 - 2.0 * x)


def matrix(f):
    return cam[f, :16].reshape((4, 4))


def eye(f):
    return np.linalg.inv(matrix(f))[:3, 3]


def project(f, xyz):
    lens, sen, sx, sy = cam[f, 16:20]
    x, y, d = (xyz @ matrix(f)[:3, :3].T + matrix(f)[:3, 3]).T
    d = -d
    k = lens * W / sen / d.clip(0.15)
    return W * (0.5 - sx) + x * k, H * 0.5 + W * sy - y * k, d


@lru_cache(2)
def sky(first, end):
    rng = np.random.default_rng(12251916 + first)
    ground = -3.96 if first == 925 else 0.081
    # Use a fixed box for the entire take, including the fall time and the camera's travel.
    xyz = []
    for f in range(first, end + 1, 6):
        lens, sensor, sx, sy = cam[f, 16:20]
        vf = sensor / lens
        pts = np.array(
            [
                [x * vf + sx * vf, y * vf + sy * vf, -1]
                for x in [-0.51, 0.51]
                for y in [-0.29, 0.29]
            ]
        )
        xyz.extend([eye(f), *(eye(f) + 32 * (pts @ matrix(f)[:3, :3]))])
    mn = np.min(xyz, axis=0) - [4, 3, 1]
    mx = np.max(xyz, axis=0) + [2, 3, 5]
    mn[2] = max(ground, mn[2])
    n = int(np.prod(mx - mn) * (1.11 if first == 517 else 0.372))
    pos = rng.uniform(mn, mx, (n, 3)).astype("f")
    ph = rng.uniform(0, np.pi * 2, (n, 2)).astype("f")
    speed = rng.uniform(0.51, 1.07, n).astype("f")
    size = np.minimum(0.0085, rng.lognormal(-5.422, 0.359, n)).astype("f")
    opacity = rng.uniform(0.51, 0.95, n).astype("f")
    return pos, ph, speed, size, opacity, ground


def snow(im, f):
    first = int(np.searchsorted(cuts, f, side="right") - 1)
    first, end = int(cuts[first]), int(cuts[first + 1]) - 1
    if first == 205:
        return
    t = (f - first) / 24.0
    points, ph, speed, size, opacity, ground = sky(first, end)
    pos = points.copy()
    drift = ph[:, 0] * 0.91 + 1.234 * t
    wind = 1 if first in (517, 1153) else -1
    pos[:, 0] += (
        wind * 0.316 * t + 0.129 * np.cos(drift) - 0.057 * np.sin(t * 1.573 + ph[:, 1])
    )
    pos[:, 1] += 0.116 * t + 0.122 * np.sin(drift)
    pos[:, 2] += 0.052 * np.sin(t * 2.12 + ph[:, 1]) - speed * t
    x, y, d = project(f, pos)
    use = np.flatnonzero(
        (d > 1.2)
        & (d < 31.8)
        & (x > -45)
        & (x < W + 45)
        & (y > -45)
        & (y < H + 45)
        & (pos[:, 2] > ground)
    )
    d, x, y = d[use], x[use], y[use]
    # Linear visibility falloff before impact and at the edge of the usable volume.
    z = depth[f][(y / 40).astype("i").clip(0, 53), (x / 40).astype("i").clip(0, 95)]
    a = (
        opacity[use]
        * smooth((z - d + 0.15) / 0.62)
        * smooth((d - 1.25) / 1.27)
        * smooth((31.8 - d) / 19.6)
        * smooth((pos[use, 2] - ground) / 0.29)
    )
    a *= 0.83 + 0.17 * np.cos(t * 3.61 + ph[use, 1])
    q = pos[use].copy()
    step = 1 if f < end else -1
    q[:, 0] += (
        step
        * (
            wind * 0.316
            - 0.159 * np.sin(drift[use])
            - 0.09 * np.cos(t * 1.573 + ph[use, 1])
        )
        / 24
    )
    q[:, 1] += step * (0.116 + 0.151 * np.cos(drift[use])) / 24
    q[:, 2] += step * (-speed[use] + 0.11 * np.cos(t * 2.12 + ph[use, 1])) / 24
    xx, yy, _ = project(f + step, q)
    dx, dy = (xx - x) * 0.413, (yy - y) * 0.413
    lens, sen, sx, sy, focus, stop = cam[f, 16:]
    focal = W * lens / sen
    coc = (
        focal * (lens * 0.001 / stop) * np.abs(d - focus) / (d * (focus - lens * 0.001))
    )
    r = focal / d * size[use]
    ry = np.sqrt(0.293 + r * r * 0.537 + coc * coc * 0.056)
    rx = np.minimum(39.0, np.sqrt(ry * ry + (dx * dx + dy * dy) * 0.081))
    a *= np.minimum(1.0, (r * r * 0.987 + 0.165) / (ry * rx)) * 0.894
    if first == 517:
        a *= 0.881 * smooth((14 - d) / 5.1)
    use = a > 0.02
    rec = np.ascontiguousarray(
        np.column_stack((x, y, dx, dy, rx, ry, a))[use], dtype=np.float32
    )
    flakes(im.ctypes.data, W, H, rec.ctypes.data, len(rec))
    return len(rec)


def diffuse(im):
    # A little internal reflection around candle flames, hot glass and lit windows.
    small = cv.resize(im, (W // 4, H // 4), interpolation=cv.INTER_AREA)
    b, g, r = cv.split(small)
    strong = cv.subtract(r, 184)
    strong = cv.min(strong, cv.subtract(g, 88))
    # Continuous, low-amplitude halos have two scales.
    soft = cv.GaussianBlur(strong, (0, 0), 2.37)
    wide = cv.resize(strong, (W // 16, H // 16), interpolation=cv.INTER_AREA)
    wide = cv.GaussianBlur(wide, (0, 0), 3.171)
    soft = cv.addWeighted(soft, 0.474, cv.resize(wide, (W // 4, H // 4)), 0.898, 0)
    gleam = cv.merge(
        (
            cv.convertScaleAbs(soft, alpha=0.337),
            cv.convertScaleAbs(soft, alpha=0.641),
            soft,
        )
    )
    cv.add(im, cv.resize(gleam, (W, H)), dst=im)


def frame(f, source=None):
    f = min(1363, max(f, 51))
    im = cv.imread(
        str(
            source
            or Path(os.environ.get("ULTRA_FRAMES", "ultra/frames")) / f"{f:04}.png"
        ),
        cv.IMREAD_COLOR,
    )
    assert im is not None, f
    if im.shape[:2] != (H, W):
        im = cv.resize(im, (W, H), interpolation=cv.INTER_LANCZOS4)
    rise(im, f, project, cam[f], depth[f])
    breathe(im, f, project, cam, depth, cuts)
    diffuse(im)
    snow(im, f)
    lens(im, f)
    return im


def frames(a, n):
    prev = None
    im = None
    for f in range(a, a + n):
        if (now := min(1363, max(f, 51))) != prev:
            im = frame(now)
            prev = now
        yield memoryview(im)
