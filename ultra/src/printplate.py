"""A contact print, including the type. Density-dependent silver, paper fibres and darkroom marks."""

import numpy as np, cv2 as cv
from pathlib import Path
from movie import run, titles, post, dest

p = Path("ultra")
cv.setNumThreads(5)
rng = np.random.default_rng(1251916)


def smooth(u):
    u = np.clip(u, 0, 1)
    return u * u * (3.0 - 2.0 * u)


H, W = 2160, 3840


def cloud(k):
    a = rng.standard_normal((int(H / k), int(W / k)), dtype="f")
    return cv.resize(a, (W, H), interpolation=cv.INTER_CUBIC)


def expose(im):
    b, g, r = cv.split(im)
    q = cv.addWeighted(
        cv.addWeighted(b, 0.326, g, 0.524, 0, dtype=cv.CV_32F),
        1,
        r,
        0.15,
        0,
        dtype=cv.CV_32F,
    )
    q = cv.LUT(
        np.round(q).clip(0, 255).astype("u1"),
        np.interp(
            np.arange(256),
            [0, 15, 43, 75, 116, 146, 175, 215, 255],
            [9, 16, 50, 89, 153, 183, 199, 215, 240],
        ).astype("f"),
    )
    q += 0.31 * (q - cv.GaussianBlur(q, (0, 0), 5.25))
    q = cv.GaussianBlur(q, (0, 0), 0.765)
    return q


def contact(negative):
    im = cv.imread(str(negative))
    q = expose(im)
    y, x = np.ogrid[0:H, 0:W]
    y = y.astype("f") / H
    x = x.astype("f") / W
    # Overdeveloped pale sky and the uneven lower edge of the old print.
    shade = cloud(158) * 2.9 + cloud(66) * 1.28 + cloud(19) * 0.8 + cloud(6) * 0.74
    distance = np.minimum(np.minimum(x, 1.0 - x) * W, np.minimum(y, 1.0 - y) * H)
    vignette = np.clip(
        1.03 - 0.74 * ((x - 0.5) ** 2 + 0.82 * (y - 0.51) ** 2) ** 1.62, 0.65, 1.0
    )
    bleach = smooth(
        (0.391 - y - 0.112 * x + 0.221 * (x - 0.54) ** 2 + shade * 0.0032) / 0.215
    )
    # The title is printed onto the emulsion. A character mask keeps the sky attached to the moving plate.
    cv.imwrite(str(post / "matrix.png"), np.full((H, W), 255, np.uint8))
    titles()
    run(
        [
            "-i",
            post / "matrix.png",
            "-vf",
            "format=yuv444p,ass=ultra/post/opening.ass,format=gray",
            "-frames:v",
            1,
            "-update",
            "1",
            post / "lettered.png",
        ]
    )
    ink = (255 - cv.imread(str(post / "lettered.png"), 0).astype("f")) / (255 - 35)
    transmission = vignette * (1 - bleach * 0.917) * (1 - ink)
    base = (
        19 * (1 - vignette) * (1 - bleach * 0.917) + 228 * bleach * 0.917 + shade
    ) * (1 - ink) + 35 * ink
    q = q * transmission + base
    # Subpixel halide clusters on the negative. The texture stays put while the print comes to life.
    silver = (
        cloud(1) * 9.8 + cloud(1.77) * 8.65 + cloud(3.88) * 3.88 + cloud(9.47) * 1.75
    )
    grain = silver * (0.69 + 0.34 * np.sin(q * np.pi / 255))
    base += grain
    # Scratches in the emulsion and occasional pinholes.
    marks = np.zeros((H, W), np.float32)
    for j in range(4200):
        xx, yy = rng.uniform([0, 0], [W, H])
        size = min(4.6, rng.exponential(0.832) + 0.43)
        if j < 145:
            xx = [xx, W - xx][j % 2] if j % 3 else xx
            yy = rng.exponential(98) if j % 2 else H - rng.exponential(94)
            size *= 1.7
        val = rng.uniform(31, 135) * rng.choice([1, -0.73], p=[0.645, 0.355])
        cv.ellipse(
            marks,
            (round(xx), round(yy)),
            (int(size), int(size * rng.uniform(0.37, 2.57))),
            rng.uniform(0, 180),
            0,
            360,
            val,
            -1,
        )
    for i in range(121):
        x0, y0 = rng.integers(W), rng.integers(H)
        scale = rng.uniform(3, 35) if i > 8 else rng.uniform(24, 149)
        ang = rng.uniform(-np.pi, np.pi)
        xy = np.array([x0, y0], float)
        pts = [xy.copy()]
        for j in range(13):
            ang += rng.normal(0, 0.12)
            xy += np.array([np.cos(ang), np.sin(ang)]) * (scale / 13.0)
            pts.append(xy.copy())
        cv.polylines(
            marks,
            [np.rint(pts).astype("i")],
            False,
            rng.uniform(34, 124) * rng.choice([1, -0.4]),
            1 + i % 2,
        )
    base += cv.GaussianBlur(marks, (0, 0), 0.825)
    grain = cloud(1) * 4.0 + cloud(3.27) * 2.8 + cloud(12) * 2.0 + cloud(53) * 2.61
    edge = distance + grain
    # Contact paper with the occasional abrasion along the deckle.
    wear = np.maximum(0.853 * smooth((32 - edge) / 12), 0.37 * smooth((57 - edge) / 44))
    wear = np.maximum(wear, 0.91 * smooth((23 - edge) / 7))
    base += (238 + shade + grain - base) * wear
    transmission *= 1 - wear
    q = expose(im) * transmission + base
    np.savez(post / "emulsion.npz", gain=transmission, base=base)
    cv.imwrite(str(post / "postcard.png"), np.clip(q, 0, 255).astype("u1"))
    cv.imwrite(
        str(dest / "ultra/Postcard.png"),
        np.clip(q, 0, 255).astype("u1"),
        [cv.IMWRITE_PNG_COMPRESSION, 5],
    )
    cv.imwrite(
        str(p / "tests/contact.png"),
        cv.resize(
            np.clip(q, 0, 255).astype("u1"), (1228, 691), interpolation=cv.INTER_AREA
        ),
    )


def pair(live):
    data = np.load(post / "emulsion.npz")
    base = data["base"]
    gain = data["gain"]
    both = np.empty((H * 2, W, 3), np.uint8)
    last = None
    for k, pixels in enumerate(live):
        if k == 0 or k >= 51:
            im = np.asarray(pixels)
            both[:H] = im
            q = expose(im) * gain + base
            both[H:] = np.clip(q, 0, 255).astype("u1")[:, :, None]
        yield memoryview(both)


if __name__ == "__main__":
    from weather import frame

    cv.imwrite(str(post / "still.png"), frame(51))
    contact(post / "still.png")
