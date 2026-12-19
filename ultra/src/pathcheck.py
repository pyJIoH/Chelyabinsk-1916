"""Project a grid of stationary points at 4 depths in every moving shot.
At each frame keep the SAME world point for seven exposures, measure only
the deviation from a local cubic. Full UHD px, vertical and horizontal.
"""

from pathlib import Path as P
import numpy as np
import json


def pathcheck(path, debug=False):
    data = np.load(path)
    cam = data["cam"].astype(float)
    cut = data["cuts"]
    mats = cam[:, :16].reshape(-1, 4, 4)
    offsets = np.arange(-3, 4)
    # Fit a cubic to either side; test the held-out middle exposure.
    fit = np.vander(offsets, 4, increasing=True)
    neighbors = offsets != 0
    w = np.zeros(7)
    w[neighbors] = -np.linalg.pinv(fit[neighbors])[0]
    w[3] = 1
    shots = []
    for a, b in zip(cut, cut[1:]):
        start = max(51, a)
        end = min(1363, b - 1)
        res = []
        step = []
        height = []
        for f in range(start + 3, end - 2):
            lens, sensor, sx, sy, focus, _ = cam[f, 16:]
            x, y, z = np.meshgrid(
                [-0.435, -0.20, 0.0, 0.20, 0.435],
                [-0.21, 0.0, 0.21],
                [0.56, 1, 2.35, 16],
            )
            pts = (
                np.stack(
                    [
                        (x.ravel() + sx) * sensor / lens,
                        (y.ravel() + sy) * sensor / lens,
                        -np.ones(z.size),
                    ],
                    1,
                )
                * (z.ravel() * focus)[:, None]
            )
            inv = np.linalg.inv(mats[f])
            world = pts @ inv[:3, :3].T + inv[:3, 3]
            interval = mats[f + offsets]
            pos = (
                world @ interval[:, :3, :3].transpose(0, 2, 1)
                + interval[:, None, :3, 3]
            )
            assert np.all(pos[:, :, 2] < 0)
            info = cam[f + offsets]
            pixels = (
                pos[:, :, :2]
                * (info[:, 16] / info[:, 17] * 3840)[:, None, None]
                / (-pos[:, :, 2:])
            )
            pixels -= info[:, None, 18:20] * 3840
            res.append(abs(np.einsum("i,ijk->jk", w, pixels)))
            height.append(abs(np.linalg.inv(mats[f - 1])[2, 3] - inv[2, 3]))
            step.append(np.abs(pixels[2] - 2 * pixels[3] + pixels[4]))
        res = np.array(res)

        def stat(q):
            return np.round(q, 5).tolist()

        m = {
            "shot": int(a),
            "frames": [int(start), int(end)],
            "world_tests": len(res) * 60,
            "peak_height_step_m": round(float(max(height)), 5),
            "median_error_xy": stat(np.median(res, axis=(0, 1))),
            "p95_error_xy": stat(np.quantile(res, 0.95, axis=(0, 1))),
            "peak_error_xy": stat(res.max(axis=(0, 1))),
            "peak_second_diff_xy": stat(np.max(step, axis=(0, 1))),
        }
        shots.append(m)
        print(int(a), m["peak_height_step_m"], m["p95_error_xy"], m["peak_error_xy"])
    return shots


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args()
    base = P(__file__).resolve().parents[1]
    path = base / "post/lens.npz"
    if not path.is_file():
        parser.exit(
            1,
            "Missing ultra/post/lens.npz. Run the camera/depth export first, or use steady_pixels.py to analyse an MP4 alone.\n",
        )
    after = pathcheck(path)
    report = base / "tests/motion-check.json"
    report.parent.mkdir(exist_ok=True, parents=True)
    report.write_text(
        json.dumps(
            dict(
                method="Absolute leave-one-out error in UHD pixels from cubic local motion fit, seven exposures, 15 points at four depths per frame.",
                final=after,
            ),
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    failed = [
        d["shot"]
        for d in after
        if max(d["p95_error_xy"]) >= 0.12 or max(d["peak_error_xy"]) >= 0.47
    ]
    if failed:
        parser.exit(1, f"Camera motion requires review for shots {failed}\n")
    print("Camera motion verified. Report in ultra/tests/motion-check.json")
