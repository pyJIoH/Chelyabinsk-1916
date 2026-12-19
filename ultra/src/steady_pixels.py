"""Independent optical-flow audit of the *encoded* film. Run at the project root.

python ultra/src/steady_pixels.py                         # HD and Mobile
python ultra/src/steady_pixels.py --format 4K --strict      # require complete coverage and fail on jumps
python ultra/src/steady_pixels.py --format all             # all three final films
python ultra/src/steady_pixels.py --format Mobile 301 397  # just two selected parts of a movie

Output files are ultra/tests/steady-ultra-{HD,Mobile,4K}-{all,selection}.{csv,json}.
No Blender call, camera poses, synthetic reprojections or rig coordinates. Depth labels
are optional and use the static Z plate only if ultra/post/lens.npz is available.
Each dense time series measures, on the same feature in consecutive images,
y[t] - (y[t-1]+y[t+1])/2. This cancels *each* corner's pan and dolly to first order
before pooling. Medians resist flakes, pedestrians, flags, exposure and sampling noise.
The slowly varying acceleration term is subtracted at a scale of 2.5 frames.
Units are vertical pixels normalized to a 1080 px high screen unless marked native.
A flag for review is empirical: normalized p95 >0.30 or peak >0.90 px, or
repeated movement in a depth band. It is not a perceptual threshold.
The first/last image of each continuous take supplies one endpoint of a measured
step, never an invented centered value. Editorial holds and the deliberate dissolve
are decoded and measured but are separate from camera movement statistics.
"""

import os

os.environ["OPENCV_LOG_LEVEL"] = "ERROR"
for _key in ("OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[_key] = "1"
import cv2 as cv, numpy as np, argparse, json, csv, time
from pathlib import Path

cv.setNumThreads(1)
cv.ocl.setUseOpenCL(False)
if hasattr(cv, "setLogLevel"):
    cv.setLogLevel(2)
SHOTS = [1, 205, 301, 397, 517, 601, 721, 817, 925, 1033, 1153, 1237, 1441]
STARTS = sorted(SHOTS + [121, 1321])
END = dict(zip(STARTS, [x - 1 for x in STARTS[1:]]))
KIND = {
    1: "shop",
    205: "clock",
    301: "street",
    397: "cinema",
    517: "ornaments",
    601: "cathedral",
    721: "passage",
    817: "mansion",
    925: "bridge",
    1033: "trinity",
    1153: "sign",
    1237: "shop-return",
}
BANDS = ("all", "near", "middle", "far")
ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "ultra/tests"
PREFIX = "Кировка-1916-Ультрареализм"
FLOW = dict(
    winSize=(21, 21),
    maxLevel=3,
    criteria=(cv.TERM_CRITERIA_EPS | cv.TERM_CRITERIA_COUNT, 16, 0.01),
    minEigThreshold=0.00004,
)


def shot(f):
    return max(a for a in SHOTS if a <= f)


def part(f):
    return max(a for a in END if a <= f)


def status(f):
    if f < 51:
        return "postcard"
    if 1330 <= f <= 1377:
        return "dissolve"
    if f >= 1378:
        return "photograph"
    if shot(f) in (205, 517):
        return "insert"
    return "architecture"


def metric_area(a, f, portrait):
    # Keep titles, people, horses and snow-covered road out of the measurement.
    # For inserts use fixed decor. The bridge needs a larger window on the rail.
    lo, hi = 0.085, 0.617
    if a == 1 and f <= 120:
        lo = 0.322 if not portrait else 0.26
    if a in (205, 517, 1153):
        lo, hi = 0.065, 0.89
    if a in (601, 1033):
        lo, hi = 0.122, 0.719
    if a == 925:
        lo, hi = 0.336, 0.733
    if a == 301:
        lo, hi = 0.082, 0.57
    if a in (721, 817):
        lo, hi = 0.11, 0.669
    return lo, hi


def mobile_center(f):
    # Only for Z labels. Every trajectory below is measured on decoded vertical footage.
    for a, b, u, v in [
        (1, 204, 0.486, 0.504),
        (205, 300, 0.397, 0.456),
        (301, 396, 0.502, 0.308),
        (397, 516, 0.317, 0.701),
        (517, 600, 0.596, 0.545),
        (601, 720, 0.452, 0.699),
        (721, 816, 0.465, 0.523),
        (817, 924, 0.625, 0.546),
        (925, 1032, 0.416, 0.718),
        (1033, 1152, 0.446, 0.584),
        (1153, 1236, 0.374, 0.627),
        (1237, 1440, 0.445, 0.509),
    ]:
        if a <= f <= b:
            t = min(1, max(0, (f - max(a, 51)) / (min(b, 1363) - max(a, 51))))
            t = 0.338 * t + 0.662 * t * t * (3.0 - 2.0 * t)
            return u * (1 - t) + v * t


def readfile(path, lo, hi, fmt):
    cap = cv.VideoCapture(str(path), cv.CAP_FFMPEG, [cv.CAP_PROP_N_THREADS, 1])
    if not cap.isOpened():
        raise ValueError("cannot open " + str(path))
    cap.set(cv.CAP_PROP_CONVERT_RGB, 0)
    h, w = (
        (1920, 1080)
        if fmt == "Mobile"
        else ((2160, 3840) if fmt == "4K" else (1080, 1920))
    )
    assert (
        cap.get(cv.CAP_PROP_FPS) == 24
        and int(cap.get(cv.CAP_PROP_FRAME_COUNT)) == hi - lo + 1
    ), path
    for f in range(lo, hi + 1):
        ok, v = cap.read()
        if not ok:
            raise ValueError(f"Decode failed {path} at {f}")
        if v.ndim == 3:
            v = cv.cvtColor(v, cv.COLOR_BGR2GRAY)
        assert v.shape == (h, w), (path, v.shape)
        # Area averaging attenuates Monte Carlo noise and small flakes. Maintain aspect.
        im = cv.resize(
            v,
            (960, 540) if fmt == "4K" else (w // 2, h // 2),
            interpolation=cv.INTER_AREA,
        )
        yield f, im
    if cap.read()[0]:
        raise ValueError(f"Unexpected extra frame: {path}")
    cap.release()


def corners(im, area):
    h, w = im.shape
    lo, hi = [round(h * t) for t in area]
    # Initial and terminal text entirely out of the tracking rectangle.
    y0 = lo + 10
    y1 = hi - 10
    x0 = 18
    p = cv.goodFeaturesToTrack(
        im[y0:y1, x0:-x0],
        maxCorners=340,
        qualityLevel=0.006,
        minDistance=10,
        blockSize=5,
    )
    if p is None:
        return np.empty((0, 2), np.float32)
    p = p.reshape(-1, 2) + np.float32([x0, y0])
    # Do not let a single shop or a bright ornament dominate the plate.
    cells = (p[:, 0] * 9 / w).astype("i") + 9 * ((p[:, 1] - lo) * 5 / (hi - lo)).astype(
        "i"
    )
    keep = []
    counts = [0] * 45
    for j, c in enumerate(cells):
        if counts[c] < 11:
            keep.append(j)
            counts[c] += 1
    return p[keep]


def labels(f, p, h, w, z, portrait):
    if z is None:
        return np.full(len(p), np.nan)
    x = (p[:, 0] + 0.5) / w
    y = (p[:, 1] + 0.5) / h
    if portrait:
        x = mobile_center(f) + (x - 0.5) * (1215 / 3840.0)
    # Nearest 3x3 depth avoids the 82 m sky marker at a roof silhouette.
    i = np.clip((y * z.shape[1]).astype("i"), 1, z.shape[1] - 2)
    j = np.clip((x * z.shape[2]).astype("i"), 1, z.shape[2] - 2)
    a = z[f, i, j]
    need = a > 81.5
    if need.any():
        u, v = i[need], j[need]
        a[need] = np.minimum.reduce(
            [z[f, u + dy, v + dx] for dy in (-1, 0, 1) for dx in (-1, 0, 1)]
        )
    return np.where((a > 0.01) & (a < 81.5), a, np.nan)


def flow(im, target, p):
    q, ok, e = cv.calcOpticalFlowPyrLK(im, target, p, None, **FLOW)
    back, valid, _ = cv.calcOpticalFlowPyrLK(target, im, q, None, **FLOW)
    fb = np.max(np.abs(back - p), axis=1)
    x, y = q.T
    h, w = im.shape
    good = (
        (ok[:, 0] == 1)
        & (valid[:, 0] == 1)
        & (e[:, 0] < 18)
        & (fb < 0.64)
        & (x > 8)
        & (x < w - 8)
        & (y > 8)
        & (y < h - 8)
    )
    return q - p, good


def measure(f, prev, im, nxt, z, fmt):
    h, w = im.shape
    scale = 1080 / h
    portrait = fmt == "Mobile"
    a = shot(f)
    row = dict(
        f=f,
        shot=a,
        part=part(f),
        kind=KIND[a],
        state=status(f),
        edge="start" if prev is None else ("end" if nxt is None else ""),
    )
    p = corners(im, metric_area(a, f, portrait))
    row["corners"] = len(p)
    if not len(p):
        return row
    before, after = None, None
    if prev is not None:
        before, left = flow(im, prev, p)
    if nxt is not None:
        after, right = flow(im, nxt, p)
    if before is not None and after is not None:
        ok = left & right
        # Same-point midpoint error first. No differences of unrelated frame medians.
        lag = -(after[:, 1] + before[:, 1]) * 0.5 * scale
    elif before is not None:
        ok = left
        lag = None
    elif after is not None:
        ok = right
        lag = None
    else:
        return row
    row["tracks"] = int(ok.sum())
    if not np.any(ok):
        return row
    if before is not None:
        row["incoming_y"] = float(np.median(-before[ok, 1])) * scale
    if after is not None:
        row["outgoing_y"] = float(np.median(after[ok, 1])) * scale
    d = labels(f, p, h, w, z, portrait)
    # Approximate nearest, middle and farthest thirds *of visible corners*, not
    # fixed metre bins. No Z statistic for sky or the modern photo.
    used = np.flatnonzero(ok & np.isfinite(d)) if f < 1330 else np.empty(0, dtype=int)
    groups = [np.flatnonzero(ok)]
    groups.extend(np.array_split(used[np.argsort(d[used])], 3))
    for key, ix in zip(BANDS, groups):
        row[key + "_n"] = len(ix)
        if len(ix) < 6:
            continue
        if key != "all":
            row[key + "_m"] = float(np.median(d[ix]))
        if lag is None:
            continue
        values = lag[ix]
        med = float(np.median(values))
        row[key + "_offset"] = med
        row[key + "_mad"] = float(np.median(abs(values - med)))
        row[key + "_support"] = float(
            np.mean(abs(values - med) < max(0.32, 0.18 * abs(med)))
        )
    return row


def sequence(fmt, ids):
    path = ROOT / "output" / (PREFIX + "-" + fmt + ".mp4")
    for f, im in readfile(path, 1, 1440, fmt):
        if part(f) in ids:
            yield f, im


def rows(fmt, ids, z):
    # Keep two neighbours at most. Hard cuts are not flow pairs. Contiguous
    # encoding chunks e.g. 120->121 are measured like every other pair.
    prev = None
    current = None
    k = 0
    for f, im in sequence(fmt, ids):
        if current is not None:
            cont = f == k + 1 and shot(k) == shot(f)
            yield measure(k, prev, current, im if cont else None, z, fmt)
            prev = current if cont else None
        k = f
        current = im
    if current is not None:
        yield measure(k, prev, current, None, z, fmt)


def classify(info):
    issues = []
    center = info["moving_centers"]
    if not center:
        return ["no motion samples"] if info["start"] < 1330 else []
    a = info.get("all", {})
    if a.get("n", 0) != center:
        issues.append("tracking coverage")
    if a.get("p95", 0.0) > 0.3 or a.get("peak", 0.0) > 0.9:
        issues.append("overall")
    for b in BANDS[1:]:
        m = info.get(b, {})
        if m.get("n", 0) < 0.7 * center:
            continue
        if m["p95"] > 0.35 or m["above_one"] >= 2:
            issues.append(b)
    return issues


def summarize(data, fmt):
    # Report raw depth diagnostics separately, to avoid cancellation when the
    # camera orbits its focal point and front/back motion has opposite sign.
    motion = [
        r for r in data if r["state"] in ("architecture", "insert") and not r["edge"]
    ]
    native = 1920 / 1080 if fmt == "Mobile" else 2 if fmt == "4K" else 1.0
    result = {
        "decoded": len(data),
        "pair_steps": sum("outgoing_y" in r for r in data),
        "possible_steps": sum(r["edge"] != "end" for r in data),
        "moving_centers": len(motion),
        "still_or_dissolve": sum(
            r["state"] in ("postcard", "dissolve", "photograph") for r in data
        ),
        "native_scale": native,
    }
    for key in BANDS:
        usable = [r for r in motion if key + "_hp" in r]
        if not usable:
            continue
        vals = np.abs([r[key + "_hp"] for r in usable])
        result[key] = dict(
            n=len(usable),
            p95=float(np.percentile(vals, 95)),
            peak=float(vals.max()),
            native_p95=float(native * np.percentile(vals, 95)),
            native_peak=float(native * vals.max()),
            peak_frame=usable[np.argmax(vals)]["f"],
            peak_raw=float(max(abs(r[key + "_offset"]) for r in usable)),
        )
    return result


def reduce_rows(data, fmt):
    out = []
    byshot = {}
    for r in data:
        byshot.setdefault(r["shot"], []).append(r)
    for a, grp in byshot.items():
        for key in BANDS:
            m = np.array([r.get(key + "_offset", np.nan) for r in grp])
            for j, r in enumerate(grp):
                if not np.isfinite(m[j]):
                    continue
                # A local, broad 13-frame Gaussian subtracts slow changes in acceleration.
                # Do not borrow motion across cuts, held photographs or missing segments.
                use = np.arange(max(0, j - 6), min(len(m), j + 7))
                use = use[
                    np.isfinite(m[use])
                    & np.array(
                        [
                            grp[i]["state"] == r["state"]
                            and r["f"] - grp[i]["f"] == j - i
                            for i in use
                        ]
                    )
                ]
                weights = np.exp(-0.5 * ((use - j) / 2.5) ** 2)
                residual = m[j] - np.average(m[use], weights=weights)
                r[key + "_hp"] = float(residual)
                if key == "all":
                    r["native_hp"] = float(residual) * (
                        1920 / 1080 if fmt == "Mobile" else 2 if fmt == "4K" else 1
                    )
        moving = [
            r for r in grp if r["state"] in ("architecture", "insert") and not r["edge"]
        ]
        info = dict(
            start=grp[0]["f"],
            end=grp[-1]["f"],
            shot=KIND[a],
            decoded=len(grp),
            moving_centers=len(moving),
            min_tracks=min((r.get("tracks", 0) for r in moving), default=0),
        )
        for key in BANDS:
            good = [r for r in moving if key + "_hp" in r]
            if not good:
                continue
            values = np.array([r[key + "_hp"] for r in good])
            actual = np.abs(values)
            idx = np.argmax(actual)
            info[key] = dict(
                n=len(good),
                rms=float(np.sqrt(np.mean(values * values))),
                p95=float(np.percentile(actual, 95)),
                peak=float(actual[idx]),
                frame=good[idx]["f"],
                above_half=int((actual >= 0.5).sum()),
                above_one=int((actual >= 1.0).sum()),
            )
            if key != "all":
                info[key]["depth_m"] = float(np.median([r[key + "_m"] for r in good]))
            else:
                info[key]["native_peak"] = float(abs(good[idx]["native_hp"]))
                info[key]["native_p95"] = float(
                    np.percentile(np.abs([r["native_hp"] for r in good]), 95)
                )
        if "all" in info:
            v = info["all"]
            print(
                f"{fmt:6} {info['start']:4}-{info['end']:4} {KIND[a]:12} {v['n']:3}/{len(moving):3} | rms {v['rms']:6.3f}  p95 {v['p95']:6.3f} max {v['peak']:6.3f} @ {v['frame']:4}  >0.5 {v['above_half']:3} | p95 by depth",
                *(f"{info[k]['p95']:.3f}" if k in info else "-" for k in BANDS[1:]),
                flush=True,
            )
        info["review"] = classify(info)
        out.append(info)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "starts",
        nargs="*",
        type=int,
        choices=None,
        help="segment starts e.g. 1 121 301 397",
    )
    ap.add_argument(
        "--format", choices=["HD", "Mobile", "4K", "both", "all"], default="both"
    )
    ap.add_argument("--final", action="store_true", help=argparse.SUPPRESS)
    ap.add_argument(
        "--strict",
        action="store_true",
        help="require complete coverage and fail on high-frequency jumps",
    )
    args = ap.parse_args()
    if any(a not in END for a in args.starts):
        ap.error("Expected segment starts " + str(list(END)))
    OUT.mkdir(parents=True, exist_ok=True)
    lens = ROOT / "ultra/post/lens.npz"
    if lens.is_file():
        with np.load(lens) as data:
            z = data["z"]
    else:
        print("No lens.npz. Reporting overall motion without depth bands.")
        z = None
    formats = (
        ["HD", "Mobile", "4K"]
        if args.format == "all"
        else (["HD", "Mobile"] if args.format == "both" else [args.format])
    )
    start = time.monotonic()
    problems = []
    total = 0
    for fmt in formats:
        ids = sorted(set(args.starts or END))
        print(fmt, "full movie", ids, flush=True)
        data = list(rows(fmt, ids, z))
        total += len(data)
        assert [r["f"] for r in data] == [f for a in ids for f in range(a, END[a] + 1)]
        results = reduce_rows(data, fmt)
        suffix = "all" if not args.starts else "_".join(map(str, ids))
        path = OUT / f"steady-ultra-{fmt}-{suffix}"
        with path.with_suffix(".csv").open("w", encoding="utf-8", newline="") as f:
            fields = list(dict.fromkeys(k for row in data for k in row))
            out = csv.DictWriter(f, fieldnames=fields)
            out.writeheader()
            out.writerows(
                {k: round(v, 6) if isinstance(v, float) else v for k, v in row.items()}
                for row in data
            )
        summary = summarize(data, fmt)
        path.with_suffix(".json").write_text(
            json.dumps(
                dict(
                    source="ultra",
                    fmt=fmt,
                    final=True,
                    depth_labels=z is not None,
                    decoded=len(data),
                    units="pixels at 1080 image height",
                    shots=results,
                    summary=summary,
                ),
                indent=2,
            )
        )
        if "all" in summary:
            v = summary["all"]
            print(
                f"{fmt}: {len(data)} frames, {summary['pair_steps']}/{summary['possible_steps']} same-shot steps, {v['n']}/{summary['moving_centers']} motion probes. Native px p95 {v['native_p95']:.3f}, peak {v['native_peak']:.3f} at {v['peak_frame']}.",
                flush=True,
            )
        if summary["pair_steps"] != summary["possible_steps"]:
            problems.append(fmt + ": missing step")
        for r in results:
            if r["review"]:
                problems.append(
                    f"{fmt} {r['start']}-{r['end']}: " + ",".join(r["review"])
                )
    print(
        f"{total} frames in {time.monotonic() - start:.1f}s. Review: {problems or 'none'}",
        flush=True,
    )
    if not total or (problems and args.strict):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
