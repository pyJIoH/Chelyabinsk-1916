"""Verify the released films independently of Blender and the rendering process.

Run python ultra/src/verify.py to inspect all three movies, or add --format
HD, Mobile or 4K. Reports are saved in ultra/tests/. The only media inputs
required are the selected MP4s. If available, the original still photograph
and opening postcards are compared to the decoded first and last frames.
"""

import argparse
import hashlib
import json
from pathlib import Path
import re
import subprocess as sp

import cv2
from imageio_ffmpeg import get_ffmpeg_exe
import numpy as np


ROOT = Path(__file__).resolve().parents[2]
PREFIX = "Кировка-1916-Ультрареализм"
FORMATS = {"HD": (1920, 1080), "4K": (3840, 2160), "Mobile": (1080, 1920)}
CUTS = (1, 205, 301, 397, 517, 601, 721, 817, 925, 1033, 1153, 1237)
NUM_FRAMES = 1440
FPS = 24
AUDIO_RATE = 48000
PROBE_W, PROBE_H = 240, 135


def require(condition, message):
    if not condition:
        raise ValueError(message)


def aligned_error(prev, cur):
    """Allow fast pans when optical flow confirms that the shot continues."""
    a, b = [cv2.cvtColor(z, cv2.COLOR_RGB2GRAY) for z in (prev, cur)]
    x = cv2.goodFeaturesToTrack(a, 190, 0.012, 4)
    if x is None or len(x) < 35:
        return 255.0
    y, ok, _ = cv2.calcOpticalFlowPyrLK(a, b, x, None, winSize=(15, 15), maxLevel=2)
    back, ok2, _ = cv2.calcOpticalFlowPyrLK(b, a, y, None, winSize=(15, 15), maxLevel=2)
    good = ((ok & ok2) > 0).ravel() & (np.linalg.norm(x - back, axis=-1).ravel() < 0.6)
    if good.sum() < max(30, 0.45 * len(x)):
        return 255.0
    m, inside = cv2.estimateAffine2D(x[good], y[good], ransacReprojThreshold=1.35)
    if m is None or inside.sum() < 0.50 * len(x):
        return 255.0
    if abs(np.linalg.det(m[:, :2]) - 1) > 0.15 or np.linalg.norm(m[:, 2]) > 17:
        return 255.0
    aligned = cv2.warpAffine(
        prev, m, (a.shape[1], a.shape[0]), borderMode=cv2.BORDER_REFLECT
    )
    return float(cv2.absdiff(aligned, cur).mean())


def tracks(ff, file, width, height, log):
    # FFmpeg's metadata-only invocation exits with no output selected.
    info = sp.run(
        [ff, "-nostdin", "-hide_banner", "-i", str(file)], capture_output=True
    ).stderr.decode("utf-8", "replace")
    if log is not None:
        log.write_text(info, encoding="utf-8")
    streams = [s for s in info.splitlines() if "Stream #" in s]
    require("Duration: 00:01:00.00" in info, "Expected a one-minute film")
    chapters = re.findall(r"Chapter #\d+:\d+: start ([0-9.]+), end ([0-9.]+)", info)
    require(len(chapters) == len(CUTS), "Expected 12 chapter markers")
    for (start, end), a, b in zip(chapters, CUTS, CUTS[1:] + (NUM_FRAMES + 1,)):
        require(
            abs(float(start) * FPS - (a - 1)) < 0.05
            and abs(float(end) * FPS - (b - 1)) < 0.05,
            f"Chapter timing mismatch near frame {a}",
        )
    require(
        any(
            "Video: h264" in s
            and f" {width}x{height}" in s
            and re.search(r"\b24(?:\.0+)? fps", s)
            for s in streams
        ),
        f"Expected H.264 {width}x{height} at 24 fps",
    )
    require(
        any("Audio: aac" in s and "48000 Hz, stereo" in s for s in streams),
        "Expected 48 kHz stereo AAC",
    )
    require(
        any("Subtitle: mov_text" in s and "(default)" not in s for s in streams),
        "Expected optional mov_text captions",
    )
    require("CC0 1.0" in info and "Vsatinet" in info, "Missing photo credit")


def decode_video(ff, file):
    """Decode the complete video. Keep just the probes and frame statistics."""
    size = PROBE_W * PROBE_H * 3
    args = [
        ff,
        "-nostdin",
        "-v",
        "error",
        "-xerror",
        "-threads",
        "6",
        "-i",
        str(file),
        "-filter_threads",
        "3",
        "-map",
        "0:v:0",
        "-vf",
        f"scale={PROBE_W}:{PROBE_H}:flags=area:in_color_matrix=bt709,format=rgb24",
        "-fps_mode",
        "passthrough",
        "-f",
        "rawvideo",
        "-",
    ]
    frames, rapid = {}, {}
    blank, still = [], []
    last = None
    count = 0
    with sp.Popen(args, stdout=sp.PIPE) as proc:
        while True:
            data = proc.stdout.read(size)
            if not data:
                break
            count += 1
            require(len(data) == size, f"Truncated frame {count}")
            image = np.frombuffer(data, np.uint8).reshape(PROBE_H, PROBE_W, 3)
            if count in {1, 39, 51, 74, 120, 1357, 1395, 1440}:
                frames[count] = image
            if not 11 <= image.mean() <= 243 or image.std() < 6:
                blank.append(count)
            if last is not None:
                change = cv2.absdiff(last, image).mean()
                if 52 <= count <= 1375 and change < 0.005:
                    still.append(count)
                if count not in CUTS and change > 27:
                    rapid[count] = round(aligned_error(last, image), 3)
            last = image
        require(proc.wait() == 0, f"Video decoder failed at frame {count}")
    require(count == NUM_FRAMES, f"Decoded {count} frames, expected {NUM_FRAMES}")
    require(not blank, f"Blank frames: {blank[:20]}")
    unplanned = [(i, v) for i, v in rapid.items() if v > 18]
    require(not unplanned, f"Possible unplanned cuts: {unplanned[:20]}")
    sat = {
        i: round(float(cv2.cvtColor(a, cv2.COLOR_RGB2HSV)[:, :, 1].mean()), 2)
        for i, a in frames.items()
    }
    require(
        sat[1] < 13 and sat[120] > sat[1] + 12,
        "Monochrome-to-colour transition missing",
    )
    return frames, dict(
        decoded_frames=count,
        blank=blank,
        low_motion=still,
        possible_cuts=unplanned,
        mean_saturation=sat,
        rapid_motion_aligned_mae=rapid,
    )


def comparisons(root, mobile, frames):
    """Reproduce the final photograph's crop directly from the CC0 source."""
    photo_error = opener_error = None
    opener = (
        root
        / "output"
        / "ultra"
        / ("VerticalPostcard.png" if mobile else "Postcard.png")
    )
    if opener.is_file():
        image = cv2.imread(str(opener), cv2.IMREAD_GRAYSCALE)
        require(image is not None, f"Unreadable reference {opener}")
        postcard = cv2.resize(image, (PROBE_W, PROBE_H), interpolation=cv2.INTER_AREA)
        opener_error = float(cv2.absdiff(postcard, frames[1][:, :, 1]).mean())
        require(opener_error < 6, f"Opening still mismatch: {opener_error:.3f}")
        opener_error = round(opener_error, 3)
    source = root / "ultra" / "ref" / "present.jpg"
    if source.is_file():
        original = cv2.imread(str(source))
        require(
            original is not None and original.shape[0] >= 2360,
            f"Bad photo source {source}",
        )
        photo = original[200:2360]
        if mobile:
            # Final key of the 1237–1363 portrait move in mobile.py.
            h, w = photo.shape[:2]
            sub = cv2.getRectSubPix(
                photo, (round(h * 9 / 16), h), (0.509 * w - 0.5, 0.5 * h - 0.5)
            )
            photo = cv2.resize(sub, (1080, 1920), interpolation=cv2.INTER_LANCZOS4)
        modern = cv2.resize(photo, (PROBE_W, PROBE_H), interpolation=cv2.INTER_AREA)[
            :, :, ::-1
        ]
        end = 105 if mobile else 114  # omit the photo credit banner
        photo_error = float(cv2.absdiff(modern[:end], frames[NUM_FRAMES][:end]).mean())
        require(photo_error < 9, f"Last frame photo mismatch: {photo_error:.3f}")
        photo_error = round(photo_error, 3)
    return dict(photo_mean_absolute_error=photo_error, opener_error=opener_error)


def audio_peak(ff, file):
    args = [
        ff,
        "-nostdin",
        "-v",
        "error",
        "-xerror",
        "-i",
        str(file),
        "-map",
        "0:a:0",
        "-f",
        "f32le",
        "-",
    ]
    data = sp.run(args, stdout=sp.PIPE, check=True).stdout
    require(len(data) % 8 == 0, "Incomplete stereo sample")
    samples = np.frombuffer(data, "<f4").reshape(-1, 2)
    require(
        60 * AUDIO_RATE <= len(samples) < 60 * AUDIO_RATE + 2048,
        "Unexpected audio length",
    )
    require(np.isfinite(samples).all(), "Non-finite audio sample")
    peak = float(np.max(np.abs(samples)))
    require(peak < 1, "Audio clipping detected")
    require(
        all(np.std(x) > 0.001 for x in np.array_split(samples, 30)),
        "Silent audio interval",
    )
    return round(float(20 * np.log10(peak)), 2)


def check(res, root=ROOT, reports=None):
    file = root / "output" / f"{PREFIX}-{res}.mp4"
    require(file.is_file(), f"Missing film {file}")
    ff = get_ffmpeg_exe()
    w, h = FORMATS[res]
    log = reports / f"tracks-{res}.txt" if reports is not None else None
    tracks(ff, file, w, h, log)
    frames, video = decode_video(ff, file)
    visual = comparisons(root, res == "Mobile", frames)
    peak = audio_peak(ff, file)
    digest = hashlib.sha256()
    with file.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    print(
        f"{res}: {video['decoded_frames']} frames, {w}×{h}, 24 fps, 12 chapters, "
        f"peak {peak} dBFS, photo MAE {visual['photo_mean_absolute_error']}, "
        f"postcard MAE {visual['opener_error']}",
        flush=True,
    )
    return dict(
        path=file.relative_to(root).as_posix(),
        sha256=digest.hexdigest(),
        bytes=file.stat().st_size,
        width=w,
        height=h,
        fps=FPS,
        duration=60,
        chapters=len(CUTS),
        audio_hz=AUDIO_RATE,
        audio_peak_dBFS=peak,
        **video,
        **visual,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--format", choices=list(FORMATS), help="verify one file (default: all)"
    )
    args = parser.parse_args()
    formats = [args.format] if args.format else list(FORMATS)
    reports = ROOT / "ultra" / "tests"
    reports.mkdir(parents=True, exist_ok=True)
    suffix = f"-{args.format}" if args.format else ""
    report = reports / f"verification{suffix}.json"
    try:
        results = [check(res, reports=reports) for res in formats]
    except (OSError, ValueError, sp.CalledProcessError, cv2.error) as exc:
        parser.exit(1, f"Verification failed: {exc}\n")
    report.write_text(
        json.dumps(results, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(f"Saved {report.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
