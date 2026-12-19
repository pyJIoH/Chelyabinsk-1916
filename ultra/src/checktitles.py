"""Test contrast of the seven burned-in place labels on the actual final video.

By default, use matching ASS masks if available. With only the MP4, report
contrast in each expected line region. This fallback does not validate text
content or font placement. Use --exact to require scripts and matching fonts.
"""

import argparse
import subprocess as sp

import cv2 as cv
from imageio_ffmpeg import get_ffmpeg_exe
import numpy as np

from verify import FORMATS, PREFIX, ROOT, require


# These are fixed release expectations, independent of the rendering scripts.
PLACES = {
    121: ("Магазин М. Ф. Валеева", "ул. Кирова, 104"),
    397: ("Электротеатр «Люкс»", "ул. Кирова, 112"),
    601: ("Христорождественский собор", "площадь Искусств"),
    721: ("Пассаж братьев Яушевых", "ул. Труда, 92а"),
    817: ("Особняк Яушевых", "ул. Труда, 92"),
    925: ("Мост через Миасс", "Троицкий мост, ул. Кирова"),
    1033: ("Свято-Троицкая церковь", "ул. Кирова, 60а"),
}


def mask_for(root, ass, frm, mobile, w, h):
    label, address = PLACES[frm]
    script = ass.read_text(encoding="utf-8").lower()
    require(
        label.lower() in script and address.lower() in script,
        f"Wrong caption in {ass.name}",
    )
    if frm == 601:
        for word in ("не сохранился", "бывшая площадь ярославского"):
            require(word in script, f"Missing historical note in {ass.name}")
    area = "1080x1920" if mobile else "3840x2160"
    name = ass.relative_to(root).as_posix()
    args = [
        get_ffmpeg_exe(),
        "-nostdin",
        "-loglevel",
        "error",
        "-f",
        "lavfi",
        "-i",
        f"color=black:size={area}:rate=24:duration=0.1,format=yuv444p",
        "-vf",
        f"setpts=PTS+2/TB,ass={name},setpts=PTS-2/TB,scale={w}:{h}:flags=lanczos,format=gray",
        "-frames:v",
        "1",
        "-f",
        "rawvideo",
        "-",
    ]
    out = sp.run(args, cwd=root, stdout=sp.PIPE, check=True)
    mask = np.frombuffer(out.stdout, np.uint8).reshape(h, w)
    if mobile:
        x = np.where(mask > 175)[1]
        require(
            x.size > 0 and x.min() > 42 and x.max() < w - 42,
            f"Mobile title outside safe area at {frm}",
        )
    return mask


def inspect(res, root=ROOT, mode="auto"):
    mobile = res == "Mobile"
    div = 2 if res == "HD" else 1
    w, h = FORMATS[res]
    file = root / "output" / f"{PREFIX}-{res}.mp4"
    cap = cv.VideoCapture(str(file))
    try:
        require(cap.isOpened(), f"Cannot open {file}")
        for frm, (_, address) in PLACES.items():
            cap.set(cv.CAP_PROP_POS_FRAMES, frm - 1 + 44)
            ok, image = cap.read()
            require(
                ok and image.shape[:2] == (h, w), f"{res}: decode failed at {frm + 44}"
            )
            gray = cv.cvtColor(image, cv.COLOR_BGR2GRAY)
            ass = root / "ultra/post" / f"{'mobile' if mobile else 'place'}-{frm}.ass"
            mask = None
            if mode == "exact" or (mode == "auto" and ass.is_file()):
                mask = mask_for(root, ass, frm, mobile, w, h)
            if mobile:
                rows = (
                    [(1500, 1601), (1621, 1693)]
                    if frm != 601
                    else [(1500, 1601), (1621, 1676), (1677, 1730)]
                )
            else:
                rows = [(1713, 1880), (1907, 2044)]
            contrast = []
            for t, b in rows:
                lum = gray[t // div : b // div]
                if mask is None:
                    region = (
                        lum[:, 42:-42] if mobile else lum[:, 180 // div : 2580 // div]
                    )
                    value = float(np.percentile(region, 99.4) - np.median(region))
                else:
                    band = mask[t // div : b // div]
                    ink = band > 188
                    kernel = np.ones((13 if mobile else 1 + 22 // div,) * 2, np.uint8)
                    edge = (cv.dilate(ink.astype("uint8"), kernel) > 0) & (band < 24)
                    require(
                        ink.sum() > 430 and edge.sum() > 430,
                        f"{res} {frm}: sparse glyph mask",
                    )
                    value = float(np.median(lum[ink])) - float(np.median(lum[edge]))
                contrast.append(round(value, 2))
            kind = "mask" if mask is not None else "bands only"
            require(
                min(contrast) > 65, f"{res} {frm}: low contrast ({kind}): {contrast}"
            )
            print(res, frm, address, kind, contrast, flush=True)
    finally:
        cap.release()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--format", choices=list(FORMATS))
    group = parser.add_mutually_exclusive_group()
    group.add_argument(
        "--exact", action="store_true", help="require matching ASS files and fonts"
    )
    group.add_argument(
        "--bands-only", action="store_true", help="only inspect encoded line regions"
    )
    args = parser.parse_args()
    mode = "exact" if args.exact else "bands" if args.bands_only else "auto"
    try:
        for fmt in [args.format] if args.format else FORMATS:
            inspect(fmt, mode=mode)
    except (OSError, ValueError, cv.error, sp.CalledProcessError) as exc:
        parser.exit(1, f"Title verification failed: {exc}\n")


if __name__ == "__main__":
    main()
