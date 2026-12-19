"""Native portrait conform from clean 3840×2160 plates. Plan-specific camera moves and independent inscription safe areas."""

from master import *
from weather import frame
from verticalprint import contact, expose
import cv2 as cv, numpy as np

cv.setNumThreads(3)
W, H = 1080, 1920


def view(f):
    # Sequence of monotone splines. Original image centre is .5, range of movement .1582 to .8418.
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
            return u * (1.0 - t) + v * t


def crop(im, f):
    h, w = im.shape[:2]
    p = cv.getRectSubPix(im, (round(h * 9 / 16), h), (view(f) * w - 0.5, h * 0.5 - 0.5))
    return cv.resize(p, (W, H), interpolation=cv.INTER_LANCZOS4)


def phoneass():
    head = (
        (post / "opening.ass")
        .read_text()
        .split("Dialogue:")[0]
        .replace("3840", "1080")
        .replace("2160", "1920")
    )

    def event(layer, delay, length, style, tag, value):
        def tc0(d):
            return f"0:00:{d:05.2f}"

        return f"Dialogue: {layer},{tc0(delay)},{tc0(length)},{style},,0,0,0,,{{{tag}}}{value}\n"

    start = (
        head
        + event(1, 0, 5, "City", r"\pos(540,241)\fs157\fsp1", "Челябинскъ")
        + event(1, 0, 5, "Date", r"\pos(540,363)\fs63\fsp4", "Рождество · 1916")
    )
    start += event(
        1,
        0,
        5,
        "Date",
        r"\pos(540,458)\fs36\i1\fsp.7\1c&H454545&",
        "Автор — Алексей Сайбель",
    )
    start += event(
        2,
        0,
        5,
        "City",
        r"\an7\pos(0,0)\p1",
        "m 88 362 l 197 362 197 364 88 364 m 211 363 l 218 356 225 363 218 370 m 883 362 l 992 362 992 364 883 364 m 855 363 l 862 356 869 363 862 370",
    )
    (post / "mobile-start.ass").write_text(start)
    for i, (title, address, dur) in places.items():
        n = 61 if i in [601, 1033] else 75
        if i == 601:
            address = r"Не сохранился · площадь Искусств\N(бывшая площадь Ярославского)"
        shade = event(
            0,
            0.17,
            dur,
            "Photo",
            r"\an7\pos(0,0)\1c&H110B06&\1a&H55&\blur86\bord0\shad0\fad(319,422)\p1",
            "m -140 1446 l 1210 1446 1210 2188 -140 2188",
        )
        sty = r"\fad(331,427)\1c&HEEF8FF&\3c&H070906&\3a&H94&\4a&H77&\shad2\bord1\blur.56\fsp.24"
        label = event(1, 0.208, dur, "Today", rf"\pos(540,1554)\fs{n}" + sty, title)
        loc = r"\pos(540,1676)\fs44" if i == 601 else r"\pos(540,1655)\fs44"
        sub = event(
            2,
            0.33,
            dur,
            "Photo",
            loc + sty,
            ("Сегодня · " if i != 601 else "") + address,
        )
        deco = event(
            1,
            0.28,
            dur,
            "Photo",
            r"\an7\pos(0,0)\fad(350,443)\1c&HB2D7ED&\bord0\shad0\p1",
            "m 386 1610 l 519 1610 519 1612 386 1612 m 533 1611 l 540 1604 547 1611 540 1618 m 561 1610 l 694 1610 694 1612 561 1612",
        )
        (post / f"mobile-{i}.ass").write_text(head + shade + label + deco + sub)
    ending = r"\1c&HEEF8FF&\3c&H070906&\3a&H84&\4a&H77&\shad2\bord1\blur.56"
    end = event(
        0,
        2.26,
        5.68,
        "Photo",
        r"\an7\pos(0,0)\1c&H110B06&\1a&H55&\blur86\bord0\shad0\fad(621,0)\p1",
        "m -140 1446 l 1210 1446 1210 2188 -140 2188",
    )
    end += event(
        3,
        2.3,
        5.1,
        "Today",
        r"\pos(540,1612)\fs84" + ending + r"\fad(620,0)",
        "Кировка · 2026",
    )
    end += event(
        4,
        2.58,
        5.1,
        "Photo",
        r"\pos(540,1696)\fs39" + ending + r"\fad(523,0)",
        "Фото Vsatinet · CC0 1.0",
    )
    (post / "mobile-1321.ass").write_text(head + end)


def images(a):
    prev = 0
    if a == 1:
        plate = np.load(post / "vertical-emulsion.npz")
        A = plate["gain"]
        B = plate["base"]
        coverage = np.memmap(
            post / "colour.y", mode="r", dtype="u1", shape=(120, 540, 960)
        )
    for f in range(a, ranges[a] + 1):
        key = min(max(51, f), 1363)
        if key != prev:
            im = crop(frame(key), key)
            prev = key
        final = im
        if a == 1 and f <= 119:
            if f == 1 or f > 51:
                gray = np.clip(expose(im) * A + B, 0, 255).astype("u1")
            if f <= 34:
                final = cv.cvtColor(gray, cv.COLOR_GRAY2BGR)
            else:
                mask = cv.resize(coverage[f - 1, :, 318:622], (W, H)).astype("f")[
                    :, :, None
                ] * (1 / 255.0)
                final = np.clip(
                    gray[:, :, None] * (1 - mask) + im * mask + 0.5, 0, 255
                ).astype("u1")
        yield final


def portrait(a):
    path = seq(a, "Mobile")
    temp = seg / "Mobile-temp.mp4"
    n = ranges[a] - a + 1
    filt = grade.replace("PI/8.79", "PI/9.8")
    if a == 1:
        filt += ",hue=s='clip((n-34)/20,0,1)'"
    if a in places:
        filt += f",ass=ultra/post/mobile-{a}.ass"
    filt += ",setsar=1,format=yuv420p"
    args = [
        ff,
        "-nostdin",
        "-hide_banner",
        "-loglevel",
        "error",
        "-y",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "bgr24",
        "-video_size",
        "1080x1920",
        "-framerate",
        "24",
        "-i",
        "-",
        "-filter_threads",
        "4",
        "-vf",
        filt,
        "-frames:v",
        n,
        "-an",
        "-c:v",
        "libx264",
        "-preset",
        "fast",
        "-crf",
        16.0,
        "-profile:v",
        "high",
        "-threads:v",
        6,
        "-g",
        48,
        "-keyint_min",
        12,
        "-fps_mode",
        "cfr",
        "-r",
        24,
        "-video_track_timescale",
        24000,
        "-pix_fmt",
        "yuv420p",
        *col,
        temp,
    ]
    if a == 1321:
        stillfile = post / "vertical-present.png"
        cv.imwrite(
            str(stillfile),
            crop(cv.imread(str(base / "ref/present.jpg"))[200:2360], 1363),
        )
        idx = args.index("-vf")
        graph = (
            "[0:v]"
            + filt
            + ",format=yuv444p,trim=end_frame=120[x];[1:v]scale=in_range=full:out_range=tv:out_color_matrix=bt709,format=yuv444p,setsar=1,trim=end_frame=120[y];"
            "[x][y]blend=all_expr='A*(1-st(0,clip((N-9)/47,0,1)*clip((N-9)/47,0,1)*(3-2*clip((N-9)/47,0,1))))+B*ld(0)',ass=ultra/post/mobile-1321.ass,format=yuv420p[out]"
        )
        args[idx : idx + 2] = [
            *still(stillfile),
            "-filter_complex_threads",
            "4",
            "-filter_complex",
            graph,
            "-map",
            "[out]",
        ]
    with sp.Popen(list(map(str, args)), stdin=sp.PIPE) as proc:
        for im in images(a):
            proc.stdin.write(memoryview(im))
        proc.stdin.close()
        assert not proc.wait()
    c = cv.VideoCapture(str(temp))
    assert c.get(cv.CAP_PROP_FRAME_COUNT) == n
    c.release()
    os.replace(temp, path)
    print(time.ctime(), "portrait", a, ranges[a], flush=True)
