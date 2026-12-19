"""Render-independent movie conform. Each part starts on a closed GOP and has integral 24 fps time."""

from movie import *
import time, cv2

sys.path.insert(1, str(Path.cwd()))
from src.mp4 import disable_captions

shots = [
    (1, "Челябинскъ. Рождество 1916 года", "Уфимская улица"),
    (205, "За стеклом", "Часовая витрина. Художественная реконструкция"),
    (301, "У магазина Валеева", "Дощатый тротуар на Уфимской улице"),
    (397, "Электротеатр «Люкс»", "Зрительный зал в доме А. Ф. Бейвеля"),
    (
        517,
        "Вифлеемская звезда",
        "Рождественская ёлка у Христорождественского собора. Художественная реконструкция.",
    ),
    (
        601,
        "Соборная площадь",
        "Христорождественский собор не сохранился.\nПлощадь Искусств (бывшая площадь Ярославского).",
    ),
    (721, "Пассаж братьев Яушевых", "Сибирская улица. Торговый дом открыт в 1913 году"),
    (817, "Особняк Яушевых", "Жилой дом купеческой семьи на Сибирской улице"),
    (925, "Миасс", "Деревянный мост по оси Уфимской улицы"),
    (1033, "Свято-Троицкая церковь", "Екатеринбургская улица в Заречье"),
    (1153, "М. Ф. Валеевъ", "Вывеска магазина М. Ф. Валеева"),
    (1237, "Через 110 лет", "Современный адрес — улица Кирова, 104"),
]
begins = sorted([a for a, b, c in shots] + [121, 1321, 1441])
ranges = {a: b - 1 for a, b in zip(begins, begins[1:])}
order = sorted(ranges)
assert set(order) == set(ranges)


def tc(t):
    ms = int(round(t * 1000))
    ss, ms = divmod(ms, 1000)
    m, s = divmod(ss, 60)
    return f"00:{m:02}:{s:02},{ms:03}"


def meta():
    title = "Челябинскъ. Рождество 1916 года · Ультрареализм"
    page = "https://commons.wikimedia.org/wiki/File:Челябинск_2026._Кировка._Универмаг_(магазин_Валеева_).jpg"
    credit = "Фото Vsatinet, 04.01.2026. Wikimedia Commons, CC0 1.0. Кадрирование и титр. https://creativecommons.org/publicdomain/zero/1.0/"
    md = [
        ";FFMETADATA1",
        "title=" + title,
        "date=2026",
        "comment=Кирова, 104. " + page,
        "copyright=" + credit,
        "description=Художественная реконструкция. Уфимская улица, Соборная площадь, Миасс и Заречье. Рождество.",
    ]
    assert max(len(line.encode()) for line in md) < 245
    text = []
    web = ["WEBVTT\n"]
    for i, (frm, label, desc) in enumerate(shots):
        a = (frm - 1) / 24
        b = (shots[i + 1][0] - 1) / 24 if i < 11 else 60
        x = tc(a + (0.33 if i else 3.884))
        y = tc((4.972 if not i else b - 0.391) if i < 11 else 54.952)
        text.append(f"{i + 1}\n{x} --> {y}\n{desc}\n")
        web.append(f"{x.replace(',', '.')} --> {y.replace(',', '.')}\n{desc}\n")
        md.append(
            f"[CHAPTER]\nTIMEBASE=1/1000\nSTART={int(a * 1000)}\nEND={int(b * 1000)}\ntitle={label}"
        )
    for path, lines in [
        (post / "chapters.txt", md),
        (dest / (prefix + ".srt"), text),
        (dest / (prefix + ".vtt"), web),
    ]:
        path.write_text("\n".join(lines) + "\n")


def seq(a, res):
    return seg / f"{a:04}-{res}.mp4"


def exists(a):
    return all(
        seq(a, res).is_file() and seq(a, res).stat().st_size > 65536
        for res in ("4K", "HD")
    )


def one(a):
    n = ranges[a] - a + 1
    print(time.ctime(), "conform", a, ranges[a], flush=True)
    if a == 1:
        args, graph = opening()
    elif a == 1321:
        args, graph = closing()
    else:
        args, graph = raw(), f"[0:v]trim=end_frame={n}," + grade + ",setsar=1[out]"
    if a in places:
        graph = graph.removesuffix("[out]") + f",ass=ultra/post/place-{a}.ass[out]"
    graph += ";[out]split=2[hi][lo];[hi]format=yuv420p[big];[lo]scale=1920:1080:flags=lanczos:in_color_matrix=bt709:out_color_matrix=bt709,format=yuv420p[web]"
    args += ["-filter_complex", graph]
    for res, v, crf in [("4K", "big", 15.75), ("HD", "web", 16.6)]:
        args += [
            "-map",
            "[" + v + "]",
            "-frames:v",
            n,
            "-an",
            "-c:v",
            "libx264",
            "-preset",
            "fast",
            "-crf",
            crf,
            "-profile:v",
            "high",
            "-threads:v",
            7 if v == "big" else 4,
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
            seg / (res + "-temp.mp4"),
        ]
    encode(args, a, n)
    for res in ("4K", "HD"):
        p = seg / (res + "-temp.mp4")
        c = cv2.VideoCapture(str(p))
        assert int(c.get(cv2.CAP_PROP_FRAME_COUNT)) == n, (
            res,
            c.get(cv2.CAP_PROP_FRAME_COUNT),
            n,
        )
        assert round(c.get(cv2.CAP_PROP_FPS), 4) == 24
        c.release()
        os.replace(p, seq(a, res))
    print(time.ctime(), "encoded", a, flush=True)


def join(res, *, source=seg, target=dest):
    (source / (res + ".txt")).write_text(
        "ffconcat version 1.0\n"
        + "".join(
            f"file {seq(a, res).name}\nduration {(ranges[a] - a + 1) / 24:.7f}\n"
            for a in sorted(ranges)
        )
    )
    temp = target / (prefix + "-" + res + ".part.mp4")
    args = [
        "-f",
        "concat",
        "-safe",
        "0",
        "-i",
        source / (res + ".txt"),
        "-i",
        post / "Street-Christmas.wav",
        "-i",
        dest / (prefix + ".srt"),
        "-f",
        "ffmetadata",
        "-i",
        post / "chapters.txt",
        "-map",
        "0:v:0",
        "-map",
        "1:a:0",
        "-map",
        "2:s:0",
        "-map_metadata",
        "3",
        "-map_chapters",
        "3",
        "-metadata:s:a:0",
        "handler_name=Зимний вальс · музыка и звуки улицы",
        "-metadata:s:s:0",
        "language=rus",
        "-metadata:s:s:0",
        "handler_name=Названия мест",
        "-disposition:s:0",
        "0",
        "-c:s",
        "mov_text",
        "-c:a",
        "aac",
        "-b:a",
        "256k",
        "-ar",
        "48000",
        "-c:v",
        "copy",
        "-bsf:v",
        "h264_metadata=colour_primaries=1:transfer_characteristics=1:matrix_coefficients=1",
        *col,
        "-video_track_timescale",
        "24000",
        "-movflags",
        "+faststart",
        temp,
    ]
    run(args)
    disable_captions(temp)
    result = target / (prefix + "-" + res + ".mp4")
    os.replace(temp, result)
    print(time.ctime(), result, result.stat().st_size, flush=True)
    return result
