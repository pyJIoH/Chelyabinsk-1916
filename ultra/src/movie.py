"""Edit the twelve 24 fps shots. All input numbers are 1-based Blender frames."""

from pathlib import Path
from inscriptions import places, legends
import os, sys, subprocess as sp
from imageio_ffmpeg import get_ffmpeg_exe

ff = get_ffmpeg_exe()
base = Path("ultra")
tmp = base / "tests"
post = base / "post"
dest = Path("output")
seg = base / "segments"
prefix = "Кировка-1916-Ультрареализм"
size = "3840x2160"
fps = 24
grade = (
    "curves=r='0/.015 .129/.131 .294/.306 .542/.592 .776/.856 1/1':g='0/.023 .145/.161 .32/.347 .55/.584 .868/.912 1/.99':b='0/.042 .167/.212 .361/.414 .591/.634 .862/.908 1/.973',"
    "scale=in_range=full:out_range=tv:out_color_matrix=bt709,format=yuv444p,eq=saturation=1.013:contrast=1.029,"
    "unsharp=5:5:0.156:3:3:0,vignette=angle=PI/8.79:eval=init:dither=0"
)
col = [
    "-color_range",
    "tv",
    "-colorspace",
    "bt709",
    "-color_primaries",
    "bt709",
    "-color_trc",
    "bt709",
]


def run(args, quiet="error"):
    return sp.run(
        [
            ff,
            "-v",
            quiet,
            "-nostdin",
            "-y",
            "-filter_threads",
            "5",
            "-filter_complex_threads",
            "5",
            *map(str, args),
        ],
        check=True,
    )


def still(source):
    return ["-loop", "1", "-framerate", "24", "-threads", "2", "-i", str(source)]


def raw(twin=False):
    return [
        "-f",
        "rawvideo",
        "-pixel_format",
        "bgr24",
        "-video_size",
        "3840x4320" if twin else size,
        "-framerate",
        24,
        "-i",
        "pipe:0",
    ]


def encode(args, a, n):
    from weather import frames

    cmd = [
        ff,
        "-v",
        "error",
        "-nostdin",
        "-y",
        "-filter_threads",
        "5",
        "-filter_complex_threads",
        "5",
        *map(str, args),
    ]
    with sp.Popen(cmd, stdin=sp.PIPE) as proc:
        try:
            live = frames(a, n)
            if a == 1:
                from printplate import pair

                live = pair(live)
            for data in live:
                proc.stdin.write(data)
        except BrokenPipeError:
            pass
        proc.stdin.close()
        if proc.wait() != 0:
            raise sp.CalledProcessError(proc.returncode, cmd)


def alpha(track):
    return [
        "-stream_loop",
        "-1",
        "-f",
        "rawvideo",
        "-pixel_format",
        "gray",
        "-video_size",
        "960x540",
        "-framerate",
        24,
        "-i",
        post / (track + ".y"),
    ]


def titles():
    a = [
        """[Script Info]
Title: Челябинскъ
ScriptType: v4.00+
PlayResX: 3840
PlayResY: 2160
ScaledBorderAndShadow: yes
YCbCr Matrix: TV.709

[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
Style: City,Baskerville,427,&H0025221C,&H0025221C,&H00373229,&H60251D19,0,0,0,0,100,100,4,0,1,0,0,5,0,0,0,1
Style: Date,Times New Roman,135,&H0036342F,&H0036342F,&H0038342F,&H0025221D,0,0,0,0,100,100,8,0,1,0,0,5,0,0,0,1
Style: Today,Baskerville,126,&H00282119,&H00282119,&H76FFF8E8,&HFFE2D3CA,0,0,0,0,100,100,1,0,1,2.3,0,5,0,0,0,1
Style: Photo,Arial,48,&H00332A21,&H00332A21,&H77FFFAF2,&HFFFDFFEA,0,0,0,0,100,100,1,0,1,1.7,0,5,0,0,0,1

[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text"""
    ]

    def put(u, v, m, params, txt):
        a.append(
            "Dialogue: 3,0:00:"
            + f"{u:05.2f}"
            + ",0:00:"
            + f"{v:05.2f}"
            + ","
            + m
            + ",,0,0,0,,{"
            + params
            + "}"
            + txt
        )

    put(0, 3.83, "City", r"\pos(1920,308)\fad(0,1260)", "Челябинскъ")
    put(0, 3.58, "Date", r"\pos(1924,571)\fad(0,1160)", "Рождество  ·  1916")
    put(
        0,
        3.58,
        "Date",
        r"\pos(1920,700)\fs68\i1\fsp1.4\1c&H454545&\fad(0,1160)",
        "Автор — Алексей Сайбель",
    )
    for s in [-1, 1]:

        def mark(coords):
            pt = [(1920 + s * (623 + x), 569 + y) for x, y in coords]
            put(
                0,
                3.58,
                "City",
                r"\an7\pos(0,0)\fsp0\p1\fad(0,1160)",
                "m %d %d l " % pt[0] + " ".join("%d %d" % p for p in pt[1:]),
            )

        mark([(-17, 0), (0, -17), (17, 0), (0, 17), (-17, 0)])
        mark([(8, -2), (478, -1), (478, 1), (8, 2), (8, -2)])
        mark([(489, 0), (496, -6), (503, 0), (496, 6), (489, 0)])
    (post / "opening.ass").write_text("\n".join(a) + "\n")
    a = a[:1]
    legends(post, a[0])
    put(2.26, 5.1, "Today", r"\pos(1920,1959)\fad(558,0)", "Кировка · 2026")
    put(2.51, 5.1, "Photo", r"\pos(1920,2055)\fad(484,0)", "Фото Vsatinet  ·  CC0 1.0")
    (post / "closing.ass").write_text("\n".join(a) + "\n")


def track(id, out):
    return f"[{id}:v]scale=3840:2160:in_range=full:out_range=full:flags=bicubic,format=gray,mergeplanes=format=yuv444p:map0s=0:map1s=0:map2s=0,setparams=range=tv:colorspace=bt709,setsar=1[{out}]"


def opening():
    args = raw(True) + alpha("colour")
    graph = [
        track(1, "radius"),
        "[0:v]split=2[upper][lower]",
        f"[upper]crop=3840:2160:0:0,trim=end_frame=120,{grade},setsar=1[live]",
        "[lower]crop=3840:2160:0:2160,scale=in_range=full:out_range=tv:out_color_matrix=bt709,format=yuv444p,hue=s=0,trim=end_frame=120,setsar=1[image]",
        "[image][live][radius]maskedmerge,trim=end_frame=120[out]",
    ]
    return args, ";".join(graph)


def closing():
    args = raw() + still(base / "ref/present.jpg")
    graph = [
        f"[0:v]trim=end_frame=120,{grade},setsar=1,format=yuv444p[a]",
        "[1:v]crop=3840:2160:0:200,scale=in_range=full:out_range=tv:in_color_matrix=bt601:out_color_matrix=bt709:flags=lanczos,format=yuv444p,setsar=1,trim=end_frame=120[b]",
        "[a][b]blend=all_expr='A*(1-st(0,clip((N-9)/47,0,1)*clip((N-9)/47,0,1)*(3-2*clip((N-9)/47,0,1))))+B*ld(0)',ass=ultra/post/closing.ass,trim=end_frame=120[out]",
    ]
    return args, ";".join(graph)


if __name__ == "__main__":
    titles()
