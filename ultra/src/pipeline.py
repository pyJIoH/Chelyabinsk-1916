"""Rebuild the final Chelyabinsk film. Run via ./film from the checkout."""

import argparse
import contextlib
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess as sp
import sys
import tempfile

import cv2 as cv
import numpy as np
import master
import rolling
from movie import base, dest, ff, post, seg, tmp

ROOT = Path(__file__).resolve().parents[2]
SCENE = Path("assets/ultra.blend")
CACHE = base / "cache"
RECEIPT = CACHE / "receipts"
FORMATS = ("4K", "HD", "Mobile")
SAMPLES = {
    1: 24,
    121: 24,
    205: 30,
    301: 25,
    397: 24,
    517: 27,
    601: 24,
    721: 26,
    817: 26,
    925: 22,
    1033: 23,
    1153: 22,
    1237: 25,
    1321: 26,
}
PROOF = (51, 251, 327, 487, 657, 781, 889, 976, 1118, 1363)
sha = rolling.scene_digest


def read_json(p):
    return json.loads(p.read_text(encoding="utf-8"))


def install_scene():
    spec = read_json(Path("assets/scene.json"))
    if not SCENE.exists():
        part = SCENE.with_suffix(".part")
        print(f"Downloading {spec['bytes'] / 1e6:.0f} MB from GitHub Releases")
        sp.run(
            [
                "curl",
                "-q",
                "--fail",
                "--location",
                "--retry",
                "3",
                "--proto",
                "=https",
                "--progress-bar",
                "--output",
                str(part),
                spec["url"],
            ],
            check=True,
        )
        if part.stat().st_size != spec["bytes"] or sha(part) != spec["sha256"]:
            raise RuntimeError(
                "Download failed checksum. Check your connection and run again."
            )
        part.replace(SCENE)
    digest = sha(SCENE)
    if digest != spec["sha256"]:
        raise RuntimeError(
            "Local assets/ultra.blend differs from the release. Back it up and move it aside before fetching."
        )
    print(f"Verified {SCENE}  {digest[:16]}")
    return digest


def blender(script, *args):
    binary = os.getenv("BLENDER") or shutil.which("blender")
    if not binary and sys.platform == "darwin":
        binary = "/Applications/Blender.app/Contents/MacOS/Blender"
    if not binary or not Path(binary).is_file():
        raise RuntimeError("Set BLENDER to the Blender executable.")
    env = dict(os.environ, KIR_SCENE=str(SCENE.resolve()), PYTHONHASHSEED="1916")
    env.pop("SHARP", None)
    sp.run(
        [
            binary,
            "-b",
            "--factory-startup",
            "--disable-autoexec",
            "--python-exit-code",
            "1",
            "--python",
            f"ultra/src/{script}.py",
            "--",
            *map(str, args),
        ],
        check=True,
        env=env,
    )


def compile_snow():
    src = base / "src/flakes.cpp"
    lib = CACHE / "flakes.so"
    link = "-dynamiclib" if sys.platform == "darwin" else "-shared"
    out = lib.with_suffix(".tmp")
    sp.run(
        [
            os.getenv("CXX", "c++"),
            "-std=c++17",
            "-O3",
            "-fPIC",
            link,
            str(src),
            "-o",
            str(out),
        ],
        check=True,
    )
    out.replace(lib)
    # Fail before any long render if the subtitle filter or encoder is unavailable.
    for cmd, term in [("-filters", " ass "), ("-encoders", "libx264")]:
        line = sp.check_output([ff, "-hide_banner", cmd], text=True)
        if term not in line:
            raise RuntimeError(f"FFmpeg lacks {term.strip()} support")
    import weather

    print("FFmpeg, snow and camera data OK", ff)


def run_script(name, *args):
    sp.run([sys.executable, "-u", f"ultra/src/{name}.py", *args], check=True)


def preview():
    """Seven landmarks plus details. Lower-quality previews cannot enter the render cache."""
    path = base / "preview"
    blender("rolling", path, 2, 25, *PROOF)
    pictures = [cv.imread(str(path / f"{n:04}.png")) for n in PROOF]
    sheet = np.vstack(
        [np.hstack(pictures[i : i + 2]) for i in range(0, len(pictures), 2)]
    )
    if not cv.imwrite(str(dest / "preview.jpg"), sheet, [cv.IMWRITE_JPEG_QUALITY, 92]):
        raise RuntimeError("Could not save preview.jpg")
    print("Saved output/preview.jpg")


def limits(start):
    return max(start, 51), min(master.ranges[start], 1363)


def render(start, digest):
    lo, hi = limits(start)
    spp = SAMPLES[start]
    for a in range(lo, hi + 1, 60):
        b = min(a + 59, hi)
        if all(
            rolling.valid_frame(base / f"frames/{f:04}.png", digest, f, spp, 100)
            for f in range(a, b + 1)
        ):
            continue
        blender("rolling", base / "frames", spp, 100, f"{a}-{b}")


@contextlib.contextmanager
def original_frames(archive, start, manifest):
    """Private lossless source plates stay on the owner's machine. Decode one shot at a time."""
    lo, hi = limits(start)
    src = archive / f"{lo:04}-{hi:04}.mkv"
    if not src.is_file() or sha(src) != manifest[src.name]:
        raise RuntimeError(f"Missing or changed original plate: {src}")
    with tempfile.TemporaryDirectory(prefix="frames-", dir=CACHE) as scratch:
        cmd = [
            ff,
            "-nostdin",
            "-v",
            "error",
            "-xerror",
            "-threads",
            "5",
            "-i",
            str(src),
            "-filter_threads",
            "3",
            "-pix_fmt",
            "bgr24",
            "-f",
            "rawvideo",
            "-",
        ]
        with sp.Popen(cmd, stdout=sp.PIPE) as proc:
            try:
                count = 3840 * 2160 * 3
                for f in range(lo, hi + 1):
                    raw = proc.stdout.read(count)
                    if len(raw) != count:
                        raise RuntimeError(f"Truncated source frame {f}")
                    pixels = np.frombuffer(raw, np.uint8).reshape(2160, 3840, 3)
                    if not cv.imwrite(
                        str(Path(scratch) / f"{f:04}.png"),
                        pixels,
                        [cv.IMWRITE_PNG_COMPRESSION, 0],
                    ):
                        raise RuntimeError("Could not write scratch frame")
                if proc.stdout.read(1) or proc.wait():
                    raise RuntimeError(
                        f"Unexpected frame count or decode error in {src}"
                    )
            finally:
                if proc.poll() is None:
                    proc.terminate()
        os.environ["ULTRA_FRAMES"] = scratch
        try:
            yield
        finally:
            os.environ.pop("ULTRA_FRAMES", None)


def edit_key(source):
    # Include scripts and artwork to invalidate cached segments on any visual edit.
    paths = sorted((base / "src").glob("*.py")) + [
        base / "src/flakes.cpp",
        base / "ref/present.jpg",
        post / "lens.npz",
        post / "breath.npz",
        post / "chimneys.json",
        Path("requirements.txt"),
    ]
    config = [source, sys.platform, cv.__version__, np.__version__, sha(ff), SAMPLES]
    return hashlib.sha256(
        json.dumps([config, [sha(p) for p in paths]]).encode()
    ).hexdigest()


def current(a, key):
    receipt = RECEIPT / f"{a:04}.json"
    try:
        meta = read_json(receipt)
        if meta["input"] != key:
            return False
        return all(sha(master.seq(a, r)) == meta[r] for r in FORMATS)
    except (KeyError, ValueError, TypeError, OSError):
        return False


def grade(start):
    import mobile

    if start == 1:
        import matte, printplate

        matte.generate()
        first = mobile.frame(51)
        for name, im, func in [
            ("still", first, printplate.contact),
            ("still-mobile", mobile.crop(first, 51), mobile.contact),
        ]:
            out = post / (name + ".png")
            if not cv.imwrite(str(out), im):
                raise RuntimeError(f"Could not write {out}")
            func(out)
    master.one(start)
    mobile.portrait(start)


def assemble(archive):
    """Reproduce the original masters without altering the local source clips."""
    receipt = read_json(Path("assets/master.json"))
    if not archive.is_dir():
        raise RuntimeError(
            "No private archive of encoded segments. Use ./film build to render the public scene."
        )
    with tempfile.TemporaryDirectory(prefix="assemble-", dir=CACHE) as tmp_dir:
        scratch = Path(tmp_dir)
        for fmt in FORMATS:
            for a in master.order:
                name = master.seq(a, fmt).name
                source = archive / name
                if not source.is_file() or sha(source) != receipt["segments"][name]:
                    raise RuntimeError(f"Missing or changed original segment: {name}")
                (scratch / name).symlink_to(source.resolve())
        master.meta()
        ready = []
        for fmt in FORMATS:
            output = master.join(fmt, source=scratch, target=scratch)
            if sha(output) != receipt["output"][fmt]:
                raise RuntimeError(
                    f"{fmt} differs from the original master. Check FFmpeg, soundtrack and metadata, "
                    "or use ./film build to create a new render."
                )
            ready.append(output)
        for output in ready:
            output.replace(dest / output.name)
            print(f"Original SHA-256 verified: {dest / output.name}")


def build(args):
    archive = args.plates
    if archive:
        manifest = read_json(Path("assets/plates.json"))
        if not all((archive / name).is_file() for name in manifest):
            raise RuntimeError(
                "--plates expects a local folder of 14 original lossless MKV files."
            )
        source = sha(Path("assets/plates.json"))
    else:
        source = install_scene()
        blender("packcheck")
    import mobile

    master.titles()
    master.meta()
    mobile.phoneass()
    key = edit_key(source)
    for a in master.order:
        if not args.reedit and current(a, key):
            print(f"Checked segment {a} (cached)")
            continue
        print(f"Preparing {a}–{master.ranges[a]}")
        if archive:
            with original_frames(archive, a, manifest):
                grade(a)
        else:
            render(a, source)
            grade(a)
        record = dict(input=key, **{r: sha(master.seq(a, r)) for r in FORMATS})
        (RECEIPT / f"{a:04}.json").write_text(json.dumps(record, indent=2) + "\n")
    for fmt in FORMATS:
        master.join(fmt)
    run_script("verify")


def main():
    os.chdir(ROOT)
    if not __debug__:
        raise RuntimeError("Please disable Python -O when running the film checks.")
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    sub.add_parser("fetch", help="Fetch and checksum the packed scene")
    sub.add_parser(
        "doctor", help="Check scene, cameras, encoder and compositing dependencies"
    )
    sub.add_parser("preview", help="Render a small contact sheet in Blender")
    saved = sub.add_parser(
        "assemble",
        help="Recreate the exact masters from a private archive of final segments",
    )
    saved.add_argument(
        "folder",
        nargs="?",
        type=Path,
        default=base / "archive",
        help="Local folder with all 42 original segments (default: ultra/archive)",
    )
    b = sub.add_parser("build", help="Render and assemble the 60 s Ultra films")
    b.add_argument(
        "--plates",
        type=Path,
        help="Optional local archive of the original ungraded frames",
    )
    b.add_argument(
        "--reedit",
        action="store_true",
        help="Re-encode even matching segments, keeping valid rendered frames",
    )
    sub.add_parser(
        "verify", help="Check final movies, captions, camera paths and stability"
    )
    args = parser.parse_args()
    for folder in [dest / "ultra", tmp, post, seg, RECEIPT]:
        folder.mkdir(parents=True, exist_ok=True)
    os.environ.pop("ULTRA_FRAMES", None)
    with (CACHE / "active.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise RuntimeError("A build is already active in this checkout.")
        if args.action == "fetch":
            install_scene()
        elif args.action == "assemble":
            assemble(args.folder)
        elif args.action == "verify":
            run_script("verify")
            run_script("checktitles")
            run_script("pathcheck")
            run_script("steady_pixels", "--format", "all", "--strict")
        else:
            compile_snow()
            if args.action == "build":
                build(args)
            else:
                install_scene()
                blender("packcheck")
                if args.action == "preview":
                    preview()
                else:
                    run_script("pathcheck")


if __name__ == "__main__":
    try:
        main()
    except (OSError, RuntimeError, sp.CalledProcessError) as e:
        sys.exit(f"Build failed: {e}")
