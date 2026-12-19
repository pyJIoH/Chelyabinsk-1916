"""Resume a Cycles sequence with a per-frame, self-contained PNG receipt.

Run from the project root, for example:
    blender -b --factory-startup --disable-autoexec --python-exit-code 1 \
        -P ultra/src/rolling.py -- previews 2 25 51 889 1033-1035
    python ultra/src/rolling.py --check previews 2 25 51 889 1033-1035

KIR_SCENE defaults to assets/ultra.blend. CYCLES_DEVICE defaults to auto.
CPU, METAL, OPTIX, CUDA, HIP and ONEAPI can be requested explicitly.
The read-only validation API uses only the Python standard library.
"""

import argparse
import hashlib
import os
from pathlib import Path
import struct
import sys
import tempfile
import time
import zlib

RESOLUTION = (3840, 2160)
GPU_TYPES = ("METAL", "OPTIX", "CUDA", "HIP", "ONEAPI")
PNG = b"\x89PNG\r\n\x1a\n"
IEND = b"\0\0\0\0IEND\xaeB\x60\x82"


def scene_digest(path):
    """Calculate this once for an entire batch of frames."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as fh:
        for block in iter(lambda: fh.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _tag(digest, frame, samples, percent, motion_blur):
    # Bump this revision if the render recipe changes.
    return (
        f"Kirovka\0v1 scene={digest} frame={frame} samples={samples} "
        f"percent={percent} blur={int(motion_blur)} sha256="
    ).encode("ascii")


def _receipt(body, tag):
    # Legal PNG tEXt chunk, stored just before IEND. No sidecar files.
    text = b"tEXt" + tag + hashlib.sha256(body).hexdigest().encode("ascii")
    return struct.pack(">I", len(text) - 4) + text + struct.pack(">I", zlib.crc32(text))


def _header(percent):
    w, h = (x * percent // 100 for x in RESOLUTION)
    # PNG, 8-bit RGB, standard compression and filters, no interlacing.
    return PNG + struct.pack(">I4sIIBBBBB", 13, b"IHDR", w, h, 8, 2, 0, 0, 0)


def valid_frame(path, digest, frame, samples, percent, *, motion_blur=True):
    """Verify the settings, dimensions, and every byte of a previously sealed PNG."""
    tag = _tag(digest, frame, samples, percent, motion_blur)
    try:
        data = Path(path).read_bytes()
    except OSError:
        return False
    if not data.startswith(_header(percent)) or not data.endswith(IEND):
        return False
    offset = len(data) - len(IEND) - (12 + len(tag) + 64)
    if offset < 33:
        return False
    body = memoryview(data)[:offset]
    return data[offset:] == _receipt(body, tag) + IEND


def _validate_pixels(data, percent):
    """Check PNG chunks and fully inflate the raster once, before issuing a receipt."""
    if not data.startswith(_header(percent)) or not data.endswith(IEND):
        raise ValueError("Wrong PNG size or format, or missing IEND")
    width, height = (n * percent // 100 for n in RESOLUTION)
    stride = 1 + 3 * width
    expected = height * stride
    reader = zlib.decompressobj()
    offset, total = len(PNG), 0
    end = len(data) - len(IEND)
    while offset < end:
        length, kind = struct.unpack_from(">I4s", data, offset)
        stop = offset + 8 + length
        if stop + 4 > end:
            raise ValueError("Truncated PNG chunk")
        crc = struct.unpack_from(">I", data, stop)[0]
        if zlib.crc32(memoryview(data)[offset + 4 : stop]) != crc:
            raise ValueError(f"PNG checksum error in {kind!r}")
        if kind == b"IDAT":
            pixels = reader.decompress(data[offset + 8 : stop], expected - total + 1)
            if total + len(pixels) > expected or reader.unused_data:
                raise ValueError("Unexpected image data")
            if any(f > 4 for f in pixels[(-total) % stride :: stride]):
                raise ValueError("Invalid PNG scanline")
            total += len(pixels)
        offset = stop + 4
    if not reader.eof or total != expected:
        raise ValueError("Incomplete PNG raster")


def _publish(tmp, out, digest, frame, samples, percent, blur):
    data = tmp.read_bytes()
    _validate_pixels(data, percent)
    body = memoryview(data)[: -len(IEND)]
    tag = _tag(digest, frame, samples, percent, blur)
    with tmp.open("r+b") as fh:
        fh.seek(len(body))
        fh.write(_receipt(body, tag) + IEND)
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp, out)


def _use_cpu(scene):
    scene.cycles.device = "CPU"
    scene.cycles.denoising_use_gpu = False
    scene.render.compositor_device = "CPU"
    print("Cycles device CPU", flush=True)


def _select_device(bpy, scene, request):
    if request == "CPU":
        _use_cpu(scene)
        return
    prefs = bpy.context.preferences.addons["cycles"].preferences
    for backend in GPU_TYPES if request == "AUTO" else (request,):
        try:
            prefs.compute_device_type = backend
            devices = prefs.get_devices_for_type(backend)
        except (TypeError, ValueError, RuntimeError):
            # This build/platform may not include the requested backend.
            continue
        names = []
        for device in devices:
            device.use = device.type == backend and getattr(
                device, "meets_driver_requirement", True
            )
            if device.use:
                names.append(device.name)
        if names:
            scene.cycles.device = "GPU"
            scene.cycles.denoising_use_gpu = True
            scene.render.compositor_device = "GPU"
            print(f"Cycles device {backend} ({', '.join(names)})", flush=True)
            return
    if request != "AUTO":
        raise RuntimeError(
            f"No compatible {request} device. Try CYCLES_DEVICE=auto or CPU."
        )
    _use_cpu(scene)


def _settings(scene, samples, percent, blur):
    render = scene.render
    render.engine = "CYCLES"
    render.use_persistent_data = True
    render.use_sequencer = False
    render.use_border = False
    render.resolution_x, render.resolution_y = RESOLUTION
    render.resolution_percentage = percent
    render.image_settings.file_format = "PNG"
    render.image_settings.color_depth = "8"
    render.image_settings.color_mode = "RGB"
    render.image_settings.compression = 8
    render.use_motion_blur = blur
    render.motion_blur_shutter = 0.413
    scene.cycles.samples = samples
    scene.cycles.use_adaptive_sampling = samples > 6
    scene.cycles.adaptive_threshold = 0.043
    scene.cycles.adaptive_min_samples = min(samples, 6)
    scene.cycles.denoising_quality = "HIGH"


def render_frames(path, dest, digest, frames, samples, percent, blur):
    import bpy

    request = os.environ.get("CYCLES_DEVICE", "auto").strip().upper()
    if request not in ("AUTO", "CPU", *GPU_TYPES):
        raise ValueError("CYCLES_DEVICE must be auto, CPU, or " + ", ".join(GPU_TYPES))
    bpy.ops.wm.open_mainfile(filepath=str(path), load_ui=False)
    scene = bpy.context.scene
    _settings(scene, samples, percent, blur)
    _select_device(bpy, scene, request)
    dest.mkdir(exist_ok=True, parents=True)
    print(f"Render {samples} spp, {percent}%, motion blur {blur}", flush=True)
    start = time.perf_counter()
    for n, frame in enumerate(frames, 1):
        then = time.perf_counter()
        if not scene.frame_start <= frame <= scene.frame_end:
            raise ValueError(f"Frame {frame} outside scene range")
        scene.frame_set(frame)
        out = dest / f"{frame:04}.png"
        # Render privately, publish atomically. A failed replacement leaves the old file intact.
        with tempfile.TemporaryDirectory(prefix=".render-", dir=dest) as folder:
            tmp = Path(folder) / out.name
            scene.render.filepath = str(tmp)
            try:
                result = bpy.ops.render.render(write_still=True)
            except RuntimeError as exc:
                if request != "AUTO" or scene.cycles.device != "GPU":
                    raise
                print(f"GPU render failed ({exc}). Retrying on CPU.", flush=True)
                _use_cpu(scene)
                result = bpy.ops.render.render(write_still=True)
            if "FINISHED" not in result or not tmp.is_file():
                raise RuntimeError(f"Rendering stopped before completing frame {frame}")
            _publish(tmp, out, digest, frame, samples, percent, blur)
        now = time.perf_counter()
        print(
            f"Frame {frame} {scene.camera.name} took {now - then:.3f} "
            f"avg {(now - start) / n:.3f}",
            flush=True,
        )


def main(argv):
    parser = argparse.ArgumentParser(
        description="Render or validate frames of Kirovka."
    )
    parser.add_argument("--check", action="store_true", help="validate without Blender")
    parser.add_argument("folder", type=Path)
    parser.add_argument("samples", type=int)
    parser.add_argument("percent", type=int)
    parser.add_argument("frames", nargs="+", help="single frames or inclusive ranges")
    args = parser.parse_args(argv)
    if args.samples < 1 or not 1 <= args.percent <= 100:
        parser.error("samples must be positive and percent must be 1–100")
    frames = {}
    for term in args.frames:
        first, _, last = term.partition("-")
        try:
            a, b = int(first), int(last) if "-" in term else int(first)
        except ValueError:
            parser.error(f"Invalid frame selector {term!r}")
        if not 1 <= a <= b <= 1440:
            parser.error(f"Expected ascending frames in 1–1440, got {term!r}")
        frames.update(dict.fromkeys(range(a, b + 1)))

    path = (
        Path(os.environ.get("KIR_SCENE", "assets/ultra.blend")).expanduser().resolve()
    )
    dest = args.folder.expanduser().resolve()
    digest = scene_digest(path)
    blur = "SHARP" not in os.environ
    missing = [
        f
        for f in frames
        if not valid_frame(
            dest / f"{f:04}.png",
            digest,
            f,
            args.samples,
            args.percent,
            motion_blur=blur,
        )
    ]
    print(
        f"{len(frames) - len(missing)}/{len(frames)} valid frames in {dest}", flush=True
    )
    if args.check:
        if missing:
            print("Missing, damaged or incompatible:", *missing)
            raise SystemExit(1)
    elif missing:
        render_frames(path, dest, digest, missing, args.samples, args.percent, blur)


if __name__ == "__main__":
    main(sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else sys.argv[1:])
