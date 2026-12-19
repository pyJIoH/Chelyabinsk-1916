"""Check the portable Blender scene in memory. No manifest or original project required."""

import math
import os
from pathlib import Path

import bpy


SHOTS = (1, 205, 301, 397, 517, 601, 721, 817, 925, 1033, 1153, 1237)
LANDMARKS = (
    "104 • Магазин М. Ф. Валеева",
    "112 • Дом А. Ф. Бейвеля",
    "С • Христорождественский собор",
    "Т92а • Пассаж братьев Яушевых",
    "Т92 • Особняк Яушевых",
    "М • Деревянный мост через Миасс",
    "60а • Свято-Троицкая церковь",
)


def require(condition, explanation):
    if not condition:
        raise RuntimeError(explanation)


def check_cameras(scene):
    require(
        (scene.frame_start, scene.frame_end, scene.frame_step) == (1, 1440, 1),
        "Expected frames 1–1440 at step 1",
    )
    render = scene.render
    require(math.isclose(render.fps / render.fps_base, 24.0), "Expected 24 fps")
    require(
        (render.resolution_x, render.resolution_y) == (3840, 2160),
        "Expected UHD camera framing",
    )
    markers = sorted(
        (m for m in scene.timeline_markers if m.camera), key=lambda m: m.frame
    )
    require(tuple(m.frame for m in markers) == SHOTS, "Unexpected camera cuts")
    for marker, stop in zip(markers, SHOTS[1:] + (scene.frame_end + 1,)):
        camera = marker.camera
        require(
            camera.type == "CAMERA" and camera.name in scene.objects,
            f"Invalid camera at frame {marker.frame}",
        )
        # Check both sides of each edit and the middle of the move.
        for number in (marker.frame, (marker.frame + stop - 1) // 2, stop - 1):
            scene.frame_set(number)
            require(scene.camera == camera, f"Camera does not switch at frame {number}")
            require(
                all(math.isfinite(v) for row in camera.matrix_world for v in row)
                and math.isfinite(camera.data.lens)
                and camera.data.lens > 0,
                f"Invalid camera transform or lens at frame {number}",
            )
        print(f"{marker.frame:4d}–{stop - 1:4d}  {camera.name}")


def check_street(scene):
    meshes = [
        obj for obj in scene.objects if obj.type == "MESH" and len(obj.data.polygons)
    ]
    for name in LANDMARKS:
        require(
            any(obj.name.startswith(name) for obj in meshes),
            f"Missing landmark: {name}",
        )
    require(
        any(obj.name.startswith("Кирпичные ворота и ограда") for obj in meshes),
        "Missing church gate",
    )
    require(
        sum(
            obj.name.startswith(("Дом с резными окнами", "Каменный дом"))
            for obj in meshes
        )
        >= 30,
        "Missing background buildings",
    )
    fir = bpy.data.collections.get("20 • Рождественская ёлка")
    require(fir and any(obj in meshes for obj in fir.objects), "Missing Christmas tree")
    print(f"Street geometry OK, {len(meshes)} nonempty mesh objects")


def check_assets():
    # The public build can use baked text geometry and external audio at edit time.
    # Only actual dependencies of the saved scene must be self-contained.
    require(not bpy.data.libraries, "Scene links to another Blender library")
    missing = []
    for name in ("images", "fonts", "sounds", "movieclips", "volumes", "cache_files"):
        packed = 0
        for item in getattr(bpy.data, name, ()):
            if not item.users or getattr(item, "source", None) in {
                "GENERATED",
                "VIEWER",
            }:
                continue
            if getattr(item, "packed_file", None) or getattr(item, "packed_files", ()):
                packed += 1
                continue
            if name == "fonts" and item.filepath in ("", "<builtin>"):
                continue
            missing.append(f"{name}: {item.name}")
        if packed:
            print(f"Packed {name}: {packed}")
    require(not missing, "Unpacked dependencies:\n" + "\n".join(missing))


def main():
    path = (
        Path(os.environ.get("KIR_SCENE", "assets/ultra.blend")).expanduser().resolve()
    )
    bpy.ops.wm.open_mainfile(filepath=str(path), load_ui=False)
    scene = bpy.context.scene
    check_cameras(scene)
    check_street(scene)
    check_assets()
    print(f"Standalone scene verified: {path.name}")


if __name__ == "__main__":
    main()
