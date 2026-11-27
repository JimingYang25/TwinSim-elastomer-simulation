"""Stage s05: Headless Blender Cycles GPU render and NPZ->Blender round-trip check."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import bpy  # type: ignore
import numpy as np


def parse_args() -> argparse.Namespace:
    argv = sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else []
    parser = argparse.ArgumentParser()
    parser.add_argument("--npz", required=True, type=Path)
    parser.add_argument("--out-dir", required=True, type=Path)
    parser.add_argument("--frames", nargs="+", type=int, default=[0])
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--samples", type=int, default=64)
    parser.add_argument("--res-x", type=int, default=640)
    parser.add_argument("--res-y", type=int, default=480)
    parser.add_argument("--device-pref", type=str, default="OPTIX")
    parser.add_argument("--roundtrip-json", type=Path, required=True)
    parser.add_argument("--tag", type=str, default="m0")
    return parser.parse_args(argv)


def configure_cycles_gpu(scene: bpy.types.Scene, pref_order: list[str]) -> dict:
    scene.render.engine = "CYCLES"
    prefs = bpy.context.preferences.addons["cycles"].preferences

    chosen_backend = None
    enabled_gpus: list[dict] = []
    all_seen: dict[str, list[dict]] = {}

    for backend in pref_order:
        try:
            prefs.compute_device_type = backend
            if hasattr(prefs, "refresh_devices"):
                prefs.refresh_devices()
            prefs.get_devices()
            devs = []
            gpus = []
            for d in prefs.devices:
                info = {"name": d.name, "type": d.type, "id": getattr(d, "id", "")}
                devs.append(info)
                if d.type == backend:
                    d.use = True
                    gpus.append(info)
                else:
                    d.use = False
            all_seen[backend] = devs
            if gpus and chosen_backend is None:
                chosen_backend = backend
                enabled_gpus = gpus
                break
        except Exception as exc:
            all_seen[backend] = [{"error": repr(exc)}]

    if not enabled_gpus or chosen_backend is None:
        raise RuntimeError(
            f"No GPU device available in Cycles (CPU fallback forbidden). Probed: {all_seen}"
        )

    scene.cycles.device = "GPU"
    return {
        "chosen_backend": chosen_backend,
        "enabled_gpus": enabled_gpus,
        "probed_backends": all_seen,
    }


def setup_scene(scene: bpy.types.Scene, args: argparse.Namespace) -> None:
    # Clear default objects
    bpy.ops.object.select_all(action="SELECT")
    bpy.ops.object.delete(use_global=False)

    scene.unit_settings.system = "METRIC"
    scene.unit_settings.scale_length = 1.0

    scene.render.resolution_x = args.res_x
    scene.render.resolution_y = args.res_y
    scene.render.resolution_percentage = 100

    scene.cycles.samples = args.samples
    scene.cycles.use_denoising = False
    scene.cycles.seed = args.seed
    if hasattr(scene.cycles, "use_animated_seed"):
        scene.cycles.use_animated_seed = False

    # World background
    world = bpy.data.worlds.new("M0World")
    scene.world = world
    world.use_nodes = True
    bg = world.node_tree.nodes.get("Background")
    if bg:
        bg.inputs[0].default_value = (0.04, 0.04, 0.05, 1.0)
        bg.inputs[1].default_value = 1.0

    # Camera looking at gel top (0,0,0)
    cam_data = bpy.data.cameras.new("M0Camera")
    cam_data.clip_start = 1e-4
    cam_data.clip_end = 10.0
    cam_data.lens = 24.0
    cam_obj = bpy.data.objects.new("M0Camera", cam_data)
    scene.collection.objects.link(cam_obj)
    cam_obj.location = (0.015, -0.015, 0.013)
    direction = cam_obj.location - cam_obj.location.copy()
    from mathutils import Vector  # type: ignore

    look = Vector((0.0, 0.0, -0.0015)) - cam_obj.location
    cam_obj.rotation_euler = look.to_track_quat("-Z", "Y").to_euler()
    scene.camera = cam_obj

    # Area light
    light_data = bpy.data.lights.new("M0Light", type="AREA")
    light_data.energy = 0.08
    light_data.size = 0.015
    light_obj = bpy.data.objects.new("M0Light", light_data)
    scene.collection.objects.link(light_obj)
    light_obj.location = (0.012, 0.008, 0.025)
    look_l = Vector((0.0, 0.0, 0.0)) - light_obj.location
    light_obj.rotation_euler = look_l.to_track_quat("-Z", "Y").to_euler()


def build_mesh_obj(name: str, verts: np.ndarray, tris: np.ndarray, color: tuple[float, float, float, float]) -> bpy.types.Object:
    mesh = bpy.data.meshes.new(name)
    mesh.from_pydata(verts.tolist(), [], tris.tolist())
    mesh.update()
    obj = bpy.data.objects.new(name, mesh)
    bpy.context.scene.collection.objects.link(obj)
    mat = bpy.data.materials.new(f"{name}_mat")
    mat.use_nodes = True
    bsdf = mat.node_tree.nodes.get("Principled BSDF")
    if bsdf:
        bsdf.inputs["Base Color"].default_value = color
        bsdf.inputs["Roughness"].default_value = 0.35
    obj.data.materials.append(mat)
    return obj


def main() -> int:
    args = parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    args.roundtrip_json.parent.mkdir(parents=True, exist_ok=True)

    data = np.load(args.npz)
    surf_tris = data["surface_triangles"].astype(np.int32)
    frame_pos = data["frame_positions"].astype(np.float64)
    timestamps = data["timestamps"].astype(np.float64)

    has_indenter = "indenter_rest_verts" in data and "indenter_tris" in data and "indenter_frame_pos" in data
    if has_indenter:
        ind_tris = data["indenter_tris"].astype(np.int32)
        ind_pos = data["indenter_frame_pos"].astype(np.float64)

    scene = bpy.context.scene
    setup_scene(scene, args)
    pref_order = ["OPTIX", "CUDA"] if args.device_pref.upper() == "OPTIX" else ["CUDA", "OPTIX"]
    gpu_info = configure_cycles_gpu(scene, pref_order)

    gel_obj = build_mesh_obj("GelSurface", frame_pos[0], surf_tris, (0.25, 0.62, 0.85, 1.0))
    ind_obj = (
        build_mesh_obj("Indenter", ind_pos[0], ind_tris, (0.85, 0.38, 0.22, 1.0))
        if has_indenter
        else None
    )

    n_verts = frame_pos.shape[1]
    n_tris = surf_tris.shape[0]
    frame_records: list[dict] = []

    for fidx in args.frames:
        expected = frame_pos[fidx]
        gel_obj.data.vertices.foreach_set("co", expected.astype(np.float32).ravel())
        gel_obj.data.update()

        if ind_obj is not None:
            ind_obj.data.vertices.foreach_set("co", ind_pos[fidx].astype(np.float32).ravel())
            ind_obj.data.update()

        # Round-trip verification via foreach_get
        buf = np.empty(n_verts * 3, dtype=np.float32)
        gel_obj.data.vertices.foreach_get("co", buf)
        got = buf.reshape(n_verts, 3).astype(np.float64)
        max_abs_err = float(np.max(np.abs(got - expected)))
        mean_abs_err = float(np.mean(np.abs(got - expected)))

        # Render PNG
        png_path = args.out_dir / f"{args.tag}_frame_{fidx:04d}.png"
        scene.render.image_settings.file_format = "PNG"
        scene.render.image_settings.color_mode = "RGB"
        scene.render.image_settings.color_depth = "8"
        scene.render.filepath = str(png_path)
        t0 = time.perf_counter()
        bpy.ops.render.render(write_still=True)
        dt_png = time.perf_counter() - t0

        # Render float EXR
        exr_path = args.out_dir / f"{args.tag}_frame_{fidx:04d}.exr"
        scene.render.image_settings.file_format = "OPEN_EXR"
        scene.render.image_settings.color_mode = "RGBA"
        scene.render.image_settings.color_depth = "32"
        scene.render.filepath = str(exr_path)
        t1 = time.perf_counter()
        bpy.ops.render.render(write_still=True)
        dt_exr = time.perf_counter() - t1

        frame_records.append(
            {
                "frame_index": int(fidx),
                "sim_time_s": float(timestamps[fidx]),
                "npz_vertex_count": int(n_verts),
                "blender_vertex_count": int(len(gel_obj.data.vertices)),
                "npz_tri_count": int(n_tris),
                "blender_poly_count": int(len(gel_obj.data.polygons)),
                "roundtrip_max_abs_err_m": max_abs_err,
                "roundtrip_mean_abs_err_m": mean_abs_err,
                "png_path": str(png_path),
                "exr_path": str(exr_path),
                "render_time_png_s": round(dt_png, 3),
                "render_time_exr_s": round(dt_exr, 3),
            }
        )

    out_payload = {
        "blender_version": bpy.app.version_string,
        "gpu_info": gpu_info,
        "seed": args.seed,
        "samples": args.samples,
        "denoiser": False,
        "resolution": [args.res_x, args.res_y],
        "frames": frame_records,
    }
    args.roundtrip_json.write_text(json.dumps(out_payload, indent=2), encoding="utf-8")
    print(f"Blender render + roundtrip complete: {args.roundtrip_json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
