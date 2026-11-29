"""Blender-side helper for s403: renders undistorted pinhole and flat-slab Snell target grids to 32-bit EXR."""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import bpy  # type: ignore
from mathutils import Vector  # type: ignore


def parse_args() -> Path:
    argv = sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else []
    return Path(argv[0])


def setup_optix_camera(scene: bpy.types.Scene, cam_p: dict, z_cam: float, seed: int) -> bpy.types.Object:
    bpy.ops.object.select_all(action="SELECT")
    bpy.ops.object.delete(use_global=False)

    scene.unit_settings.system = "METRIC"
    scene.unit_settings.scale_length = 1.0
    scene.render.engine = "CYCLES"
    prefs = bpy.context.preferences.addons["cycles"].preferences
    chosen = None
    for backend in ("OPTIX", "CUDA"):
        try:
            prefs.compute_device_type = backend
            if hasattr(prefs, "refresh_devices"):
                prefs.refresh_devices()
            prefs.get_devices()
            gpus = [d for d in prefs.devices if d.type == backend]
            for d in prefs.devices:
                d.use = d.type == backend
            if gpus:
                chosen = backend
                break
        except Exception:
            pass
    if chosen is None:
        raise RuntimeError("No GPU available for s403 Cycles render.")
    scene.cycles.device = "GPU"
    scene.cycles.samples = 16
    scene.cycles.use_denoising = False
    scene.cycles.seed = seed
    scene.cycles.max_bounces = 16
    scene.cycles.transmission_bounces = 12
    scene.cycles.transparent_max_bounces = 8
    scene.cycles.pixel_filter_type = "BOX"
    scene.cycles.filter_width = 1.0

    scene.view_settings.view_transform = "Raw"
    scene.view_settings.exposure = 0.0

    scene.render.resolution_x = int(cam_p["W_pad"])
    scene.render.resolution_y = int(cam_p["H_pad"])
    scene.render.resolution_percentage = 100
    scene.render.pixel_aspect_x = float(cam_p["pixel_aspect_x"])
    scene.render.pixel_aspect_y = float(cam_p["pixel_aspect_y"])

    world = bpy.data.worlds.new("CalWorld")
    scene.world = world
    world.use_nodes = True
    bg = world.node_tree.nodes.get("Background")
    if bg:
        bg.inputs[0].default_value = (0.0, 0.0, 0.0, 1.0)
        bg.inputs[1].default_value = 1.0

    cam_d = bpy.data.cameras.new("CalCam")
    cam_d.sensor_fit = "HORIZONTAL"
    cam_d.sensor_width = float(cam_p["sensor_width_mm"])
    cam_d.lens = float(cam_p["lens_mm"])
    cam_d.shift_x = float(cam_p["shift_x"])
    cam_d.shift_y = float(cam_p["shift_y"])
    cam_d.clip_start = 1e-4
    cam_d.clip_end = 5.0
    cam_o = bpy.data.objects.new("CalCam", cam_d)
    scene.collection.objects.link(cam_o)
    cam_o.location = (0.0, 0.0, float(z_cam))
    cam_o.rotation_euler = (math.pi, 0.0, 0.0)
    scene.camera = cam_o
    return cam_o


def add_emissive_targets(pts: list[list[float]], radius: float, name: str) -> None:
    mat = bpy.data.materials.new(f"{name}_mat")
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    em = nt.nodes.new("ShaderNodeEmission")
    em.inputs["Color"].default_value = (1.0, 1.0, 1.0, 1.0)
    em.inputs["Strength"].default_value = 1.0
    nt.links.new(em.outputs["Emission"], out.inputs["Surface"])

    for idx, p in enumerate(pts):
        # Disk facing -Z (toward camera)
        mesh = bpy.data.meshes.new(f"{name}_{idx}")
        verts = [[p[0], p[1], p[2]]]
        n_seg = 24
        for k in range(n_seg):
            a = 2.0 * math.pi * k / n_seg
            verts.append([p[0] + radius * math.cos(a), p[1] + radius * math.sin(a), p[2]])
        faces = [[0, 1 + ((k + 1) % n_seg), 1 + k] for k in range(n_seg)]
        mesh.from_pydata(verts, [], faces)
        mesh.update()
        obj = bpy.data.objects.new(f"{name}_{idx}", mesh)
        bpy.context.scene.collection.objects.link(obj)
        obj.data.materials.append(mat)


def add_refractive_plane(name: str, z_m: float, size_xy: float, ior: float, normal_up: bool) -> None:
    hs = 0.5 * size_xy
    verts = [[-hs, -hs, z_m], [hs, -hs, z_m], [hs, hs, z_m], [-hs, hs, z_m]]
    tris = [[0, 1, 2], [0, 2, 3]] if normal_up else [[0, 2, 1], [0, 3, 2]]
    mesh = bpy.data.meshes.new(name)
    mesh.from_pydata(verts, [], tris)
    mesh.update()
    obj = bpy.data.objects.new(name, mesh)
    bpy.context.scene.collection.objects.link(obj)

    mat = bpy.data.materials.new(f"{name}_mat")
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    ref = nt.nodes.new("ShaderNodeBsdfRefraction")
    ref.inputs["Color"].default_value = (1.0, 1.0, 1.0, 1.0)
    ref.inputs["Roughness"].default_value = 0.0
    ref.inputs["IOR"].default_value = float(ior)
    nt.links.new(ref.outputs["BSDF"], out.inputs["Surface"])
    obj.data.materials.append(mat)


def render_exr(scene: bpy.types.Scene, out_path: Path) -> None:
    scene.render.image_settings.file_format = "OPEN_EXR"
    scene.render.image_settings.color_mode = "RGBA"
    scene.render.image_settings.color_depth = "32"
    scene.render.image_settings.exr_codec = "NONE"
    scene.render.filepath = str(out_path)
    bpy.ops.render.render(write_still=True)


def main() -> int:
    spec = json.loads(parse_args().read_text(encoding="utf-8"))
    scene = bpy.context.scene
    cam_p = spec["camera_params"]

    # Test 1a & 1b: Pinhole at z1 (-0.002) and z2 (+0.005) rendered separately to avoid self-occlusion
    setup_optix_camera(scene, cam_p, spec["z_cam"], spec["seed"])
    add_emissive_targets(spec["pinhole_targets_z1"], float(spec["target_radius_m"]), "T1a")
    render_exr(scene, Path(spec["out_pinhole_z1_exr"]))

    setup_optix_camera(scene, cam_p, spec["z_cam"], spec["seed"])
    add_emissive_targets(spec["pinhole_targets_z2"], float(spec["target_radius_m"]), "T1b")
    render_exr(scene, Path(spec["out_pinhole_z2_exr"]))

    # Test 2a: Flat-slab reference without slabs (to measure direct refractive shift)
    setup_optix_camera(scene, cam_p, spec["z_cam"], spec["seed"])
    add_emissive_targets(spec["slab_targets"], float(spec["target_radius_m"]), "T2_no_slab")
    render_exr(scene, Path(spec["out_slab_no_refract_exr"]))

    # Test 2b: Flat-slab refraction (PMMA 2mm + Silicone 7mm)
    setup_optix_camera(scene, cam_p, spec["z_cam"], spec["seed"])
    add_emissive_targets(spec["slab_targets"], float(spec["target_radius_m"]), "T2_slab")
    add_refractive_plane("PMMA_bot", spec["z_pmma_bot"], 0.12, spec["n_pmma"], normal_up=False)
    add_refractive_plane("PMMA_Gel", spec["z_gel_bot"], 0.12, spec["n_gel"] / spec["n_pmma"], normal_up=False)
    add_refractive_plane("Gel_Top", spec["z_gel_top"], 0.12, spec["n_gel"], normal_up=True)
    render_exr(scene, Path(spec["out_slab_refract_exr"]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
