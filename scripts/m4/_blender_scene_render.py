"""Blender-side helper for s404: renders rest & deformed RGB and emission-coded optical GT passes via Cycles OptiX."""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import bpy  # type: ignore
import numpy as np


def parse_args() -> Path:
    argv = sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else []
    return Path(argv[0])


def clear_and_init_optix(scene: bpy.types.Scene, cam_p: dict, z_cam: float, seed: int, max_bounces: int, trans_bounces: int) -> bpy.types.Object:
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
        raise RuntimeError("No GPU available for Cycles rendering.")
    scene.cycles.device = "GPU"
    scene.cycles.use_denoising = False
    scene.cycles.seed = seed
    if hasattr(scene.cycles, "use_animated_seed"):
        scene.cycles.use_animated_seed = False
    scene.cycles.max_bounces = max_bounces
    scene.cycles.transmission_bounces = trans_bounces
    scene.cycles.transparent_max_bounces = 8

    scene.render.resolution_x = int(cam_p["W_pad"])
    scene.render.resolution_y = int(cam_p["H_pad"])
    scene.render.resolution_percentage = 100
    scene.render.pixel_aspect_x = float(cam_p["pixel_aspect_x"])
    scene.render.pixel_aspect_y = float(cam_p["pixel_aspect_y"])

    world = bpy.data.worlds.new("OptWorld")
    scene.world = world
    world.use_nodes = True

    cam_d = bpy.data.cameras.new("OptCam")
    cam_d.sensor_fit = "HORIZONTAL"
    cam_d.sensor_width = float(cam_p["sensor_width_mm"])
    cam_d.lens = float(cam_p["lens_mm"])
    cam_d.shift_x = float(cam_p["shift_x"])
    cam_d.shift_y = float(cam_p["shift_y"])
    cam_d.clip_start = 1e-4
    cam_d.clip_end = 5.0
    cam_o = bpy.data.objects.new("OptCam", cam_d)
    scene.collection.objects.link(cam_o)
    cam_o.location = (0.0, 0.0, float(z_cam))
    cam_o.rotation_euler = (math.pi, 0.0, 0.0)
    scene.camera = cam_o
    return cam_o


def set_world_bg(scene: bpy.types.Scene, rgb: tuple[float, float, float], strength: float = 1.0) -> None:
    bg = scene.world.node_tree.nodes.get("Background")
    if bg:
        bg.inputs[0].default_value = (rgb[0], rgb[1], rgb[2], 1.0)
        bg.inputs[1].default_value = strength


def make_mesh_object(name: str, verts: np.ndarray, tris: np.ndarray) -> tuple[bpy.types.Object, float]:
    mesh = bpy.data.meshes.new(name)
    mesh.from_pydata(verts.astype(np.float64).tolist(), [], tris.astype(np.int32).tolist())
    mesh.update()
    obj = bpy.data.objects.new(name, mesh)
    bpy.context.scene.collection.objects.link(obj)
    # Explicit foreach_get round-trip check
    buf = np.empty(len(verts) * 3, dtype=np.float32)
    obj.data.vertices.foreach_get("co", buf)
    rt_err = float(np.max(np.abs(buf.reshape(-1, 3).astype(np.float64) - verts)))
    return obj, rt_err


def make_refraction_mat(name: str, ior: float, glass_for_rgb: bool = False) -> bpy.types.Material:
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    lp = nt.nodes.new("ShaderNodeLightPath")
    tr = nt.nodes.new("ShaderNodeBsdfTransparent")
    tr.inputs["Color"].default_value = (1.0, 1.0, 1.0, 1.0)
    if glass_for_rgb:
        bsdf = nt.nodes.new("ShaderNodeBsdfRefraction")
        bsdf.inputs["Color"].default_value = (0.96, 0.98, 1.0, 1.0)
        bsdf.inputs["Roughness"].default_value = 0.01
        bsdf.inputs["IOR"].default_value = float(ior)
        mix = nt.nodes.new("ShaderNodeMixShader")
        nt.links.new(lp.outputs["Is Shadow Ray"], mix.inputs["Fac"])
        nt.links.new(bsdf.outputs["BSDF"], mix.inputs[1])
        nt.links.new(tr.outputs["BSDF"], mix.inputs[2])
        nt.links.new(mix.outputs["Shader"], out.inputs["Surface"])
    else:
        bsdf = nt.nodes.new("ShaderNodeBsdfRefraction")
        bsdf.inputs["Color"].default_value = (1.0, 1.0, 1.0, 1.0)
        bsdf.inputs["Roughness"].default_value = 0.0
        bsdf.inputs["IOR"].default_value = float(ior)
        nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])
    return mat


def make_emission_mat(name: str, rgb: tuple[float, float, float]) -> bpy.types.Material:
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    em = nt.nodes.new("ShaderNodeEmission")
    em.inputs["Color"].default_value = (rgb[0], rgb[1], rgb[2], 1.0)
    em.inputs["Strength"].default_value = 1.0
    nt.links.new(em.outputs["Emission"], out.inputs["Surface"])
    return mat


def make_xyz_shifted_mat(name: str) -> bpy.types.Material:
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    geo = nt.nodes.new("ShaderNodeNewGeometry")
    vadd = nt.nodes.new("ShaderNodeVectorMath")
    vadd.operation = "ADD"
    vadd.inputs[1].default_value = (1.0, 1.0, 1.0)
    em = nt.nodes.new("ShaderNodeEmission")
    em.inputs["Strength"].default_value = 1.0
    nt.links.new(geo.outputs["Position"], vadd.inputs[0])
    nt.links.new(vadd.outputs["Vector"], em.inputs["Color"])
    nt.links.new(em.outputs["Emission"], out.inputs["Surface"])
    return mat


def make_normal_shifted_mat(name: str) -> bpy.types.Material:
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    geo = nt.nodes.new("ShaderNodeNewGeometry")
    vscale = nt.nodes.new("ShaderNodeVectorMath")
    vscale.operation = "SCALE"
    vscale.inputs["Scale"].default_value = 0.5
    vadd = nt.nodes.new("ShaderNodeVectorMath")
    vadd.operation = "ADD"
    vadd.inputs[1].default_value = (0.5, 0.5, 0.5)
    em = nt.nodes.new("ShaderNodeEmission")
    em.inputs["Strength"].default_value = 1.0
    nt.links.new(geo.outputs["Normal"], vscale.inputs[0])
    nt.links.new(vscale.outputs["Vector"], vadd.inputs[0])
    nt.links.new(vadd.outputs["Vector"], em.inputs["Color"])
    nt.links.new(em.outputs["Emission"], out.inputs["Surface"])
    return mat


def make_matte_black_mat(name: str, albedo: list[float], roughness: float) -> bpy.types.Material:
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    bsdf = mat.node_tree.nodes.get("Principled BSDF")
    if bsdf:
        bsdf.inputs["Base Color"].default_value = (albedo[0], albedo[1], albedo[2], 1.0)
        bsdf.inputs["Roughness"].default_value = float(roughness)
        if "Specular IOR Level" in bsdf.inputs:
            bsdf.inputs["Specular IOR Level"].default_value = 0.08
    return mat


def make_indenter_rgb_mat(name: str) -> bpy.types.Material:
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    nt = mat.node_tree
    bsdf = nt.nodes.get("Principled BSDF")
    tex_coord = nt.nodes.new("ShaderNodeTexCoord")
    chk = nt.nodes.new("ShaderNodeTexChecker")
    chk.inputs["Scale"].default_value = 280.0
    chk.inputs["Color1"].default_value = (0.85, 0.36, 0.22, 1.0)
    chk.inputs["Color2"].default_value = (0.94, 0.88, 0.72, 1.0)
    nt.links.new(tex_coord.outputs["Object"], chk.inputs["Vector"])
    nt.links.new(chk.outputs["Color"], bsdf.inputs["Base Color"])
    bsdf.inputs["Roughness"].default_value = 0.40
    return mat


def build_shell_walls() -> tuple[np.ndarray, np.ndarray]:
    """Opaque 40x40 mm shell side walls (z=-9..0 mm) plus outer housing bezel at z=-9.001 mm (20..60 mm)."""
    h = 0.020
    hb = 0.060
    z0, z1 = -0.009, 0.0
    zb = -0.009001
    verts = np.array([
        [-h, -h, z0], [h, -h, z0], [h, h, z0], [-h, h, z0],
        [-h, -h, z1], [h, -h, z1], [h, h, z1], [-h, h, z1],
        [-h, -h, zb], [h, -h, zb], [h, h, zb], [-h, h, zb],
        [-hb, -hb, zb], [hb, -hb, zb], [hb, hb, zb], [-hb, hb, zb],
    ], dtype=np.float64)
    tris = np.array([
        [0, 1, 5], [0, 5, 4],
        [1, 2, 6], [1, 6, 5],
        [2, 3, 7], [2, 7, 6],
        [3, 0, 4], [3, 4, 7],
        [12, 8, 9], [12, 9, 13],
        [13, 9, 10], [13, 10, 14],
        [14, 10, 11], [14, 11, 15],
        [15, 11, 8], [15, 8, 12],
    ], dtype=np.int32)
    return verts, tris


def add_led_lights(cfg: dict) -> list[bpy.types.Object]:
    objs = []
    led_cfg = cfg["led_illumination"]
    z_led = float(led_cfg["mount_z_m"]["value"])
    n_leds = len(led_cfg["positions_xy_mm"])
    p_each = float(led_cfg["power_watts_total"]["value"]) / max(n_leds, 1)
    col = [float(x) for x in led_cfg["color_rgb"]["value"]]
    rad = float(led_cfg["led_area_radius_m"]["value"])
    for lid, xy_mm in led_cfg["positions_xy_mm"].items():
        ld = bpy.data.lights.new(f"LED_{lid}", type="AREA")
        ld.shape = "DISK"
        ld.size = 2.0 * rad
        ld.energy = p_each
        ld.color = (col[0], col[1], col[2])
        lo = bpy.data.objects.new(f"LED_{lid}", ld)
        bpy.context.scene.collection.objects.link(lo)
        lo.location = (float(xy_mm[0]) * 1e-3, float(xy_mm[1]) * 1e-3, z_led)
        lo.rotation_euler = (math.pi, 0.0, 0.0)  # Default -Z points +Z when rotated pi around X
        objs.append(lo)
    return objs


def assign_mat(obj: bpy.types.Object, mat: bpy.types.Material) -> None:
    obj.data.materials.clear()
    obj.data.materials.append(mat)


def render_to_file(scene: bpy.types.Scene, path: Path, is_exr: bool, samples: int, filter_width: float, view_transform: str) -> None:
    scene.cycles.samples = samples
    scene.cycles.pixel_filter_type = "BLACKMAN_HARRIS" if view_transform == "AgX" else "BOX"
    scene.cycles.filter_width = filter_width
    scene.view_settings.view_transform = view_transform
    scene.view_settings.exposure = 0.0
    if is_exr:
        scene.render.image_settings.file_format = "OPEN_EXR"
        scene.render.image_settings.color_mode = "RGBA"
        scene.render.image_settings.color_depth = "32"
        scene.render.image_settings.exr_codec = "NONE"
    else:
        scene.render.image_settings.file_format = "PNG"
        scene.render.image_settings.color_mode = "RGB"
        scene.render.image_settings.color_depth = "8"
    scene.render.filepath = str(path)
    bpy.ops.render.render(write_still=True)


def build_aperture_id_disks(hole_bot: np.ndarray, hole_top: np.ndarray) -> tuple[bpy.types.Object, list[bpy.types.Material]]:
    """Create 256 thin circular emissive hole disks at mid-film z (~-2.0 mm) with per-hole material slot."""
    verts_list: list[list[float]] = []
    tris_list: list[list[int]] = []
    tri_mats: list[int] = []
    mats: list[bpy.types.Material] = []
    n_seg = 12
    for hid in range(len(hole_bot)):
        ring = 0.5 * (hole_bot[hid] + hole_top[hid])
        center = np.mean(ring, axis=0)
        c_idx = len(verts_list)
        verts_list.append(center.tolist())
        base = len(verts_list)
        for p in ring:
            verts_list.append(p.tolist())
        for k in range(n_seg):
            # Face normal -Z toward camera
            tris_list.append([c_idx, base + ((k + 1) % n_seg), base + k])
            tri_mats.append(hid)
        mats.append(make_emission_mat(f"ApID_{hid+1}", ((hid + 1) / 512.0, 1.0, 0.0)))

    mesh = bpy.data.meshes.new("ApertureDisks")
    mesh.from_pydata(verts_list, [], tris_list)
    for m in mats:
        mesh.materials.append(m)
    for p_idx, m_idx in enumerate(tri_mats):
        mesh.polygons[p_idx].material_index = m_idx
    mesh.update()
    obj = bpy.data.objects.new("ApertureDisks", mesh)
    bpy.context.scene.collection.objects.link(obj)
    return obj, mats


def main() -> int:
    spec = json.loads(parse_args().read_text(encoding="utf-8"))
    cfg = spec["cfg"]
    cam_p = spec["camera_params"]
    z_cam = float(cfg["camera"]["z_cam_m"]["value"])
    n_pmma = float(cfg["optical_stack"]["pmma_ior"]["value"])
    n_gel = float(cfg["optical_stack"]["gel_ior"]["value"])
    z_pmma_bot, z_gel_bot = [float(x) for x in cfg["optical_stack"]["pmma_z_range_m"]["value"]]
    max_b = int(cfg["blender"]["max_bounces"]["value"])
    trans_b = int(cfg["blender"]["transmission_bounces"]["value"])
    rgb_spp = int(cfg["blender"]["rgb_samples"]["value"])
    gt_spp = int(cfg["blender"]["gt_supersample_spp"]["value"])

    d = np.load(spec["scene_npz"])
    scene = bpy.context.scene
    clear_and_init_optix(scene, cam_p, z_cam, int(cfg["seed"]["value"]), max_b, trans_b)

    # Flat PMMA interfaces
    hs = 0.020
    qv = np.array([[-hs, -hs, z_pmma_bot], [hs, -hs, z_pmma_bot], [hs, hs, z_pmma_bot], [-hs, hs, z_pmma_bot]], dtype=np.float64)
    qt_dn = np.array([[0, 2, 1], [0, 3, 2]], dtype=np.int32)
    pmma_bot_obj, _ = make_mesh_object("PMMA_Bot", qv, qt_dn)
    qv2 = qv.copy()
    qv2[:, 2] = z_gel_bot
    pmma_gel_obj, _ = make_mesh_object("PMMA_Gel", qv2, qt_dn)

    sv, st = build_shell_walls()
    shell_obj, _ = make_mesh_object("ShellWalls", sv, st)

    # Dynamic meshes (built initially at rest, updated via foreach_set)
    verts_rest = d["verts_rest"].astype(np.float64)
    verts_def = d["verts_def"].astype(np.float64)
    gel_top_tris = d["gel_top_tris"].astype(np.int32)
    film_tris = d["film_tris"].astype(np.int32)
    ind_tris = d["indenter_tris"].astype(np.int32)
    ind_rest = d["indenter_verts_rest"].astype(np.float64)
    ind_def = d["indenter_verts_def"].astype(np.float64)

    gel_obj, rt_gel_rest = make_mesh_object("GelTop", verts_rest, gel_top_tris)
    film_obj, rt_film_rest = make_mesh_object("FilmMesh", verts_rest, film_tris)
    ind_obj, rt_ind_rest = make_mesh_object("Indenter", ind_rest, ind_tris)
    ind_obj.data.polygons.foreach_set("use_smooth", [True] * len(ind_obj.data.polygons))
    ind_obj.data.update()

    # Materials library
    m_pmma_rgb = make_refraction_mat("PMMA_RGB", n_pmma, glass_for_rgb=True)
    m_pmma_gel_rgb = make_refraction_mat("PMMAGel_RGB", n_gel / n_pmma, glass_for_rgb=True)
    m_gel_rgb = make_refraction_mat("GelTop_RGB", n_gel, glass_for_rgb=True)
    m_pmma_gt = make_refraction_mat("PMMA_GT", n_pmma, glass_for_rgb=False)
    m_pmma_gel_gt = make_refraction_mat("PMMAGel_GT", n_gel / n_pmma, glass_for_rgb=False)
    m_gel_gt = make_refraction_mat("GelTop_GT", n_gel, glass_for_rgb=False)

    m_film_rgb = make_matte_black_mat("Film_RGB", cfg["optical_stack"]["film_color_albedo"]["value"], float(cfg["optical_stack"]["film_roughness"]["value"]))
    m_shell_rgb = make_matte_black_mat("Shell_RGB", cfg["optical_stack"]["shell_wall_albedo"]["value"], 0.80)
    m_ind_rgb = make_indenter_rgb_mat("Indenter_RGB")

    m_lbl_obj = make_emission_mat("Lbl_Obj", (0.0, 1.0, 0.0))
    m_lbl_film = make_emission_mat("Lbl_Film", (1.0, 0.0, 0.0))
    m_em_black = make_emission_mat("Em_Black", (0.0, 0.0, 0.0))
    m_xyz = make_xyz_shifted_mat("XYZ_Shifted")
    m_norm = make_normal_shifted_mat("Normal_Shifted")

    # 16 PCB ring LEDs at camera bottom
    leds = add_led_lights(cfg)

    # ---- Phase 1: Reference (rest non-contact, no object in scene) RGB ----
    set_world_bg(scene, (0.28, 0.30, 0.34), 1.0)
    assign_mat(pmma_bot_obj, m_pmma_rgb)
    assign_mat(pmma_gel_obj, m_pmma_gel_rgb)
    assign_mat(gel_obj, m_gel_rgb)
    assign_mat(film_obj, m_film_rgb)
    assign_mat(shell_obj, m_shell_rgb)
    assign_mat(ind_obj, m_ind_rgb)
    ind_obj.hide_render = True
    render_to_file(scene, Path(spec["out_rest_rgb_png"]), is_exr=False, samples=rgb_spp, filter_width=1.5, view_transform="AgX")
    ind_obj.hide_render = False

    # Switch to deformed frame via foreach_set and verify round-trip
    gel_obj.data.vertices.foreach_set("co", verts_def.astype(np.float32).ravel())
    gel_obj.data.update()
    film_obj.data.vertices.foreach_set("co", verts_def.astype(np.float32).ravel())
    film_obj.data.update()
    ind_obj.data.vertices.foreach_set("co", ind_def.astype(np.float32).ravel())
    ind_obj.data.update()

    b1 = np.empty(len(verts_def) * 3, dtype=np.float32)
    gel_obj.data.vertices.foreach_get("co", b1)
    rt_gel_def = float(np.max(np.abs(b1.reshape(-1, 3).astype(np.float64) - verts_def)))
    b2 = np.empty(len(ind_def) * 3, dtype=np.float32)
    ind_obj.data.vertices.foreach_get("co", b2)
    rt_ind_def = float(np.max(np.abs(b2.reshape(-1, 3).astype(np.float64) - ind_def)))

    # ---- Phase 2: Deformed Contact RGB ----
    render_to_file(scene, Path(spec["out_def_rgb_png"]), is_exr=False, samples=rgb_spp, filter_width=1.5, view_transform="AgX")

    # Disable physical lights for emission-coded GT passes
    for lo in leds:
        lo.hide_render = True

    # ---- Phase 3: Label 1spp + 16spp passes ----
    set_world_bg(scene, (0.0, 0.0, 1.0), 1.0)
    assign_mat(pmma_bot_obj, m_pmma_gt)
    assign_mat(pmma_gel_obj, m_pmma_gel_gt)
    assign_mat(gel_obj, m_gel_gt)
    assign_mat(film_obj, m_lbl_film)
    assign_mat(shell_obj, m_lbl_film)
    assign_mat(ind_obj, m_lbl_obj)
    render_to_file(scene, Path(spec["out_def_label_1spp_exr"]), is_exr=True, samples=1, filter_width=0.01, view_transform="Raw")
    render_to_file(scene, Path(spec["out_def_label_16spp_exr"]), is_exr=True, samples=gt_spp, filter_width=1.0, view_transform="Raw")

    # ---- Phase 4: Object XYZ & True Normal 1spp passes ----
    set_world_bg(scene, (0.0, 0.0, 0.0), 1.0)
    assign_mat(film_obj, m_em_black)
    assign_mat(shell_obj, m_em_black)
    assign_mat(ind_obj, m_xyz)
    render_to_file(scene, Path(spec["out_def_xyz_exr"]), is_exr=True, samples=1, filter_width=0.01, view_transform="Raw")

    assign_mat(ind_obj, m_norm)
    render_to_file(scene, Path(spec["out_def_norm_exr"]), is_exr=True, samples=1, filter_width=0.01, view_transform="Raw")

    # ---- Phase 5: Aperture ID pass (PMMA + Lower Silicone refraction onto deformed aperture mid-disks) ----
    gel_obj.hide_render = True
    ind_obj.hide_render = True
    hole_bot_pts = verts_def[d["hole_nodes_bot"].astype(np.int32)]
    hole_top_pts = verts_def[d["hole_nodes_top"].astype(np.int32)]
    ap_obj, _ = build_aperture_id_disks(hole_bot_pts, hole_top_pts)
    render_to_file(scene, Path(spec["out_def_apid_exr"]), is_exr=True, samples=1, filter_width=0.01, view_transform="Raw")

    # Also test Blender's ability to reload an EXR image cleanly (EXR round-trip verification)
    exr_test_path = Path(spec["out_def_xyz_exr"])
    img_reload = bpy.data.images.load(str(exr_test_path))
    reloaded = np.array(img_reload.pixels[:], dtype=np.float32).reshape(int(cam_p["H_pad"]), int(cam_p["W_pad"]), 4)
    # Blender image.pixels is bottom-up whereas our reader is top-down
    reloaded_topdown = reloaded[::-1, :, :]
    exr_meta = {
        "roundtrip_gel_rest_m": rt_gel_rest,
        "roundtrip_film_rest_m": rt_film_rest,
        "roundtrip_ind_rest_m": rt_ind_rest,
        "roundtrip_gel_def_m": rt_gel_def,
        "roundtrip_ind_def_m": rt_ind_def,
        "blender_reload_shape": list(reloaded_topdown.shape),
        "blender_reload_sample_pixel": reloaded_topdown[int(cam_p["H_pad"]) // 2, int(cam_p["W_pad"]) // 2, :3].tolist(),
    }
    Path(spec["out_meta_json"]).write_text(json.dumps(exr_meta, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
