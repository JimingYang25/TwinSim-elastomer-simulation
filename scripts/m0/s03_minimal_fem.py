"""Stage s03: Minimal deformable gel + rigid indenter contact simulation in pyuipc."""

from __future__ import annotations

import argparse
import csv
import json
import random
import time
from pathlib import Path

import numpy as np
import uipc  # type: ignore
import yaml
from uipc import constitution as C  # type: ignore
from uipc import core  # type: ignore
from uipc import geometry as G  # type: ignore


def build_hex_tet_mesh(size_m: tuple[float, float, float], cells: tuple[int, int, int]) -> tuple[np.ndarray, np.ndarray]:
    """Build a structured tetrahedral mesh with top surface at z=0 and bottom at z=-Lz."""
    lx, ly, lz = size_m
    nx, ny, nz = cells
    xs = np.linspace(-lx / 2.0, lx / 2.0, nx + 1, dtype=np.float64)
    ys = np.linspace(-ly / 2.0, ly / 2.0, ny + 1, dtype=np.float64)
    zs = np.linspace(-lz, 0.0, nz + 1, dtype=np.float64)

    gx, gy, gz = np.meshgrid(xs, ys, zs, indexing="ij")
    verts = np.stack([gx, gy, gz], axis=-1).reshape(-1, 3)

    def vid(i: int, j: int, k: int) -> int:
        return (i * (ny + 1) + j) * (nz + 1) + k

    # Kuhn 6-tet decomposition of unit cube; ensure positive signed volume
    kuhn_tets = [
        ((0, 0, 0), (1, 0, 0), (1, 1, 0), (1, 1, 1)),
        ((0, 0, 0), (1, 1, 0), (0, 1, 0), (1, 1, 1)),
        ((0, 0, 0), (0, 1, 0), (0, 1, 1), (1, 1, 1)),
        ((0, 0, 0), (0, 1, 1), (0, 0, 1), (1, 1, 1)),
        ((0, 0, 0), (0, 0, 1), (1, 0, 1), (1, 1, 1)),
        ((0, 0, 0), (1, 0, 1), (1, 0, 0), (1, 1, 1)),
    ]

    tets: list[list[int]] = []
    for i in range(nx):
        for j in range(ny):
            for k in range(nz):
                for a, b, c, d in kuhn_tets:
                    t = [
                        vid(i + a[0], j + a[1], k + a[2]),
                        vid(i + b[0], j + b[1], k + b[2]),
                        vid(i + c[0], j + c[1], k + c[2]),
                        vid(i + d[0], j + d[1], k + d[2]),
                    ]
                    p = verts[t]
                    vol = np.linalg.det(np.stack([p[1] - p[0], p[2] - p[0], p[3] - p[0]], axis=1)) / 6.0
                    if vol < 0.0:
                        t[2], t[3] = t[3], t[2]
                    tets.append(t)

    ts = np.asarray(tets, dtype=np.int32)
    p0 = verts[ts[:, 0]]
    vols = np.linalg.det(
        np.stack([verts[ts[:, 1]] - p0, verts[ts[:, 2]] - p0, verts[ts[:, 3]] - p0], axis=2)
    ) / 6.0
    if not np.all(vols > 0.0):
        raise AssertionError(f"Negative or zero tet volumes detected: min={vols.min()}")
    return verts, ts


def build_box_trimesh(size_m: tuple[float, float, float], center_m: tuple[float, float, float]) -> tuple[np.ndarray, np.ndarray]:
    hx, hy, hz = size_m[0] / 2.0, size_m[1] / 2.0, size_m[2] / 2.0
    cx, cy, cz = center_m
    verts = np.array(
        [
            [cx - hx, cy - hy, cz - hz],
            [cx + hx, cy - hy, cz - hz],
            [cx + hx, cy + hy, cz - hz],
            [cx - hx, cy + hy, cz - hz],
            [cx - hx, cy - hy, cz + hz],
            [cx + hx, cy - hy, cz + hz],
            [cx + hx, cy + hy, cz + hz],
            [cx - hx, cy + hy, cz + hz],
        ],
        dtype=np.float64,
    )
    tris = np.array(
        [
            [0, 2, 1], [0, 3, 2],  # bottom (-z)
            [4, 5, 6], [4, 6, 7],  # top (+z)
            [0, 1, 5], [0, 5, 4],  # -y
            [2, 3, 7], [2, 7, 6],  # +y
            [0, 4, 7], [0, 7, 3],  # -x
            [1, 2, 6], [1, 6, 5],  # +x
        ],
        dtype=np.int32,
    )
    return verts, tris


def run_material_region_probe(workspace: Path, e_lo: float, e_hi: float, nu: float, density: float) -> dict:
    """Probe whether StableNeoHookean accepts heterogeneous per-tet Lame parameters across World.init."""
    verts, tets = build_hex_tet_mesh((0.004, 0.004, 0.004), (1, 1, 2))
    tet = G.tetmesh(verts, tets)
    G.label_surface(tet)
    snh = C.StableNeoHookean()
    snh.apply_to(tet, C.ElasticModuli.youngs_poisson(e_lo, nu), density)

    mod_hi = C.ElasticModuli.youngs_poisson(e_hi, nu)
    mu_slot = tet.tetrahedra().find("mu")
    lam_slot = tet.tetrahedra().find("lambda")
    mu_view = uipc.view(mod_view := mu_slot)
    lam_view = uipc.view(lam_slot)

    centroids_z = verts[tets].mean(axis=1)[:, 2]
    upper_mask = centroids_z > -0.002
    mu_view[upper_mask] = mod_hi.mu()
    lam_view[upper_mask] = mod_hi.lambda_()

    is_fixed = tet.vertices().find("is_fixed")
    uipc.view(is_fixed)[verts[:, 2] <= -0.004 + 1e-12] = 1

    scene = uipc.Scene()
    obj = scene.objects().create("probe_gel")
    slot, _ = obj.geometries().create(tet)

    probe_ws = workspace / "material_probe"
    probe_ws.mkdir(parents=True, exist_ok=True)
    eng = uipc.Engine("cuda", str(probe_ws))
    world = uipc.World(eng)
    world.init(scene)
    world.advance()
    world.retrieve()

    mu_after = uipc.view(slot.geometry().tetrahedra().find("mu")).copy()
    lam_after = uipc.view(slot.geometry().tetrahedra().find("lambda")).copy()
    return {
        "accepted": bool(np.unique(np.round(mu_after, 3)).size >= 2),
        "unique_mu_after_step": [float(x) for x in np.unique(np.round(mu_after, 3))],
        "unique_lambda_after_step": [float(x) for x in np.unique(np.round(lam_after, 3))],
        "world_valid": bool(world.is_valid()),
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--out-dir", required=True, type=Path)
    parser.add_argument("--run-id", default="m0_minimal", type=str)
    args = parser.parse_args()

    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    seed = int(cfg["seed"]["value"])
    random.seed(seed)
    np.random.seed(seed)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    uipc_ws = args.out_dir / "uipc_workspace"
    uipc_ws.mkdir(parents=True, exist_ok=True)

    # 1. Material region probe
    gel_cfg = cfg["gel_block"]
    probe_res = {"skipped": True}
    if cfg.get("material_region_probe", {}).get("enabled", False):
        probe_res = run_material_region_probe(
            uipc_ws,
            float(gel_cfg["youngs_modulus_pa"]["value"]),
            float(cfg["material_region_probe"]["upper_half_youngs_modulus_pa"]["value"]),
            float(gel_cfg["poisson_ratio"]["value"]),
            float(gel_cfg["density_kg_m3"]["value"]),
        )

    # 2. Build gel tet mesh
    size_m = tuple(float(x) for x in gel_cfg["size_m"]["value"])
    cells = tuple(int(x) for x in gel_cfg["grid_cells"]["value"])
    gel_verts, gel_tets = build_hex_tet_mesh(size_m, cells)

    tet = G.tetmesh(gel_verts, gel_tets)
    G.label_surface(tet)
    snh = C.StableNeoHookean()
    moduli = C.ElasticModuli.youngs_poisson(
        float(gel_cfg["youngs_modulus_pa"]["value"]),
        float(gel_cfg["poisson_ratio"]["value"]),
    )
    snh.apply_to(tet, moduli, float(gel_cfg["density_kg_m3"]["value"]))
    is_fixed = tet.vertices().find("is_fixed")
    uipc.view(is_fixed)[gel_verts[:, 2] <= -size_m[2] + 1e-12] = 1

    # Extract fixed surface vertex map & surface triangles from tet mesh directly
    is_surf_v = uipc.view(tet.vertices().find("is_surf")).reshape(-1)
    surf_to_vol = np.where(is_surf_v == 1)[0].astype(np.int32)
    vol_to_surf = np.full(gel_verts.shape[0], -1, dtype=np.int32)
    vol_to_surf[surf_to_vol] = np.arange(surf_to_vol.shape[0], dtype=np.int32)

    tri_topo = uipc.view(tet.triangles().find("topo")).reshape(-1, 3)
    tri_is_surf = uipc.view(tet.triangles().find("is_surf")).reshape(-1)
    surf_tris_vol = tri_topo[tri_is_surf == 1]
    surf_tris = vol_to_surf[surf_tris_vol].astype(np.int32)

    # Fix triangle winding to point outward wrt gel center
    gel_center = np.array([0.0, 0.0, -size_m[2] / 2.0], dtype=np.float64)
    rest_surf_pos = gel_verts[surf_to_vol]
    v0 = rest_surf_pos[surf_tris[:, 0]]
    v1 = rest_surf_pos[surf_tris[:, 1]]
    v2 = rest_surf_pos[surf_tris[:, 2]]
    fn = np.cross(v1 - v0, v2 - v0)
    dot = np.sum(fn * (v0 - gel_center), axis=1)
    flip_mask = dot < 0.0
    surf_tris[flip_mask, 1], surf_tris[flip_mask, 2] = surf_tris[flip_mask, 2], surf_tris[flip_mask, 1]

    top_surf_mask = rest_surf_pos[:, 2] >= -1e-12

    # 3. Build indenter ABD mesh
    ind_cfg = cfg["indenter"]
    ind_size = tuple(float(x) for x in ind_cfg["size_m"]["value"])
    ind_gap0 = float(ind_cfg["initial_gap_m"]["value"])
    ind_center0 = (0.0, 0.0, ind_gap0 + ind_size[2] / 2.0)
    ind_verts_rest, ind_tris = build_box_trimesh(ind_size, ind_center0)
    ind_mesh = G.trimesh(ind_verts_rest, ind_tris)
    G.label_surface(ind_mesh)
    abd = C.AffineBodyConstitution()
    abd.apply_to(ind_mesh, float(ind_cfg["abd_stiffness_pa"]["value"]), float(ind_cfg["abd_density_kg_m3"]["value"]))
    stc = C.SoftTransformConstraint()
    sr = [float(x) for x in ind_cfg["constraint_strength_ratio"]["value"]]
    stc.apply_to(ind_mesh, np.array([[sr[0]], [sr[1]]], dtype=np.float64))

    # 4. Scene configuration
    sol_cfg = cfg["physics_solver"]
    scene_cfg = uipc.Scene.default_config()
    default_snapshot = json.loads(json.dumps(scene_cfg))

    dt_s = float(sol_cfg["dt_s"]["value"])
    grav = [float(x) for x in sol_cfg["gravity_m_s2"]["value"]]
    d_hat_m = float(sol_cfg["d_hat_m"]["value"])
    vel_tol = float(sol_cfg.get("newton_velocity_tol_m_s", {}).get("value", 0.001))
    vel_tol_rel = float(sol_cfg.get("newton_velocity_tol_relative", {}).get("value", 0.0))
    semi_imp = int(sol_cfg.get("newton_semi_implicit_enable", {}).get("value", 1))
    lin_tol = float(sol_cfg.get("linear_tol_rate", {}).get("value", default_snapshot["linear_system"]["tol_rate"]))
    strict_mode = int(sol_cfg.get("strict_mode_enable", {}).get("value", 0))

    scene_cfg["dt"] = dt_s
    scene_cfg["gravity"] = [[grav[0]], [grav[1]], [grav[2]]]
    scene_cfg["contact"]["d_hat"] = d_hat_m
    scene_cfg["contact"]["friction"]["enable"] = 1
    scene_cfg["newton"]["velocity_tol"] = vel_tol
    scene_cfg["newton"]["velocity_tol_relative"] = vel_tol_rel
    scene_cfg["newton"]["semi_implicit"]["enable"] = semi_imp
    scene_cfg["linear_system"]["tol_rate"] = lin_tol
    scene_cfg["extras"]["strict_mode"]["enable"] = strict_mode

    scene = uipc.Scene(scene_cfg)
    scene.validate_config()
    scene.contact_tabular().default_model(
        float(sol_cfg["friction_mu"]["value"]),
        float(sol_cfg["contact_resistance_pa"]["value"]),
        True,
    )

    gel_obj = scene.objects().create("gel")
    gel_slot, _ = gel_obj.geometries().create(tet)

    ind_obj = scene.objects().create("indenter")
    ind_slot, _ = ind_obj.geometries().create(ind_mesh)

    press_steps = int(ind_cfg["motion"]["press_steps"]["value"])
    retract_steps = int(ind_cfg["motion"]["retract_steps"]["value"])
    press_depth = float(ind_cfg["motion"]["press_depth_m"]["value"])
    total_steps = press_steps + retract_steps

    def commanded_dz(step: int) -> float:
        if step <= 0:
            return 0.0
        if step <= press_steps:
            return -press_depth * (step / press_steps)
        s2 = min(step - press_steps, retract_steps)
        return -press_depth * (1.0 - s2 / retract_steps)

    def animator_cb(info: uipc.Animation.UpdateInfo) -> None:
        dz = commanded_dz(int(info.frame()))
        T = np.eye(4, dtype=np.float64)
        T[2, 3] = dz
        for gslot in info.geo_slots():
            geo = gslot.geometry()
            uipc.view(geo.instances().find("is_constrained"))[0] = 1
            uipc.view(geo.instances().find("aim_transform"))[0] = T

    scene.animator().insert(ind_obj, animator_cb)

    # Save resolved config
    resolved_cfg = {
        "input_config": cfg,
        "uipc_scene_default_config": default_snapshot,
        "uipc_scene_resolved_config": scene_cfg,
        "notes": {
            "d_hat_default_vs_resolved": [default_snapshot["contact"]["d_hat"], d_hat_m],
            "velocity_tol_default_vs_resolved": [default_snapshot["newton"]["velocity_tol"], scene_cfg["newton"]["velocity_tol"]],
            "velocity_tol_relative_default_vs_resolved": [default_snapshot["newton"]["velocity_tol_relative"], scene_cfg["newton"]["velocity_tol_relative"]],
            "semi_implicit_enable_default_vs_resolved": [default_snapshot["newton"]["semi_implicit"]["enable"], scene_cfg["newton"]["semi_implicit"]["enable"]],
            "transrate_tol_default_vs_resolved": [default_snapshot["newton"]["transrate_tol"], scene_cfg["newton"]["transrate_tol"]],
            "linear_tol_rate_default_vs_resolved": [default_snapshot["linear_system"]["tol_rate"], scene_cfg["linear_system"]["tol_rate"]],
            "strict_mode_enable_default_vs_resolved": [default_snapshot["extras"]["strict_mode"]["enable"], scene_cfg["extras"]["strict_mode"]["enable"]],
            "gravity_default_vs_resolved": [default_snapshot["gravity"], scene_cfg["gravity"]],
        },
    }
    (args.out_dir / "config_resolved.yaml").write_text(yaml.safe_dump(resolved_cfg, sort_keys=False), encoding="utf-8")

    # 5. Run simulation
    eng = uipc.Engine(str(sol_cfg["backend"]["value"]), str(uipc_ws))
    world = uipc.World(eng)
    world.init(scene)

    csf = world.features().find(core.ContactSystemFeature)
    surf_frames = np.zeros((total_steps + 1, surf_to_vol.shape[0], 3), dtype=np.float64)
    ind_frames = np.zeros((total_steps + 1, ind_verts_rest.shape[0], 3), dtype=np.float64)
    timestamps = np.zeros((total_steps + 1,), dtype=np.float64)

    surf_frames[0] = rest_surf_pos
    ind_frames[0] = ind_verts_rest
    timestamps[0] = 0.0

    csv_rows: list[dict] = []
    contact_grad_probe: dict = {"available": False, "details": "not_checked"}
    failed_steps = 0
    nan_steps = 0
    hit_newton_limit_steps = 0
    hit_line_search_limit_steps = 0
    engine_error_steps = 0
    min_gap_overall = float("inf")
    max_indentation_m = 0.0
    step_times: list[float] = []

    def record_step(step: int, wall_s: float, stats: dict) -> None:
        nonlocal failed_steps, nan_steps, hit_newton_limit_steps, hit_line_search_limit_steps, engine_error_steps, min_gap_overall, max_indentation_m, contact_grad_probe
        world.retrieve()
        gel_pos_all = uipc.view(gel_slot.geometry().positions()).reshape(-1, 3)
        surf_pos = gel_pos_all[surf_to_vol].copy()
        T_actual = uipc.view(ind_slot.geometry().transforms())[0].copy()

        # Transform indenter rest vertices with actual 4x4 affine transform
        ind_hom = np.hstack([ind_verts_rest, np.ones((ind_verts_rest.shape[0], 1), dtype=np.float64)])
        ind_pos = (ind_hom @ T_actual.T)[:, :3]

        surf_frames[step] = surf_pos
        ind_frames[step] = ind_pos
        timestamps[step] = step * dt_s

        dz_cmd = commanded_dz(step)
        dz_actual = float(T_actual[2, 3])

        # Bottom face vertices 0..3; outward normal points -Z
        b0, b1, b2 = ind_pos[0], ind_pos[1], ind_pos[2]
        n_out = np.cross(b2 - b0, b1 - b0)
        n_out = n_out / np.linalg.norm(n_out)
        if n_out[2] >= 0.0:
            n_out = -n_out
        ind_bottom_z = float(ind_pos[:4, 2].mean())

        # Signed clearance from gel top surface vertices under indenter footprint to indenter bottom plane
        ind_xmin, ind_xmax = float(ind_pos[:4, 0].min()), float(ind_pos[:4, 0].max())
        ind_ymin, ind_ymax = float(ind_pos[:4, 1].min()), float(ind_pos[:4, 1].max())
        under_ind = top_surf_mask & (surf_pos[:, 0] >= ind_xmin) & (surf_pos[:, 0] <= ind_xmax) & (surf_pos[:, 1] >= ind_ymin) & (surf_pos[:, 1] <= ind_ymax)
        gel_pts = surf_pos[under_ind] if np.any(under_ind) else surf_pos[top_surf_mask]
        min_gap_m = float(np.min((gel_pts - b0) @ n_out))
        max_disp_m = float(np.max(np.linalg.norm(surf_pos - rest_surf_pos, axis=1)))
        max_ind_step = float(np.max(rest_surf_pos[top_surf_mask, 2] - surf_pos[top_surf_mask, 2]))

        has_nan = bool(np.isnan(surf_pos).any() or np.isnan(T_actual).any())
        hit_newton_limit = bool(stats.get("hit_newton_limit", False))
        hit_ls_limit = bool(stats.get("hit_line_search_limit", False))
        st_obj = eng.status()
        eng_err = bool(st_obj.has_error()) if hasattr(st_obj, "has_error") else False
        valid = bool(world.is_valid()) and (not has_nan) and bool(stats.get("converged", True)) and (not hit_newton_limit) and (not hit_ls_limit) and (not eng_err)
        if not valid:
            failed_steps += 1
        if has_nan:
            nan_steps += 1
        if hit_newton_limit:
            hit_newton_limit_steps += 1
        if hit_ls_limit:
            hit_line_search_limit_steps += 1
        if eng_err:
            engine_error_steps += 1
        min_gap_overall = min(min_gap_overall, min_gap_m)
        max_indentation_m = max(max_indentation_m, max_ind_step)

        # Probe contact_gradient once near max press
        if step == press_steps and csf is not None:
            probe_types = {}
            for pt in ["PT+N", "PT+F", "EE+N"]:
                g = G.Geometry()
                try:
                    csf.contact_gradient(pt, g)
                    inst_json = g.instances().to_json() if hasattr(g, "instances") else {}
                    grad_slot = g.instances().find("grad") if hasattr(g, "instances") else None
                    n_entries = int(grad_slot.size()) if grad_slot is not None else 0
                    grad_sum_z = float(np.sum(uipc.view(grad_slot).reshape(-1, 3)[:, 2])) if n_entries > 0 else 0.0
                    probe_types[pt] = {
                        "ok": True,
                        "instance_attrs": list(inst_json.keys()),
                        "entry_count": n_entries,
                        "grad_sum_z": grad_sum_z,
                    }
                except Exception as exc:
                    probe_types[pt] = {"ok": False, "error": repr(exc)}
            contact_grad_probe = {
                "available": any(v.get("ok") for v in probe_types.values()),
                "probed_at_step": step,
                "results": probe_types,
            }

        csv_rows.append(
            {
                "step": step,
                "sim_time_s": round(step * dt_s, 6),
                "cmd_dz_m": dz_cmd,
                "actual_dz_m": dz_actual,
                "cmd_bottom_z_m": ind_gap0 + dz_cmd,
                "actual_bottom_z_m": ind_bottom_z,
                "min_gap_m": min_gap_m,
                "max_gel_disp_m": max_disp_m,
                "max_indentation_m": max_ind_step,
                "nan_flag": has_nan,
                "world_valid": bool(world.is_valid()),
                "converged": bool(stats.get("converged", True)),
                "hit_newton_limit": hit_newton_limit,
                "hit_line_search_limit": hit_ls_limit,
                "engine_has_error": eng_err,
                "newton_iters": stats.get("newton_iterations", ""),
                "linear_iters": stats.get("linear_solver_iterations", ""),
                "line_search_trials": stats.get("line_search_trials", ""),
                "last_ccd_toi": stats.get("last_ccd_toi", ""),
                "last_line_search_alpha": stats.get("last_line_search_alpha", ""),
                "wall_time_s": round(wall_s, 6),
                "contact_force": "unvalidated_see_contact_gradient_doc",
            }
        )

    record_step(0, 0.0, {"converged": True})
    for step in range(1, total_steps + 1):
        t0 = time.perf_counter()
        world.advance()
        wall_s = time.perf_counter() - t0
        step_times.append(wall_s)
        stats = eng.frame_stats()
        record_step(step, wall_s, stats)

    # Save transforms CSV
    csv_path = args.out_dir / "transforms.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(csv_rows[0].keys()))
        writer.writeheader()
        writer.writerows(csv_rows)

    # Save NPZ cache
    npz_path = args.out_dir / "surface_frames.npz"
    np.savez(
        npz_path,
        run_id=np.array(args.run_id),
        seed=np.array(seed, dtype=np.int64),
        rest_positions=rest_surf_pos,
        surface_triangles=surf_tris,
        surface_to_volume_map=surf_to_vol,
        frame_positions=surf_frames,
        timestamps=timestamps,
        indenter_rest_verts=ind_verts_rest,
        indenter_tris=ind_tris,
        indenter_frame_pos=ind_frames,
    )

    max_ind_frame = int(np.argmax([r["max_indentation_m"] for r in csv_rows]))
    newt_list = [int(r["newton_iters"]) for r in csv_rows[1:] if r["newton_iters"] != ""]
    lin_list = [int(r["linear_iters"]) for r in csv_rows[1:] if r["linear_iters"] != ""]
    dz_errs = [abs(float(r["actual_dz_m"]) - float(r["cmd_dz_m"])) for r in csv_rows]
    summary = {
        "run_id": args.run_id,
        "seed": seed,
        "total_steps": total_steps,
        "frames_saved": int(surf_frames.shape[0]),
        "gel_volume_vertices": int(gel_verts.shape[0]),
        "gel_tets": int(gel_tets.shape[0]),
        "gel_surface_vertices": int(surf_to_vol.shape[0]),
        "gel_surface_triangles": int(surf_tris.shape[0]),
        "failed_steps": failed_steps,
        "nan_steps": nan_steps,
        "hit_newton_limit_steps": hit_newton_limit_steps,
        "hit_line_search_limit_steps": hit_line_search_limit_steps,
        "engine_error_steps": engine_error_steps,
        "min_gap_overall_m": min_gap_overall,
        "max_indentation_m": max_indentation_m,
        "max_indentation_frame": max_ind_frame,
        "max_abs_dz_tracking_err_m": float(max(dz_errs)) if dz_errs else 0.0,
        "max_newton_iters": int(max(newt_list)) if newt_list else 0,
        "mean_newton_iters": float(np.mean(newt_list)) if newt_list else 0.0,
        "total_newton_iters": int(sum(newt_list)) if newt_list else 0,
        "max_linear_iters": int(max(lin_list)) if lin_list else 0,
        "mean_linear_iters": float(np.mean(lin_list)) if lin_list else 0.0,
        "total_linear_iters": int(sum(lin_list)) if lin_list else 0,
        "mean_step_wall_time_s": float(np.mean(step_times)),
        "total_physics_wall_time_s": float(np.sum(step_times)),
        "solver_settings_applied": {
            "dt_s": dt_s,
            "d_hat_m": d_hat_m,
            "newton_velocity_tol_m_s": vel_tol,
            "newton_velocity_tol_relative": vel_tol_rel,
            "newton_semi_implicit_enable": semi_imp,
            "newton_transrate_tol": scene_cfg["newton"]["transrate_tol"],
            "linear_tol_rate": lin_tol,
            "strict_mode_enable": strict_mode,
        },
        "material_region_probe": probe_res,
        "contact_gradient_probe": contact_grad_probe,
        "npz_path": str(npz_path),
        "csv_path": str(csv_path),
    }
    (args.out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return 0 if (failed_steps == 0 and nan_steps == 0 and min_gap_overall > 0.0) else 1


if __name__ == "__main__":
    raise SystemExit(main())
