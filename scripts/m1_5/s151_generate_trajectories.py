"""Stage s151: Generate 10 train + 6 held-out test trajectories on uniform 40x40x7 mm gel with buried z=-2mm virtual apertures."""

from __future__ import annotations

import argparse
import json
import math
import random
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import uipc  # type: ignore
import yaml
from uipc import constitution as C  # type: ignore
from uipc import geometry as G  # type: ignore

sys.path.insert(0, str(Path(__file__).resolve().parent))
from m15_common import (
    build_indenter_meshes,
    build_uniform_gel_mesh_with_maps,
    build_virtual_apertures,
    embed_points_barycentric,
    eval_embedded_points,
    evaluate_snh_state,
    extract_contact_forces,
    make_option_a_scene_config,
    point_to_convex_trimesh_signed_gap,
    precompute_tet_rest,
    rasterize_eulerian_grid,
    rotation_matrix_axis_angle,
    snh_moduli_for_target_versioned,
)


def run_single_trajectory(
    cfg: dict[str, Any],
    gel_mesh: dict[str, Any],
    mod: dict[str, Any],
    rest_data: dict[str, Any],
    tet_ids: np.ndarray,
    bary: np.ndarray,
    grid_x: np.ndarray,
    grid_y: np.ndarray,
    traj_cfg: dict[str, Any],
    split_name: str,
    out_dir: Path,
) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    uipc_ws = out_dir / "uipc_workspace"
    uipc_ws.mkdir(parents=True, exist_ok=True)

    sol_cfg = cfg["physics_solver"]
    dt_s = float(sol_cfg["dt_s"]["value"])
    gap0 = float(sol_cfg["initial_gap_m"]["value"])
    gel_cfg = cfg["gel_block"]
    lz = float(gel_cfg["size_m"]["value"][2])
    rho = float(gel_cfg["density_kg_m3"]["value"])
    gv = gel_mesh["verts"]
    gt = gel_mesh["tets"]
    top_tris = gel_mesh["top_tris"]

    tet = G.tetmesh(gv, gt)
    G.label_surface(tet)
    C.StableNeoHookean().apply_to(tet, C.ElasticModuli.lame(mod["lam_in"], mod["mu_in"]), rho)
    fixed_mask = gv[:, 2] <= -lz + 1e-12
    uipc.view(tet.vertices().find("is_fixed"))[fixed_mask] = 1

    parts = build_indenter_meshes(traj_cfg, gap0)
    # Merge multiple convex parts (e.g., twin_spheres) into one closed trimesh for rigid ABD motion,
    # while retaining separate convex parts for exact polyhedral clearance checks.
    v_all_list = []
    f_all_list = []
    v_offset = 0
    for pv, pf, _ in parts:
        v_all_list.append(pv)
        f_all_list.append(pf + v_offset)
        v_offset += len(pv)
    iv = np.vstack(v_all_list)
    it = np.vstack(f_all_list).astype(np.int32)
    c0 = np.mean([c for _, _, c in parts], axis=0)

    ind_mesh = G.trimesh(iv, it)
    G.label_surface(ind_mesh)
    C.AffineBodyConstitution().apply_to(
        ind_mesh,
        float(sol_cfg["abd_stiffness_pa"]["value"]),
        float(sol_cfg["abd_density_kg_m3"]["value"]),
    )
    sr = [float(x) for x in sol_cfg["constraint_strength_ratio"]["value"]]
    C.SoftTransformConstraint().apply_to(ind_mesh, np.array([[sr[0]], [sr[1]]], dtype=np.float64))

    scene_cfg = make_option_a_scene_config(sol_cfg)
    scene = uipc.Scene(scene_cfg)
    scene.validate_config()
    scene.contact_tabular().default_model(
        float(sol_cfg["friction_mu"]["value"]),
        float(sol_cfg["contact_resistance_pa"]["value"]),
        True,
    )

    go = scene.objects().create("gel")
    gslot, _ = go.geometries().create(tet)
    io = scene.objects().create("indenter")
    islot, _ = io.geometries().create(ind_mesh)

    n_settle = int(traj_cfg["settle_steps"])
    n_press = int(traj_cfg["press_steps"])
    n_hold = int(traj_cfg["hold_steps"])
    n_move = int(traj_cfg["move_steps"])
    total_steps = n_settle + n_press + n_hold + n_move
    mode = str(traj_cfg["mode"])
    depth_m = float(traj_cfg["depth_m"])
    move_xy = [float(x) for x in traj_cfg["move_xy_m"]]
    roll_radius = float(traj_cfg.get("radius_m", 0.005))

    def commanded_transform(step: int) -> np.ndarray:
        T = np.eye(4, dtype=np.float64)
        if step <= n_settle:
            return T
        s = step - n_settle
        total_dz = -(gap0 + depth_m)
        if s <= n_press:
            disp = np.array([0.0, 0.0, total_dz * (s / n_press)], dtype=np.float64)
            T[:3, 3] = disp
            return T
        if s <= n_press + n_hold or n_move <= 0:
            disp = np.array([0.0, 0.0, total_dz], dtype=np.float64)
            T[:3, 3] = disp
            return T
        f = min((s - (n_press + n_hold)) / n_move, 1.0)
        dx, dy = move_xy[0] * f, move_xy[1] * f
        disp = np.array([dx, dy, total_dz], dtype=np.float64)
        if mode == "roll":
            dist = math.hypot(dx, dy)
            ang = dist / roll_radius
            axis = np.array([-dy, dx, 0.0], dtype=np.float64)
            Rmat = rotation_matrix_axis_angle(axis, ang)
        else:
            Rmat = np.eye(3, dtype=np.float64)
        T[:3, :3] = Rmat
        T[:3, 3] = (c0 + disp) - Rmat @ c0
        return T

    def cb(info: uipc.Animation.UpdateInfo) -> None:
        T = commanded_transform(int(info.frame()))
        for gs in info.geo_slots():
            uipc.view(gs.geometry().instances().find("is_constrained"))[0] = 1
            uipc.view(gs.geometry().instances().find("aim_transform"))[0] = T

    scene.animator().insert(io, cb)
    eng = uipc.Engine(str(sol_cfg["backend"]["value"]), str(uipc_ws))
    world = uipc.World(eng)
    world.init(scene)

    gel_off = int(uipc.view(gslot.geometry().meta().find("global_vertex_offset"))[0])
    gel_n = int(gslot.geometry().vertices().size())
    ind_off = int(uipc.view(islot.geometry().meta().find("global_vertex_offset"))[0])
    ind_n = int(islot.geometry().vertices().size())

    top_vert_mask = gv[:, 2] >= -1e-12
    n_ap = int(cfg["virtual_apertures"]["grid_count"]["value"][0]) * int(cfg["virtual_apertures"]["grid_count"]["value"][1])
    m_pts = int(cfg["virtual_apertures"]["boundary_samples_per_aperture"]["value"])

    # Determine saved step indices: settled reference + every 2nd active step + final step
    save_steps = set(range(n_settle + 2, total_steps + 1, 2))
    save_steps.add(total_steps)

    t0_traj = time.perf_counter()
    failed_steps = 0
    nan_steps = 0
    strict_err_steps = 0
    min_tet_j_overall = float("inf")
    min_poly_gap_overall = float("inf")
    max_tracking_lag_m = 0.0
    total_foldovers = 0
    max_force_z = 0.0

    X_settled: np.ndarray | None = None
    delta_settled: np.ndarray | None = None
    gx_mesh, gy_mesh = np.meshgrid(grid_x, grid_y, indexing="ij")
    grid_xy = np.stack([gx_mesh, gy_mesh], axis=-1)

    rec_steps: list[int] = []
    rec_t: list[float] = []
    rec_T_cmd: list[np.ndarray] = []
    rec_T_act: list[np.ndarray] = []
    rec_F: list[np.ndarray] = []
    rec_Xb: list[np.ndarray] = []
    rec_delta: list[np.ndarray] = []
    rec_peak_delta: list[float] = []
    rec_fold: list[int] = []

    for step in range(1, total_steps + 1):
        world.advance()
        world.retrieve()
        stats = eng.frame_stats()
        st = eng.status()
        eng_err = bool(st.has_error()) if hasattr(st, "has_error") else False

        cur_pos = uipc.view(gslot.geometry().positions()).reshape(-1, 3).copy()
        T_act = uipc.view(islot.geometry().transforms())[0].copy()
        T_cmd = commanded_transform(step)

        c_cmd = (T_cmd @ np.array([c0[0], c0[1], c0[2], 1.0]))[:3]
        c_act = (T_act @ np.array([c0[0], c0[1], c0[2], 1.0]))[:3]
        lag = float(np.linalg.norm(c_act - c_cmd))
        max_tracking_lag_m = max(max_tracking_lag_m, lag)

        # Polyhedral clearance across all convex components of indenter
        top_pts = cur_pos[top_vert_mask]
        min_gap_step = float("inf")
        for pv, pf, pc in parts:
            pv_cur = (np.hstack([pv, np.ones((len(pv), 1))]) @ T_act.T)[:, :3]
            pc_cur = (T_act @ np.array([pc[0], pc[1], pc[2], 1.0]))[:3]
            mg = point_to_convex_trimesh_signed_gap(top_pts, pv_cur, pf, pc_cur)
            min_gap_step = min(min_gap_step, mg)
        min_poly_gap_overall = min(min_poly_gap_overall, min_gap_step)

        snh_st = evaluate_snh_state(cur_pos, gt, rest_data, mod["mu_s"], mod["lam_s"])
        min_tet_j_overall = min(min_tet_j_overall, snh_st["min_J"])

        has_nan = bool(np.isnan(cur_pos).any() or np.isnan(T_act).any())
        hit_n = bool(stats.get("hit_newton_limit", False))
        hit_ls = bool(stats.get("hit_line_search_limit", False))
        conv = bool(stats.get("converged", True))
        if has_nan:
            nan_steps += 1
        if eng_err:
            strict_err_steps += 1
        if (not world.is_valid()) or has_nan or (not conv) or hit_n or hit_ls or eng_err:
            failed_steps += 1

        if step == n_settle:
            X_settled = eval_embedded_points(cur_pos, gt, tet_ids, bary).reshape(n_ap, m_pts, 3)
            rast0 = rasterize_eulerian_grid(cur_pos, top_tris, grid_x, grid_y)
            delta_settled = rast0["delta_grid_m"]

        if step in save_steps:
            assert X_settled is not None and delta_settled is not None
            cf = extract_contact_forces(world, dt_s, (gel_off, gel_off + gel_n), (ind_off, ind_off + ind_n))
            f_ind = cf["ind_force_total_N"]
            max_force_z = max(max_force_z, float(f_ind[2]))

            Xb = eval_embedded_points(cur_pos, gt, tet_ids, bary).reshape(n_ap, m_pts, 3)
            rast = rasterize_eulerian_grid(cur_pos, top_tris, grid_x, grid_y)
            delta_net = rast["delta_grid_m"] - delta_settled
            total_foldovers += rast["foldover_count"]

            rec_steps.append(step)
            rec_t.append(round(step * dt_s, 6))
            rec_T_cmd.append(T_cmd)
            rec_T_act.append(T_act)
            rec_F.append(f_ind)
            rec_Xb.append(Xb)
            rec_delta.append(delta_net)
            rec_peak_delta.append(float(np.max(delta_net)))
            rec_fold.append(rast["foldover_count"])

    wall_s = time.perf_counter() - t0_traj
    assert X_settled is not None
    npz_path = out_dir / "trajectory.npz"
    np.savez(
        npz_path,
        steps=np.asarray(rec_steps, dtype=np.int32),
        t_s=np.asarray(rec_t, dtype=np.float64),
        T_cmd=np.asarray(rec_T_cmd, dtype=np.float64),
        T_act=np.asarray(rec_T_act, dtype=np.float64),
        F_contact_N=np.asarray(rec_F, dtype=np.float64),
        X_boundary_settled=X_settled,
        X_boundary=np.asarray(rec_Xb, dtype=np.float64),
        grid_xy=grid_xy,
        delta_grid_gt=np.asarray(rec_delta, dtype=np.float64),
        peak_delta_m=np.asarray(rec_peak_delta, dtype=np.float64),
        foldover_counts=np.asarray(rec_fold, dtype=np.int32),
    )

    return {
        "id": str(traj_cfg["id"]),
        "split": split_name,
        "shape": str(traj_cfg["shape"]),
        "mode": mode,
        "total_steps": total_steps,
        "saved_frames": len(rec_steps),
        "failed_steps": failed_steps,
        "nan_steps": nan_steps,
        "strict_err_steps": strict_err_steps,
        "min_tet_J_overall": min_tet_j_overall,
        "min_poly_gap_overall_m": min_poly_gap_overall,
        "max_tracking_lag_m": max_tracking_lag_m,
        "foldover_count_total": total_foldovers,
        "max_peak_delta_m": float(max(rec_peak_delta)) if rec_peak_delta else 0.0,
        "max_force_z_N": max_force_z,
        "wall_s": round(wall_s, 3),
        "npz_path": str(npz_path),
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--runs-dir", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()

    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    seed = int(cfg["seed"]["value"])
    random.seed(seed)
    np.random.seed(seed)

    gel_cfg = cfg["gel_block"]
    size_m = tuple(float(x) for x in gel_cfg["size_m"]["value"])
    grid_cells = tuple(int(x) for x in gel_cfg["grid_cells"]["value"])
    gel_mesh = build_uniform_gel_mesh_with_maps(size_m, grid_cells)

    E = float(gel_cfg["youngs_modulus_pa"]["value"])
    nu = float(gel_cfg["poisson_ratio"]["value"])
    rho = float(gel_cfg["density_kg_m3"]["value"])
    expected_ver = str(gel_cfg["snh_compat_pyuipc_version"]["value"])
    mod = snh_moduli_for_target_versioned(E, nu, expected_version=expected_ver)
    rest_data = precompute_tet_rest(gel_mesh["verts"], gel_mesh["tets"], rho)

    va_cfg = cfg["virtual_apertures"]
    va = build_virtual_apertures(
        plane_z_m=float(va_cfg["plane_z_m"]["value"]),
        grid_count=tuple(int(x) for x in va_cfg["grid_count"]["value"]),
        pitch_m=float(va_cfg["pitch_m"]["value"]),
        aperture_diameter_m=float(va_cfg["aperture_diameter_m"]["value"]),
        boundary_samples=int(va_cfg["boundary_samples_per_aperture"]["value"]),
    )
    emb = embed_points_barycentric(
        va["boundary_rest_xyz"].reshape(-1, 3),
        gel_mesh["verts"],
        gel_mesh["tets"],
        gel_mesh["xs"],
        gel_mesh["ys"],
        gel_mesh["zs"],
        gel_mesh["cell_to_tets"],
    )

    eg_cfg = cfg["evaluation_grid"]
    gx_half, gy_half = [float(x) / 2.0 for x in eg_cfg["size_m"]["value"]]
    nx_g, ny_g = [int(x) for x in eg_cfg["resolution"]["value"]]
    grid_x = np.linspace(-gx_half, gx_half, nx_g, dtype=np.float64)
    grid_y = np.linspace(-gy_half, gy_half, ny_g, dtype=np.float64)

    all_trajs = [("train", t) for t in cfg["trajectories"]["train"]] + [("test", t) for t in cfg["trajectories"]["test"]]
    results = []
    for idx, (split_name, tcfg) in enumerate(all_trajs, start=1):
        res = run_single_trajectory(
            cfg=cfg,
            gel_mesh=gel_mesh,
            mod=mod,
            rest_data=rest_data,
            tet_ids=emb["tet_ids"],
            bary=emb["bary"],
            grid_x=grid_x,
            grid_y=grid_y,
            traj_cfg=tcfg,
            split_name=split_name,
            out_dir=args.runs_dir / str(tcfg["id"]),
        )
        results.append(res)
        print(
            f"[{idx}/{len(all_trajs)}] {res['id']} ({split_name}): wall={res['wall_s']:.1f}s "
            f"fail={res['failed_steps']} minJ={res['min_tet_J_overall']:.3f} "
            f"gap={res['min_poly_gap_overall_m']*1e6:.2f}um lag={res['max_tracking_lag_m']*1e6:.3f}um "
            f"peak_delta={res['max_peak_delta_m']*1e3:.3f}mm fold={res['foldover_count_total']}",
            flush=True,
        )

    th = cfg["thresholds"]
    max_bary_err = emb["max_rest_err_m"]
    max_lag = max(r["max_tracking_lag_m"] for r in results)
    total_folds = sum(r["foldover_count_total"] for r in results)
    all_healthy = all(
        r["failed_steps"] == 0
        and r["nan_steps"] == 0
        and r["strict_err_steps"] == 0
        and r["min_tet_J_overall"] > 0.0
        and r["min_poly_gap_overall_m"] > 0.0
        for r in results
    )

    checks = [
        {
            "name": "Barycentric aperture embedding rest accuracy",
            "threshold": f"<= {th['barycentric_rest_err_max_m']:.1e} m",
            "actual": f"{max_bary_err:.3e} m",
            "passed": max_bary_err <= float(th["barycentric_rest_err_max_m"]),
        },
        {
            "name": "Trajectory solver health (all 16 train+test runs)",
            "threshold": "0 failed/NaN/strict, J>0, poly_gap>0",
            "actual": f"all_healthy={all_healthy}",
            "passed": all_healthy,
        },
        {
            "name": "Max indenter center tracking lag (all 16 runs)",
            "threshold": f"<= {th['tracking_lag_max_m']:.1e} m",
            "actual": f"{max_lag:.3e} m",
            "passed": max_lag <= float(th["tracking_lag_max_m"]),
        },
        {
            "name": "Top-surface foldovers across all saved frames",
            "threshold": f"<= {int(th['surface_foldover_max'])}",
            "actual": f"{total_folds}",
            "passed": total_folds <= int(th["surface_foldover_max"]),
        },
    ]
    passed = all(c["passed"] for c in checks)
    payload = {
        "pyuipc_version": mod["pyuipc_version"],
        "gel_verts": int(gel_mesh["verts"].shape[0]),
        "gel_tets": int(gel_mesh["tets"].shape[0]),
        "virtual_aperture_points": int(emb["tet_ids"].shape[0]),
        "barycentric_max_rest_err_m": max_bary_err,
        "trajectories": results,
        "checks": checks,
        "passed": passed,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps({"passed": passed, "bary_err": max_bary_err, "max_lag": max_lag, "total_folds": total_folds}, indent=2))
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
