"""Stage s301: Generate 9 train + 6 held-out test trajectories on coupled M2 medium gel-film mesh with dense delta + 3D u."""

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
from m3_common import (
    REGION_FILM,
    apply_gel_film_constitution,
    build_indenter_meshes,
    compute_hole_metrics,
    eval_top_grid_displacement,
    evaluate_multimaterial_snh,
    extract_contact_forces,
    load_m3_medium_mesh,
    make_option_a_scene_config,
    point_to_convex_trimesh_signed_gap,
    precompute_tet_rest,
    precompute_top_grid_barycentric,
    rasterize_eulerian_grid,
    rotation_matrix_axis_angle,
    snh_moduli_for_target_versioned,
)


def run_single_trajectory(
    cfg: dict[str, Any],
    mesh: dict[str, Any],
    mod_gel: dict[str, Any],
    mod_film: dict[str, Any],
    rest_data: dict[str, Any],
    tet_mu_s: np.ndarray,
    tet_lam_s: np.ndarray,
    grid_x: np.ndarray,
    grid_y: np.ndarray,
    top_bary: dict[str, Any],
    traj_cfg: dict[str, Any],
    split_name: str,
    out_dir: Path,
    force: bool = False,
) -> dict[str, Any]:
    sum_path = out_dir / "case_summary.json"
    npz_path = out_dir / "trajectory.npz"
    if (not force) and sum_path.exists() and npz_path.exists():
        prev = json.loads(sum_path.read_text(encoding="utf-8"))
        if prev.get("status") == "completed":
            print(f"[skip] {traj_cfg['id']} (already completed)", flush=True)
            return prev

    out_dir.mkdir(parents=True, exist_ok=True)
    uipc_ws = out_dir / "uipc_workspace"
    uipc_ws.mkdir(parents=True, exist_ok=True)

    sol_cfg = cfg["physics_solver"]
    dt_s = float(sol_cfg["dt_s"]["value"])
    gap0 = float(sol_cfg["initial_gap_m"]["value"])
    gel_cfg = cfg["gel_block"]
    rho_gel = float(gel_cfg["density_kg_m3"]["value"])

    gv = mesh["verts"]
    gt = mesh["tets"]
    tet_reg = mesh["tet_region"]
    top_tris = mesh["top_tris"]
    fixed_mask = mesh["fixed_mask"]
    top_idx = np.where(mesh["top_vert_mask"])[0]
    hole_nodes_bot = mesh["hole_nodes_bot"]
    hole_nodes_top = mesh["hole_nodes_top"]

    tet = G.tetmesh(gv, gt)
    G.label_surface(tet)
    apply_gel_film_constitution(tet, tet_reg, mod_gel, mod_film, rho_gel)
    uipc.view(tet.vertices().find("is_fixed"))[fixed_mask] = 1

    parts = build_indenter_meshes(traj_cfg, gap0)
    v_all_list, f_all_list, v_off = [], [], 0
    for pv, pf, _ in parts:
        v_all_list.append(pv)
        f_all_list.append(pf + v_off)
        v_off += len(pv)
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
    n_hold = int(traj_cfg.get("hold_steps", 0))
    n_move = int(traj_cfg.get("move_steps", 0))
    total_steps = n_settle + n_press + n_hold + n_move
    mode = str(traj_cfg["mode"])
    depth_m = float(traj_cfg["depth_m"])
    move_xy = [float(x) for x in traj_cfg.get("move_xy_m", [0.0, 0.0])]
    twist_deg = float(traj_cfg.get("twist_deg", 0.0))

    def commanded_transform(step: int) -> np.ndarray:
        T = np.eye(4, dtype=np.float64)
        if step <= n_settle:
            return T
        s = step - n_settle
        total_dz = -(gap0 + depth_m)
        if s <= n_press:
            T[:3, 3] = np.array([0.0, 0.0, total_dz * (s / n_press)], dtype=np.float64)
            return T
        if s <= n_press + n_hold or n_move <= 0:
            T[:3, 3] = np.array([0.0, 0.0, total_dz], dtype=np.float64)
            return T
        f = min((s - (n_press + n_hold)) / float(n_move), 1.0)
        dx, dy = move_xy[0] * f, move_xy[1] * f
        disp = np.array([dx, dy, total_dz], dtype=np.float64)
        if mode == "twist":
            ang = math.radians(twist_deg * f)
            Rmat = rotation_matrix_axis_angle(np.array([0.0, 0.0, 1.0], dtype=np.float64), ang)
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
    ind_n = int(islot.view(islot.geometry().vertices().size()) if False else islot.geometry().vertices().size())

    save_steps = set(range(n_settle + 2, total_steps + 1, 2))
    save_steps.add(total_steps)

    gx_mesh, gy_mesh = np.meshgrid(grid_x, grid_y, indexing="ij")
    grid_xy = np.stack([gx_mesh, gy_mesh], axis=-1)
    active_min_peak = float(cfg["evaluation_grid"]["active_frame_min_peak_delta_m"]["value"])

    t0_traj = time.perf_counter()
    settled_pos: np.ndarray | None = None
    X_bot_settled: np.ndarray | None = None
    X_top_settled: np.ndarray | None = None
    delta_settled: np.ndarray | None = None

    failed_steps = 0
    nan_steps = 0
    strict_err_steps = 0
    min_tet_j_overall = float("inf")
    min_poly_gap_overall = float("inf")
    max_tracking_lag_m = 0.0
    total_foldovers = 0
    max_force_z = 0.0
    max_abs_dA_all = 0.0

    rec_steps: list[int] = []
    rec_t: list[float] = []
    rec_T_cmd: list[np.ndarray] = []
    rec_T_act: list[np.ndarray] = []
    rec_F: list[np.ndarray] = []
    rec_Xb: list[np.ndarray] = []
    rec_Xt: list[np.ndarray] = []
    rec_dA_bot: list[np.ndarray] = []
    rec_dA_top: list[np.ndarray] = []
    rec_delta: list[np.ndarray] = []
    rec_u: list[np.ndarray] = []
    rec_peak_delta: list[float] = []
    rec_fold: list[int] = []

    tid_str = str(traj_cfg["id"])
    for step in range(1, total_steps + 1):
        ts0 = time.perf_counter()
        world.advance()
        step_w = time.perf_counter() - ts0
        world.retrieve()
        stats = eng.frame_stats()
        st = eng.status()
        eng_err = bool(st.has_error()) if hasattr(st, "has_error") else False
        if step % 6 == 0 or step == total_steps:
            print(f"  [{tid_str}] step {step}/{total_steps} wall={step_w:.2f}s newton={stats.get('newton_iterations', 0)}", flush=True)

        cur_pos = uipc.view(gslot.geometry().positions()).reshape(-1, 3).copy()
        T_act = uipc.view(islot.geometry().transforms())[0].copy()
        T_cmd = commanded_transform(step)

        c_cmd = (T_cmd @ np.array([c0[0], c0[1], c0[2], 1.0]))[:3]
        c_act = (T_act @ np.array([c0[0], c0[1], c0[2], 1.0]))[:3]
        max_tracking_lag_m = max(max_tracking_lag_m, float(np.linalg.norm(c_act - c_cmd)))

        top_pts = cur_pos[top_idx]
        min_gap_step = float("inf")
        for pv, pf, pc in parts:
            pv_cur = (np.hstack([pv, np.ones((len(pv), 1))]) @ T_act.T)[:, :3]
            pc_cur = (T_act @ np.array([pc[0], pc[1], pc[2], 1.0]))[:3]
            min_gap_step = min(min_gap_step, point_to_convex_trimesh_signed_gap(top_pts, pv_cur, pf, pc_cur))
        min_poly_gap_overall = min(min_poly_gap_overall, min_gap_step)

        snh_st = evaluate_multimaterial_snh(cur_pos, gt, rest_data, tet_mu_s, tet_lam_s)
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
            settled_pos = cur_pos.copy()
            X_bot_settled = cur_pos[hole_nodes_bot]
            X_top_settled = cur_pos[hole_nodes_top]
            delta_settled = rasterize_eulerian_grid(cur_pos, top_tris, grid_x, grid_y)["delta_grid_m"]

        if step > n_settle and X_bot_settled is not None:
            hm_s = compute_hole_metrics(X_bot_settled, cur_pos[hole_nodes_bot])
            max_abs_dA_all = max(max_abs_dA_all, hm_s["max_abs_dA_rel"])

        if step in save_steps:
            assert settled_pos is not None and X_bot_settled is not None and X_top_settled is not None and delta_settled is not None
            cf = extract_contact_forces(world, dt_s, (gel_off, gel_off + gel_n), (ind_off, ind_off + ind_n))
            f_ind = cf["ind_force_total_N"]
            max_force_z = max(max_force_z, float(f_ind[2]))

            Xb = cur_pos[hole_nodes_bot]
            Xt = cur_pos[hole_nodes_top]
            hm_b = compute_hole_metrics(X_bot_settled, Xb)
            hm_t = compute_hole_metrics(X_top_settled, Xt)
            rast = rasterize_eulerian_grid(cur_pos, top_tris, grid_x, grid_y)
            delta_net = rast["delta_grid_m"] - delta_settled
            u_grid = eval_top_grid_displacement(
                cur_pos,
                settled_pos,
                top_tris,
                top_bary["tri_ids"],
                top_bary["bary"],
                top_bary["grid_shape"],
            )
            total_foldovers += rast["foldover_count"]

            rec_steps.append(step)
            rec_t.append(round(step * dt_s, 6))
            rec_T_cmd.append(T_cmd)
            rec_T_act.append(T_act)
            rec_F.append(f_ind)
            rec_Xb.append(Xb)
            rec_Xt.append(Xt)
            rec_dA_bot.append(hm_b["dA_rel"])
            rec_dA_top.append(hm_t["dA_rel"])
            rec_delta.append(delta_net)
            rec_u.append(u_grid)
            rec_peak_delta.append(float(np.max(delta_net)))
            rec_fold.append(rast["foldover_count"])

    wall_s = time.perf_counter() - t0_traj
    assert X_bot_settled is not None and X_top_settled is not None

    np.savez(
        npz_path,
        steps=np.asarray(rec_steps, dtype=np.int32),
        t_s=np.asarray(rec_t, dtype=np.float64),
        T_cmd=np.asarray(rec_T_cmd, dtype=np.float64),
        T_act=np.asarray(rec_T_act, dtype=np.float64),
        F_contact_N=np.asarray(rec_F, dtype=np.float64),
        X_boundary_settled=X_bot_settled,
        X_boundary=np.asarray(rec_Xb, dtype=np.float64),
        X_boundary_top_settled=X_top_settled,
        X_boundary_top=np.asarray(rec_Xt, dtype=np.float64),
        dA_rel_bot=np.asarray(rec_dA_bot, dtype=np.float64),
        dA_rel_top=np.asarray(rec_dA_top, dtype=np.float64),
        grid_xy=grid_xy,
        delta_grid_gt=np.asarray(rec_delta, dtype=np.float64),
        u_grid_gt=np.asarray(rec_u, dtype=np.float64),
        peak_delta_m=np.asarray(rec_peak_delta, dtype=np.float64),
        foldover_counts=np.asarray(rec_fold, dtype=np.int32),
    )

    pk_arr = np.asarray(rec_peak_delta, dtype=np.float64)
    dA_arr = np.asarray(rec_dA_bot, dtype=np.float64)
    act_m = pk_arr >= active_min_peak
    max_abs_dA_active = float(np.max(np.abs(dA_arr[act_m]))) if np.any(act_m) else 0.0
    u_arr = np.asarray(rec_u, dtype=np.float64)
    max_uxy_mm = float(np.max(np.hypot(u_arr[:, :, :, 0], u_arr[:, :, :, 1])) * 1e3) if len(u_arr) else 0.0

    summary = {
        "id": tid_str,
        "status": "completed",
        "split": split_name,
        "regime": str(traj_cfg["regime"]),
        "shape": str(traj_cfg["shape"]),
        "mode": mode,
        "settle_steps": n_settle,
        "press_steps": n_press,
        "hold_steps": n_hold,
        "move_steps": n_move,
        "total_steps": total_steps,
        "saved_frames": len(rec_steps),
        "failed_steps": failed_steps,
        "nan_steps": nan_steps,
        "strict_err_steps": strict_err_steps,
        "min_tet_J_overall": min_tet_j_overall,
        "min_poly_gap_overall_m": min_poly_gap_overall,
        "max_tracking_lag_m": max_tracking_lag_m,
        "foldover_count_total": total_foldovers,
        "max_abs_dA_active": max_abs_dA_active,
        "max_abs_dA_all_steps": max_abs_dA_all,
        "max_peak_delta_m": float(np.max(pk_arr)) if len(pk_arr) else 0.0,
        "max_uxy_mm": max_uxy_mm,
        "max_force_z_N": max_force_z,
        "wall_s": round(wall_s, 3),
        "npz_path": str(npz_path),
    }
    sum_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--runs-dir", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--only", type=str, default="")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    seed = int(cfg["seed"]["value"])
    random.seed(seed)
    np.random.seed(seed)

    twin_root = Path(__file__).resolve().parents[2]
    mesh = load_m3_medium_mesh(cfg, twin_root)
    gel_cfg = cfg["gel_block"]
    film_cfg = cfg["paper_film"]
    expected_ver = str(gel_cfg["snh_compat_pyuipc_version"]["value"])
    mod_gel = snh_moduli_for_target_versioned(
        float(gel_cfg["youngs_modulus_pa"]["value"]),
        float(gel_cfg["poisson_ratio"]["value"]),
        expected_version=expected_ver,
    )
    mod_film = snh_moduli_for_target_versioned(
        float(film_cfg["youngs_modulus_pa"]["value"]),
        float(film_cfg["poisson_ratio"]["value"]),
        expected_version=expected_ver,
    )
    rho_gel = float(gel_cfg["density_kg_m3"]["value"])
    tet_reg = mesh["tet_region"]
    tet_mu_s = np.where(tet_reg == REGION_FILM, mod_film["mu_s"], mod_gel["mu_s"]).astype(np.float64)
    tet_lam_s = np.where(tet_reg == REGION_FILM, mod_film["lam_s"], mod_gel["lam_s"]).astype(np.float64)
    rest_data = precompute_tet_rest(mesh["verts"], mesh["tets"], rho_gel)

    eg_cfg = cfg["evaluation_grid"]
    gx_half, gy_half = [float(x) / 2.0 for x in eg_cfg["size_m"]["value"]]
    nx_g, ny_g = [int(x) for x in eg_cfg["resolution"]["value"]]
    grid_x = np.linspace(-gx_half, gx_half, nx_g, dtype=np.float64)
    grid_y = np.linspace(-gy_half, gy_half, ny_g, dtype=np.float64)
    top_bary = precompute_top_grid_barycentric(mesh["verts"], mesh["top_tris"], grid_x, grid_y)

    all_trajs = [("train", t) for t in cfg["trajectories"]["train"]] + [("test", t) for t in cfg["trajectories"]["test"]]
    only_set = {x.strip() for x in args.only.split(",") if x.strip()} if args.only else None
    run_list = [(sp, tc) for (sp, tc) in all_trajs if only_set is None or tc["id"] in only_set]

    results: list[dict[str, Any]] = []
    for idx, (sp, tcfg) in enumerate(run_list, start=1):
        res = run_single_trajectory(
            cfg=cfg,
            mesh=mesh,
            mod_gel=mod_gel,
            mod_film=mod_film,
            rest_data=rest_data,
            tet_mu_s=tet_mu_s,
            tet_lam_s=tet_lam_s,
            grid_x=grid_x,
            grid_y=grid_y,
            top_bary=top_bary,
            traj_cfg=tcfg,
            split_name=sp,
            out_dir=args.runs_dir / str(tcfg["id"]),
            force=args.force,
        )
        results.append(res)
        print(
            f"[{idx}/{len(run_list)}] {res['id']} ({sp}/{res['regime']}): wall={res['wall_s']:.1f}s "
            f"fail={res['failed_steps']} minJ={res['min_tet_J_overall']:.3f} fold={res['foldover_count_total']} "
            f"max|dA|={res['max_abs_dA_active']*100:.2f}% max_uxy={res['max_uxy_mm']:.3f}mm F={res['max_force_z_N']:.3f}N",
            flush=True,
        )

    if only_set is not None:
        smoke_ok = all(
            r["failed_steps"] == 0
            and r["nan_steps"] == 0
            and r["strict_err_steps"] == 0
            and r["min_tet_J_overall"] > 0.1
            and r["foldover_count_total"] == 0
            and r["max_abs_dA_all_steps"] <= float(cfg["thresholds"]["hole_dilation_max_abs_rel"])
            for r in results
        )
        print(json.dumps({"smoke_only": True, "smoke_ok": smoke_ok, "results": results}, indent=2))
        return 0 if smoke_ok else 1

    th = cfg["thresholds"]
    max_lag = max(r["max_tracking_lag_m"] for r in results)
    total_folds = sum(r["foldover_count_total"] for r in results)
    max_dA = max(r["max_abs_dA_all_steps"] for r in results)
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
            "name": "Lagrangian 33x33 grid rest barycentric accuracy",
            "threshold": f"<= {th['lagrangian_grid_rest_err_max_m']:.1e} m",
            "actual": f"{top_bary['max_rest_err_m']:.3e} m",
            "passed": top_bary["max_rest_err_m"] <= float(th["lagrangian_grid_rest_err_max_m"]),
        },
        {
            "name": "M3 trajectory solver health (all 15 runs)",
            "threshold": "0 failed/NaN/strict, J>0, poly_gap>0",
            "actual": f"all_healthy={all_healthy}",
            "passed": all_healthy,
        },
        {
            "name": "Max indenter tracking lag (all 15 runs)",
            "threshold": f"<= {th['tracking_lag_max_m']:.1e} m",
            "actual": f"{max_lag:.3e} m",
            "passed": max_lag <= float(th["tracking_lag_max_m"]),
        },
        {
            "name": "Top-surface foldovers across all M3 saved frames",
            "threshold": f"<= {int(th['surface_foldover_max'])}",
            "actual": f"{total_folds}",
            "passed": total_folds <= int(th["surface_foldover_max"]),
        },
        {
            "name": "Gel-film hole dilation max |dA_3D/A0| (all 15 runs)",
            "threshold": f"<= {float(th['hole_dilation_max_abs_rel'])*100:.1f}%",
            "actual": f"{max_dA*100:.3f}%",
            "passed": max_dA <= float(th["hole_dilation_max_abs_rel"]),
        },
    ]
    passed = all(c["passed"] for c in checks)
    payload = {
        "pyuipc_version": mod_gel["pyuipc_version"],
        "mesh_verts": int(mesh["verts"].shape[0]),
        "mesh_tets": int(mesh["tets"].shape[0]),
        "lagrangian_grid_rest_err_m": top_bary["max_rest_err_m"],
        "trajectories": results,
        "checks": checks,
        "passed": passed,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps({"passed": passed, "total_folds": total_folds, "max_dA_pct": max_dA * 100.0}, indent=2))
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
