"""Stage s204: Resumable M2 trajectories (scaling probe, C1-C4 nominal, mesh/dt convergence, sweeps, gel-only ref)."""

from __future__ import annotations

import argparse
import copy
import json
import math
import random
import subprocess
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
from m2_common import (
    REGION_FILM,
    apply_gel_film_constitution,
    build_gel_film_mesh,
    build_indenter_meshes,
    compute_contact_radius_est,
    compute_hole_metrics,
    evaluate_multimaterial_snh,
    extract_contact_forces,
    make_option_a_scene_config,
    point_to_convex_trimesh_signed_gap,
    precompute_tet_rest,
    rasterize_eulerian_grid,
    rotation_matrix_axis_angle,
    snh_moduli_for_target_versioned,
)


def query_gpu_vram_mib() -> dict[str, int] | None:
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.used,memory.free,memory.total", "--format=csv,noheader,nounits"],
            text=True,
            timeout=5,
        )
        parts = [int(x.strip()) for x in out.strip().splitlines()[0].split(",")]
        return {"used_mib": parts[0], "free_mib": parts[1], "total_mib": parts[2]}
    except Exception:
        return None


def load_or_build_mesh(
    cfg: dict[str, Any],
    runs_dir: Path,
    mesh_level: str,
    thickness_m: float,
    pitch_m: float,
    gel_only: bool = False,
) -> dict[str, Any]:
    gel_cfg = cfg["gel_block"]
    film_cfg = cfg["paper_film"]
    nom_t = float(film_cfg["thickness_m"]["value"])
    nom_p = float(film_cfg["pitch_m"]["value"])
    cached = runs_dir / "meshes" / f"mesh_{mesh_level}.npz"
    if (
        cached.exists()
        and abs(thickness_m - nom_t) < 1e-12
        and abs(pitch_m - nom_p) < 1e-12
    ):
        d = np.load(cached)
        tet_region = np.zeros_like(d["tet_region"]) if gel_only else d["tet_region"].copy()
        return {
            "verts": d["verts"],
            "tets": d["tets"],
            "tet_region": tet_region,
            "top_tris": d["top_tris"],
            "fixed_mask": d["fixed_mask"],
            "hole_nodes_bot": d["hole_nodes_bot"],
            "hole_nodes_top": d["hole_nodes_top"],
            "top_vert_mask": d["top_vert_mask"],
        }
    return build_gel_film_mesh(
        size_m=tuple(float(x) for x in gel_cfg["size_m"]["value"]),
        plane_z_m=float(film_cfg["plane_z_m"]["value"]),
        thickness_m=thickness_m,
        grid_count=tuple(int(x) for x in film_cfg["grid_count"]["value"]),
        pitch_m=pitch_m,
        aperture_diameter_m=float(film_cfg["aperture_diameter_m"]["value"]),
        mesh_params=cfg["meshes"][mesh_level],
        gel_only_override=gel_only,
    )


def run_case(
    case_id: str,
    category: str,
    cfg: dict[str, Any],
    traj_cfg: dict[str, Any],
    mesh: dict[str, Any],
    out_dir: Path,
    E_film_pa: float,
    nu_film: float,
    thickness_m: float,
    pitch_m: float,
    mesh_level: str,
    dt_override_s: float | None = None,
    gel_only: bool = False,
    max_steps_limit: int | None = None,
    save_every_override: int | None = None,
    force: bool = False,
) -> dict[str, Any]:
    sum_path = out_dir / "case_summary.json"
    npz_path = out_dir / "trajectory.npz"
    if (not force) and max_steps_limit is None and sum_path.exists() and npz_path.exists():
        prev = json.loads(sum_path.read_text(encoding="utf-8"))
        if prev.get("status") == "completed":
            print(f"[skip] {case_id} (already completed)", flush=True)
            return prev

    out_dir.mkdir(parents=True, exist_ok=True)
    uipc_ws = out_dir / "uipc_workspace"
    uipc_ws.mkdir(parents=True, exist_ok=True)

    sol_cfg = copy.deepcopy(cfg["physics_solver"])
    if dt_override_s is not None:
        sol_cfg["dt_s"]["value"] = float(dt_override_s)
    dt_s = float(sol_cfg["dt_s"]["value"])
    dt_scale = int(round(0.01 / dt_s)) if dt_s < 0.01 else 1

    gel_cfg = cfg["gel_block"]
    E_gel = float(gel_cfg["youngs_modulus_pa"]["value"])
    nu_gel = float(gel_cfg["poisson_ratio"]["value"])
    rho_gel = float(gel_cfg["density_kg_m3"]["value"])
    expected_ver = str(gel_cfg["snh_compat_pyuipc_version"]["value"])
    gap0 = float(sol_cfg["initial_gap_m"]["value"])

    mod_gel = snh_moduli_for_target_versioned(E_gel, nu_gel, expected_version=expected_ver)
    mod_film = (
        mod_gel
        if gel_only
        else snh_moduli_for_target_versioned(E_film_pa, nu_film, expected_version=expected_ver)
    )

    gv = mesh["verts"]
    gt = mesh["tets"]
    tet_reg = mesh["tet_region"]
    top_tris = mesh["top_tris"]
    fixed_mask = mesh["fixed_mask"]
    top_vert_mask = mesh["top_vert_mask"]
    hole_nodes_bot = mesh["hole_nodes_bot"]
    hole_nodes_top = mesh["hole_nodes_top"]

    tet = G.tetmesh(gv, gt)
    G.label_surface(tet)
    apply_gel_film_constitution(tet, tet_reg, mod_gel, mod_film, rho_gel)
    uipc.view(tet.vertices().find("is_fixed"))[fixed_mask] = 1

    tet_mu_s = np.where(tet_reg == REGION_FILM, mod_film["mu_s"], mod_gel["mu_s"]).astype(np.float64)
    tet_lam_s = np.where(tet_reg == REGION_FILM, mod_film["lam_s"], mod_gel["lam_s"]).astype(np.float64)
    rest_data = precompute_tet_rest(gv, gt, rho_gel)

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

    n_settle = int(traj_cfg["settle_steps"]) * dt_scale
    n_press = int(traj_cfg["press_steps"]) * dt_scale
    n_hold = int(traj_cfg.get("hold_steps", 0)) * dt_scale
    n_retract = int(traj_cfg.get("retract_steps", 0)) * dt_scale
    n_move = int(traj_cfg.get("move_steps", 0)) * dt_scale
    total_steps = n_settle + n_press + n_hold + n_retract + n_move
    if max_steps_limit is not None:
        total_steps = min(total_steps, max_steps_limit)

    mode = str(traj_cfg["mode"])
    depth_m = float(traj_cfg["depth_m"])
    move_xy = [float(x) for x in traj_cfg.get("move_xy_m", [0.0, 0.0])]
    twist_deg = float(traj_cfg.get("twist_deg", 0.0))
    roll_radius = float(traj_cfg.get("radius_m", 0.005))

    def commanded_transform(step: int) -> np.ndarray:
        T = np.eye(4, dtype=np.float64)
        if step <= n_settle:
            return T
        s = step - n_settle
        total_dz = -(gap0 + depth_m)
        if s <= n_press:
            T[:3, 3] = np.array([0.0, 0.0, total_dz * (s / n_press)], dtype=np.float64)
            return T
        if s <= n_press + n_hold:
            T[:3, 3] = np.array([0.0, 0.0, total_dz], dtype=np.float64)
            return T
        if mode == "press_retract" and n_retract > 0:
            f = min((s - (n_press + n_hold)) / float(n_retract), 1.0)
            T[:3, 3] = np.array([0.0, 0.0, total_dz * (1.0 - f)], dtype=np.float64)
            return T
        if n_move <= 0:
            T[:3, 3] = np.array([0.0, 0.0, total_dz], dtype=np.float64)
            return T
        f = min((s - (n_press + n_hold)) / float(n_move), 1.0)
        dx, dy = move_xy[0] * f, move_xy[1] * f
        disp = np.array([dx, dy, total_dz], dtype=np.float64)
        if mode == "roll":
            dist = math.hypot(dx, dy)
            ang = dist / roll_radius
            axis = np.array([-dy, dx, 0.0], dtype=np.float64)
            Rmat = rotation_matrix_axis_angle(axis, ang)
        elif mode == "twist":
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
    ind_n = int(islot.geometry().vertices().size())

    eg_cfg = cfg["evaluation_grid"]
    gx_half, gy_half = [float(x) / 2.0 for x in eg_cfg["size_m"]["value"]]
    nx_g, ny_g = [int(x) for x in eg_cfg["resolution"]["value"]]
    grid_x = np.linspace(-gx_half, gx_half, nx_g, dtype=np.float64)
    grid_y = np.linspace(-gy_half, gy_half, ny_g, dtype=np.float64)
    gx_mesh, gy_mesh = np.meshgrid(grid_x, grid_y, indexing="ij")
    grid_xy = np.stack([gx_mesh, gy_mesh], axis=-1)

    stride = save_every_override if save_every_override is not None else (2 * dt_scale)
    save_steps = set(range(n_settle + stride, total_steps + 1, stride))
    hold_end_step = n_settle + n_press + n_hold
    if hold_end_step <= total_steps and hold_end_step > n_settle:
        save_steps.add(hold_end_step)
    save_steps.add(total_steps)

    t0_traj = time.perf_counter()
    prev_pos = gv.copy()
    X_bot_settled: np.ndarray | None = None
    X_top_settled: np.ndarray | None = None
    delta_settled: np.ndarray | None = None
    top_settled_pos: np.ndarray | None = None

    failed_steps = 0
    nan_steps = 0
    strict_err_steps = 0
    min_tet_j_overall = float("inf")
    min_poly_gap_overall = float("inf")
    max_tracking_lag_m = 0.0
    total_foldovers = 0
    max_force_z = 0.0
    max_e_ratio_load = 0.0
    max_e_ratio_hold = 0.0
    max_abs_dA_all_active = 0.0
    max_hole_disp_active = 0.0
    max_abs_dz_hole_active = 0.0
    newton_all: list[int] = []
    pcg_all: list[int] = []
    step_wall_all: list[float] = []
    vram_sample: dict[str, int] | None = None

    rec_steps: list[int] = []
    rec_t: list[float] = []
    rec_T_cmd: list[np.ndarray] = []
    rec_T_act: list[np.ndarray] = []
    rec_F: list[np.ndarray] = []
    rec_Xb: list[np.ndarray] = []
    rec_Xt: list[np.ndarray] = []
    rec_dA_bot: list[np.ndarray] = []
    rec_dA_top: list[np.ndarray] = []
    rec_hdisp_bot: list[np.ndarray] = []
    rec_hdisp_top: list[np.ndarray] = []
    rec_delta: list[np.ndarray] = []
    rec_peak_delta: list[float] = []
    rec_fold: list[int] = []
    rec_top_u: list[np.ndarray] = []
    rec_ekin: list[float] = []
    rec_eel: list[float] = []
    rec_eratio: list[float] = []
    rec_crad: list[float] = []
    rec_newton: list[int] = []
    rec_pcg: list[int] = []
    rec_swall: list[float] = []

    top_idx = np.where(top_vert_mask)[0]
    active_min_peak = float(eg_cfg["active_frame_min_peak_delta_m"]["value"])

    for step in range(1, total_steps + 1):
        ts0 = time.perf_counter()
        world.advance()
        step_w = time.perf_counter() - ts0
        world.retrieve()
        stats = eng.frame_stats()
        st = eng.status()
        eng_err = bool(st.has_error()) if hasattr(st, "has_error") else False

        n_it = int(stats.get("newton_iterations", 0))
        l_it = int(stats.get("linear_solver_iterations", 0))
        newton_all.append(n_it)
        pcg_all.append(l_it)
        step_wall_all.append(step_w)
        if total_steps >= 15 and (step % 5 == 0 or step == total_steps):
            print(f"  [{case_id}] step {step}/{total_steps} wall={step_w:.2f}s newton={n_it} pcg={l_it}", flush=True)

        cur_pos = uipc.view(gslot.geometry().positions()).reshape(-1, 3).copy()
        T_act = uipc.view(islot.geometry().transforms())[0].copy()
        T_cmd = commanded_transform(step)

        c_cmd = (T_cmd @ np.array([c0[0], c0[1], c0[2], 1.0]))[:3]
        c_act = (T_act @ np.array([c0[0], c0[1], c0[2], 1.0]))[:3]
        lag = float(np.linalg.norm(c_act - c_cmd))
        max_tracking_lag_m = max(max_tracking_lag_m, lag)

        top_pts = cur_pos[top_idx]
        min_gap_step = float("inf")
        for pv, pf, pc in parts:
            pv_cur = (np.hstack([pv, np.ones((len(pv), 1))]) @ T_act.T)[:, :3]
            pc_cur = (T_act @ np.array([pc[0], pc[1], pc[2], 1.0]))[:3]
            min_gap_step = min(min_gap_step, point_to_convex_trimesh_signed_gap(top_pts, pv_cur, pf, pc_cur))
        min_poly_gap_overall = min(min_poly_gap_overall, min_gap_step)

        snh_st = evaluate_multimaterial_snh(cur_pos, gt, rest_data, tet_mu_s, tet_lam_s)
        min_tet_j_overall = min(min_tet_j_overall, snh_st["min_J"])
        vel_bdf1 = (cur_pos - prev_pos) / dt_s
        e_kin = float(0.5 * np.sum(rest_data["nodal_mass"] * np.sum(vel_bdf1 * vel_bdf1, axis=1)))
        e_el = float(snh_st["e_elastic"])
        e_ratio = e_kin / e_el if e_el > 1e-15 else 0.0
        prev_pos = cur_pos

        in_hold = (n_settle + n_press < step <= n_settle + n_press + n_hold) and (n_hold > 0)
        if step > n_settle:
            if in_hold:
                max_e_ratio_hold = max(max_e_ratio_hold, e_ratio)
            else:
                max_e_ratio_load = max(max_e_ratio_load, e_ratio)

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

        if step == n_settle or (max_steps_limit is not None and step == 1 and n_settle >= total_steps):
            X_bot_settled = cur_pos[hole_nodes_bot]
            X_top_settled = cur_pos[hole_nodes_top]
            top_settled_pos = cur_pos[top_idx].copy()
            delta_settled = rasterize_eulerian_grid(cur_pos, top_tris, grid_x, grid_y)["delta_grid_m"]

        if step > n_settle and X_bot_settled is not None:
            hm_step = compute_hole_metrics(X_bot_settled, cur_pos[hole_nodes_bot])
            # Check peak indentation when in contact / saved
            max_abs_dA_all_active = max(max_abs_dA_all_active, hm_step["max_abs_dA_rel"])
            max_hole_disp_active = max(max_hole_disp_active, hm_step["max_centroid_disp_m"])
            max_abs_dz_hole_active = max(max_abs_dz_hole_active, hm_step["max_abs_dz_m"])

        if step in save_steps:
            if X_bot_settled is None:
                X_bot_settled = cur_pos[hole_nodes_bot]
                X_top_settled = cur_pos[hole_nodes_top]
                top_settled_pos = cur_pos[top_idx].copy()
                delta_settled = rasterize_eulerian_grid(cur_pos, top_tris, grid_x, grid_y)["delta_grid_m"]
            assert X_top_settled is not None and delta_settled is not None and top_settled_pos is not None

            cf = extract_contact_forces(world, dt_s, (gel_off, gel_off + gel_n), (ind_off, ind_off + ind_n))
            f_ind = cf["ind_force_total_N"]
            max_force_z = max(max_force_z, float(f_ind[2]))

            Xb = cur_pos[hole_nodes_bot]
            Xt = cur_pos[hole_nodes_top]
            hm_b = compute_hole_metrics(X_bot_settled, Xb)
            hm_t = compute_hole_metrics(X_top_settled, Xt)

            rast = rasterize_eulerian_grid(cur_pos, top_tris, grid_x, grid_y)
            delta_net = rast["delta_grid_m"] - delta_settled
            total_foldovers += rast["foldover_count"]
            crad = compute_contact_radius_est(cur_pos, top_vert_mask, parts, T_act)

            rec_steps.append(step)
            rec_t.append(round(step * dt_s, 6))
            rec_T_cmd.append(T_cmd)
            rec_T_act.append(T_act)
            rec_F.append(f_ind)
            rec_Xb.append(Xb)
            rec_Xt.append(Xt)
            rec_dA_bot.append(hm_b["dA_rel"])
            rec_dA_top.append(hm_t["dA_rel"])
            rec_hdisp_bot.append(hm_b["centroid_disp_m"])
            rec_hdisp_top.append(hm_t["centroid_disp_m"])
            rec_delta.append(delta_net)
            rec_peak_delta.append(float(np.max(delta_net)))
            rec_fold.append(rast["foldover_count"])
            rec_top_u.append(cur_pos[top_idx] - top_settled_pos)
            rec_ekin.append(e_kin)
            rec_eel.append(e_el)
            rec_eratio.append(e_ratio)
            rec_crad.append(crad)
            rec_newton.append(n_it)
            rec_pcg.append(l_it)
            rec_swall.append(step_w)

        if step == total_steps:
            vram_sample = query_gpu_vram_mib()

    wall_s = time.perf_counter() - t0_traj
    assert X_bot_settled is not None and X_top_settled is not None

    if max_steps_limit is None:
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
            hole_centroid_disp_bot_m=np.asarray(rec_hdisp_bot, dtype=np.float64),
            hole_centroid_disp_top_m=np.asarray(rec_hdisp_top, dtype=np.float64),
            grid_xy=grid_xy,
            delta_grid_gt=np.asarray(rec_delta, dtype=np.float64),
            peak_delta_m=np.asarray(rec_peak_delta, dtype=np.float64),
            foldover_counts=np.asarray(rec_fold, dtype=np.int32),
            top_rest_xyz=gv[top_idx],
            top_disp_u=np.asarray(rec_top_u, dtype=np.float64),
            E_kin_J=np.asarray(rec_ekin, dtype=np.float64),
            E_elastic_J=np.asarray(rec_eel, dtype=np.float64),
            E_ratio=np.asarray(rec_eratio, dtype=np.float64),
            contact_radius_m=np.asarray(rec_crad, dtype=np.float64),
            newton_iters=np.asarray(rec_newton, dtype=np.int32),
            pcg_iters=np.asarray(rec_pcg, dtype=np.int32),
            step_wall_s=np.asarray(rec_swall, dtype=np.float64),
        )

    # Active-frame dilation over saved active frames (peak_delta >= active_min_peak)
    dA_bot_arr = np.asarray(rec_dA_bot, dtype=np.float64)
    pk_arr = np.asarray(rec_peak_delta, dtype=np.float64)
    act_mask = pk_arr >= active_min_peak
    max_abs_dA_active_saved = float(np.max(np.abs(dA_bot_arr[act_mask]))) if np.any(act_mask) else 0.0

    hold_idx = rec_steps.index(hold_end_step) if hold_end_step in rec_steps else (len(rec_steps) - 1)
    hold_force_z = float(rec_F[hold_idx][2]) if rec_F else 0.0
    hold_crad = float(rec_crad[hold_idx]) if rec_crad else 0.0
    retract_residual_peak_delta = float(rec_peak_delta[-1]) if (mode == "press_retract" and rec_peak_delta) else None

    summary = {
        "case_id": case_id,
        "category": category,
        "status": "completed",
        "mesh_level": mesh_level,
        "gel_only": gel_only,
        "E_film_pa": E_film_pa,
        "nu_film": nu_film,
        "thickness_m": thickness_m,
        "pitch_m": pitch_m,
        "dt_s": dt_s,
        "n_verts": int(len(gv)),
        "n_tets": int(len(gt)),
        "total_steps": total_steps,
        "saved_frames": len(rec_steps),
        "hold_end_step": hold_end_step,
        "hold_frame_idx": hold_idx,
        "failed_steps": failed_steps,
        "nan_steps": nan_steps,
        "strict_err_steps": strict_err_steps,
        "min_tet_J_overall": min_tet_j_overall,
        "min_poly_gap_overall_m": min_poly_gap_overall,
        "max_tracking_lag_m": max_tracking_lag_m,
        "foldover_count_total": total_foldovers,
        "max_e_ratio_load": max_e_ratio_load,
        "max_e_ratio_hold": max_e_ratio_hold,
        "max_force_z_N": max_force_z,
        "hold_force_z_N": hold_force_z,
        "hold_contact_radius_m": hold_crad,
        "retract_residual_peak_delta_m": retract_residual_peak_delta,
        "max_peak_delta_m": float(np.max(pk_arr)) if len(pk_arr) else 0.0,
        "max_abs_dA_active_saved": max_abs_dA_active_saved,
        "max_abs_dA_all_active": max_abs_dA_all_active,
        "max_hole_centroid_disp_m": max_hole_disp_active,
        "max_abs_hole_dz_m": max_abs_dz_hole_active,
        "mean_step_wall_s": float(np.mean(step_wall_all)),
        "max_step_wall_s": float(np.max(step_wall_all)),
        "step_wall_all_s": [round(x, 3) for x in step_wall_all],
        "pre_contact_step_wall_s": float(np.mean(step_wall_all[:7])) if len(step_wall_all) >= 7 else float(np.mean(step_wall_all)),
        "contact_step_wall_s": float(np.mean(step_wall_all[7:])) if len(step_wall_all) > 7 else float(np.mean(step_wall_all)),
        "total_wall_s": round(wall_s, 3),
        "mean_newton_iters": float(np.mean(newton_all)),
        "max_newton_iters": int(np.max(newton_all)),
        "mean_pcg_iters": float(np.mean(pcg_all)),
        "max_pcg_iters": int(np.max(pcg_all)),
        "vram_sample": vram_sample,
        "npz_path": str(npz_path) if max_steps_limit is None else None,
    }
    if max_steps_limit is None:
        sum_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--runs-dir", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--mode", choices=["probe", "all"], default="all")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    seed = int(cfg["seed"]["value"])
    random.seed(seed)
    np.random.seed(seed)

    film_cfg = cfg["paper_film"]
    E_nom = float(film_cfg["youngs_modulus_pa"]["value"])
    nu_nom = float(film_cfg["poisson_ratio"]["value"])
    t_nom = float(film_cfg["thickness_m"]["value"])
    p_nom = float(film_cfg["pitch_m"]["value"])
    traj_map = {t["id"]: t for t in cfg["trajectories"]["main"]}
    c1_cfg = traj_map["C1_centre_press"]

    # 1. Scaling probe: first 10 steps of EXACT C1_centre_press schedule (3 settle + 4 pre-contact + 3 contact steps 8..10)
    probe_path = args.out.parent / "s204_scaling_probe.json"
    if (not args.force) and probe_path.exists() and args.mode == "all":
        probe_res = json.loads(probe_path.read_text(encoding="utf-8"))
    else:
        probe_res = {}
        for lvl in ("coarse", "medium", "fine"):
            mesh = load_or_build_mesh(cfg, args.runs_dir, lvl, t_nom, p_nom)
            r = run_case(
                case_id=f"probe_C1_{lvl}",
                category="scaling_probe",
                cfg=cfg,
                traj_cfg=c1_cfg,
                mesh=mesh,
                out_dir=args.runs_dir / f"probe_{lvl}",
                E_film_pa=E_nom,
                nu_film=nu_nom,
                thickness_m=t_nom,
                pitch_m=p_nom,
                mesh_level=lvl,
                max_steps_limit=10,
                save_every_override=10,
                force=True,
            )
            est_49_min = (10.0 * r["pre_contact_step_wall_s"] + 39.0 * r["contact_step_wall_s"]) / 60.0
            r["est_c1_49steps_min"] = round(est_49_min, 2)
            probe_res[lvl] = r
            print(
                f"[probe:{lvl}] verts={r['n_verts']:,} tets={r['n_tets']:,} "
                f"mean={r['mean_step_wall_s']:.2f}s pre={r['pre_contact_step_wall_s']:.2f}s contact={r['contact_step_wall_s']:.2f}s "
                f"est_49={est_49_min:.1f}min vram={r['vram_sample']} newton_mean={r['mean_newton_iters']:.1f} pcg_mean={r['mean_pcg_iters']:.1f}",
                flush=True,
            )
        probe_path.parent.mkdir(parents=True, exist_ok=True)
        probe_path.write_text(json.dumps(probe_res, indent=2), encoding="utf-8")

    if args.mode == "probe":
        return 0

    # Check sensitivity mesh level per plan (>30s/step on medium -> coarse fallback)
    med_step_s = float(probe_res["medium"]["contact_step_wall_s"])
    sens_mesh_lvl = "coarse" if med_step_s > 30.0 else "medium"
    print(f"[s204] Medium probe contact_step={med_step_s:.2f}s -> sensitivity_mesh_level={sens_mesh_lvl}", flush=True)

    mesh_nom = {
        lvl: load_or_build_mesh(cfg, args.runs_dir, lvl, t_nom, p_nom, gel_only=False)
        for lvl in ("coarse", "medium", "fine")
    }
    mesh_gel_only_med = load_or_build_mesh(cfg, args.runs_dir, "medium", t_nom, p_nom, gel_only=True)

    cases: list[dict[str, Any]] = []

    # Production C1-C4 on medium nominal
    for tid in ("C1_centre_press", "C2_press_slide_x", "C3_press_twist_z", "C4_edge_press"):
        r = run_case(
            case_id=tid,
            category="main_nominal",
            cfg=cfg,
            traj_cfg=traj_map[tid],
            mesh=mesh_nom["medium"],
            out_dir=args.runs_dir / tid,
            E_film_pa=E_nom,
            nu_film=nu_nom,
            thickness_m=t_nom,
            pitch_m=p_nom,
            mesh_level="medium",
            force=args.force,
        )
        cases.append(r)
        print(f"[main:{tid}] wall={r['total_wall_s']}s F_hold={r['hold_force_z_N']:.3f}N max|dA|={r['max_abs_dA_active_saved']*100:.2f}% fail={r['failed_steps']}", flush=True)

    # Mesh convergence C1 coarse & fine
    for lvl in ("coarse", "fine"):
        cid = f"conv_C1_{lvl}"
        r = run_case(
            case_id=cid,
            category="mesh_convergence",
            cfg=cfg,
            traj_cfg=c1_cfg,
            mesh=mesh_nom[lvl],
            out_dir=args.runs_dir / cid,
            E_film_pa=E_nom,
            nu_film=nu_nom,
            thickness_m=t_nom,
            pitch_m=p_nom,
            mesh_level=lvl,
            force=args.force,
        )
        cases.append(r)
        print(f"[conv:{cid}] wall={r['total_wall_s']}s F_hold={r['hold_force_z_N']:.3f}N max|dA|={r['max_abs_dA_active_saved']*100:.2f}% fail={r['failed_steps']}", flush=True)

    # Timestep convergence C1 medium dt=0.005
    dt_conv = float(cfg["physics_solver"]["dt_conv_s"]["value"])
    r_dt = run_case(
        case_id="conv_C1_dt_0p005",
        category="dt_convergence",
        cfg=cfg,
        traj_cfg=c1_cfg,
        mesh=mesh_nom["medium"],
        out_dir=args.runs_dir / "conv_C1_dt_0p005",
        E_film_pa=E_nom,
        nu_film=nu_nom,
        thickness_m=t_nom,
        pitch_m=p_nom,
        mesh_level="medium",
        dt_override_s=dt_conv,
        force=args.force,
    )
    cases.append(r_dt)
    print(f"[dt:{r_dt['case_id']}] wall={r_dt['total_wall_s']}s F_hold={r_dt['hold_force_z_N']:.3f}N fail={r_dt['failed_steps']}", flush=True)

    # Sensitivity runs: E, t, pitch
    sens_specs = [
        ("sens_E_0p5GPa", 5.0e8, t_nom, p_nom, mesh_nom[sens_mesh_lvl]),
        ("sens_E_4GPa", 4.0e9, t_nom, p_nom, mesh_nom[sens_mesh_lvl]),
        ("sens_t_0p05mm", E_nom, 0.00005, p_nom, load_or_build_mesh(cfg, args.runs_dir, sens_mesh_lvl, 0.00005, p_nom)),
        ("sens_t_0p10mm", E_nom, 0.00010, p_nom, load_or_build_mesh(cfg, args.runs_dir, sens_mesh_lvl, 0.00010, p_nom)),
        ("sens_pitch_1p9mm", E_nom, t_nom, 0.0019, load_or_build_mesh(cfg, args.runs_dir, sens_mesh_lvl, t_nom, 0.0019)),
        ("sens_pitch_2p3mm", E_nom, t_nom, 0.0023, load_or_build_mesh(cfg, args.runs_dir, sens_mesh_lvl, t_nom, 0.0023)),
    ]
    for cid, e_s, t_s, p_s, m_s in sens_specs:
        r_s = run_case(
            case_id=cid,
            category="sensitivity",
            cfg=cfg,
            traj_cfg=c1_cfg,
            mesh=m_s,
            out_dir=args.runs_dir / cid,
            E_film_pa=e_s,
            nu_film=nu_nom,
            thickness_m=t_s,
            pitch_m=p_s,
            mesh_level=sens_mesh_lvl,
            force=args.force,
        )
        cases.append(r_s)
        print(f"[sens:{cid}] wall={r_s['total_wall_s']}s F_hold={r_s['hold_force_z_N']:.3f}N max|dA|={r_s['max_abs_dA_active_saved']*100:.2f}% fail={r_s['failed_steps']}", flush=True)

    # Gel-only reference under M2 boundary conditions (C1 and C4 on medium)
    for tid in ("C1_centre_press", "C4_edge_press"):
        cid = f"ref_gel_only_{tid}"
        r_g = run_case(
            case_id=cid,
            category="gel_only_reference",
            cfg=cfg,
            traj_cfg=traj_map[tid],
            mesh=mesh_gel_only_med,
            out_dir=args.runs_dir / cid,
            E_film_pa=float(cfg["gel_block"]["youngs_modulus_pa"]["value"]),
            nu_film=float(cfg["gel_block"]["poisson_ratio"]["value"]),
            thickness_m=t_nom,
            pitch_m=p_nom,
            mesh_level="medium",
            gel_only=True,
            force=args.force,
        )
        cases.append(r_g)
        print(f"[ref:{cid}] wall={r_g['total_wall_s']}s F_hold={r_g['hold_force_z_N']:.3f}N max|dA|={r_g['max_abs_dA_active_saved']*100:.2f}% fail={r_g['failed_steps']}", flush=True)

    # Compute gating checks
    th = cfg["thresholds"]
    by_id = {c["case_id"]: c for c in cases}

    all_healthy = all(
        c["failed_steps"] == 0
        and c["nan_steps"] == 0
        and c["strict_err_steps"] == 0
        and c["min_tet_J_overall"] > 0.0
        and c["min_poly_gap_overall_m"] > 0.0
        for c in cases
    )
    max_lag = max(c["max_tracking_lag_m"] for c in cases)
    total_folds = sum(c["foldover_count_total"] for c in cases)
    max_er_hold = max(c["max_e_ratio_hold"] for c in cases)
    max_er_load = max(c["max_e_ratio_load"] for c in cases)

    main_ids = ["C1_centre_press", "C2_press_slide_x", "C3_press_twist_z", "C4_edge_press"]
    max_dA_nominal = max(by_id[cid]["max_abs_dA_active_saved"] for cid in main_ids)
    max_dA_nominal_all = max(by_id[cid]["max_abs_dA_all_active"] for cid in main_ids)

    # Mesh convergence C1 medium vs fine at hold_end (max depth)
    c1_med_npz = np.load(by_id["C1_centre_press"]["npz_path"])
    c1_fine_npz = np.load(by_id["conv_C1_fine"]["npz_path"])
    h_med = by_id["C1_centre_press"]["hold_frame_idx"]
    h_fine = by_id["conv_C1_fine"]["hold_frame_idx"]

    f_med = float(c1_med_npz["F_contact_N"][h_med][2])
    f_fine = float(c1_fine_npz["F_contact_N"][h_fine][2])
    mesh_force_diff = abs(f_med - f_fine) / abs(f_fine)

    d_med = c1_med_npz["delta_grid_gt"][h_med]
    d_fine = c1_fine_npz["delta_grid_gt"][h_fine]
    mesh_delta_nrmse = float(np.sqrt(np.mean((d_med - d_fine) ** 2)) / np.max(d_fine))

    hd_med = c1_med_npz["hole_centroid_disp_bot_m"][h_med]
    hd_fine = c1_fine_npz["hole_centroid_disp_bot_m"][h_fine]
    mesh_hdisp_rel = float(
        np.sqrt(np.mean(np.sum((hd_med - hd_fine) ** 2, axis=1)))
        / max(float(np.max(np.linalg.norm(hd_fine, axis=1))), 1e-12)
    )

    da_pp_diff = abs(by_id["C1_centre_press"]["max_abs_dA_active_saved"] - by_id["conv_C1_fine"]["max_abs_dA_active_saved"])

    # Timestep convergence C1 medium dt=0.01 vs 0.005
    f_dt = by_id["conv_C1_dt_0p005"]["hold_force_z_N"]
    dt_force_diff = abs(f_med - f_dt) / abs(f_dt)

    checks = [
        {
            "name": "Solver health across all M2 runs",
            "threshold": "0 failed/NaN/strict, J>0, poly_gap>0",
            "actual": f"all_healthy={all_healthy} (cases={len(cases)})",
            "passed": all_healthy,
        },
        {
            "name": "Max indenter tracking lag (all runs)",
            "threshold": f"<= {th['tracking_lag_max_m']:.1e} m",
            "actual": f"{max_lag:.3e} m",
            "passed": max_lag <= float(th["tracking_lag_max_m"]),
        },
        {
            "name": "Top-surface foldovers (all runs)",
            "threshold": f"<= {int(th['surface_foldover_max'])}",
            "actual": f"{total_folds}",
            "passed": total_folds <= int(th["surface_foldover_max"]),
        },
        {
            "name": "Quasi-static energy ratio (hold)",
            "threshold": f"<= {th['energy_ratio_hold_max']}",
            "actual": f"{max_er_hold:.3e}",
            "passed": max_er_hold <= float(th["energy_ratio_hold_max"]),
        },
        {
            "name": "Quasi-static energy ratio (loading)",
            "threshold": f"<= {th['energy_ratio_loading_max']}",
            "actual": f"{max_er_load:.3e}",
            "passed": max_er_load <= float(th["energy_ratio_loading_max"]),
        },
        {
            "name": "Nominal film hole dilation max |dA_3D/A0| (C1-C4 medium)",
            "threshold": f"<= {float(th['hole_dilation_max_abs_rel'])*100:.1f}%",
            "actual": f"{max_dA_nominal*100:.3f}% (all_steps={max_dA_nominal_all*100:.3f}%, gel_ref_C1={by_id['ref_gel_only_C1_centre_press']['max_abs_dA_active_saved']*100:.2f}%)",
            "passed": max_dA_nominal <= float(th["hole_dilation_max_abs_rel"]) and max_dA_nominal_all <= float(th["hole_dilation_max_abs_rel"]),
        },
        {
            "name": "Mesh convergence C1 max depth: Force (medium vs fine)",
            "threshold": f"<= {float(th['mesh_conv_force_med_vs_fine'])*100:.1f}%",
            "actual": f"{mesh_force_diff*100:.3f}% (med={f_med:.4f}N, fine={f_fine:.4f}N)",
            "passed": mesh_force_diff <= float(th["mesh_conv_force_med_vs_fine"]),
        },
        {
            "name": "Mesh convergence C1 max depth: delta-grid NRMSE (medium vs fine)",
            "threshold": f"<= {float(th['mesh_conv_delta_nrmse_med_vs_fine'])*100:.1f}%",
            "actual": f"{mesh_delta_nrmse*100:.3f}%",
            "passed": mesh_delta_nrmse <= float(th["mesh_conv_delta_nrmse_med_vs_fine"]),
        },
        {
            "name": "Mesh convergence C1 max depth: Hole-center disp RMS/max (medium vs fine)",
            "threshold": f"<= {float(th['mesh_conv_hole_disp_rel_med_vs_fine'])*100:.1f}%",
            "actual": f"{mesh_hdisp_rel*100:.3f}%",
            "passed": mesh_hdisp_rel <= float(th["mesh_conv_hole_disp_rel_med_vs_fine"]),
        },
        {
            "name": "Mesh convergence C1: max |dA/A0| abs diff (medium vs fine)",
            "threshold": f"<= {float(th['mesh_conv_dilation_pp_med_vs_fine'])*100:.2f} pp",
            "actual": f"{da_pp_diff*100:.3f} pp",
            "passed": da_pp_diff <= float(th["mesh_conv_dilation_pp_med_vs_fine"]),
        },
        {
            "name": "Timestep convergence C1 medium: Force (dt=0.01 vs 0.005)",
            "threshold": f"<= {float(th['dt_conv_force_rel_diff'])*100:.1f}%",
            "actual": f"{dt_force_diff*100:.3f}% (dt0.01={f_med:.4f}N, dt0.005={f_dt:.4f}N)",
            "passed": dt_force_diff <= float(th["dt_conv_force_rel_diff"]),
        },
    ]

    passed = all(c["passed"] for c in checks)
    payload = {
        "scaling_probe": probe_res,
        "sensitivity_mesh_level": sens_mesh_lvl,
        "cases": cases,
        "convergence_metrics": {
            "mesh_force_diff": mesh_force_diff,
            "mesh_delta_nrmse": mesh_delta_nrmse,
            "mesh_hole_disp_rel": mesh_hdisp_rel,
            "mesh_dilation_pp_diff": da_pp_diff,
            "dt_force_diff": dt_force_diff,
        },
        "checks": checks,
        "passed": passed,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps({"passed": passed, "max_dA_nominal_pct": max_dA_nominal * 100.0}, indent=2))
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
