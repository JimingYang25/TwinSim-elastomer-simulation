"""Stage s13: 40x40x7 mm DualTac thin-layer gel-only benchmark & convergence study."""

from __future__ import annotations

import argparse
import csv
import json
import random
import sys
import time
from pathlib import Path

import numpy as np
import uipc  # type: ignore
import yaml
from uipc import constitution as C  # type: ignore
from uipc import geometry as G  # type: ignore

sys.path.insert(0, str(Path(__file__).resolve().parent))
from m1_common import (
    build_alt5_tet_mesh_from_axes,
    build_icosphere,
    dimitriadis_bonded_force,
    evaluate_snh_state,
    extract_contact_forces,
    graded_1d_symmetric,
    hertz_sphere_force,
    hertz_sphere_radius,
    make_option_a_scene_config,
    point_to_convex_trimesh_signed_gap,
    precompute_tet_rest,
    snh_moduli_for_target,
)


def run_thin_case(cfg: dict, case_name: str, mesh_cfg: dict, dt_s: float, nu_override: float | None, out_dir: Path) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    uipc_ws = out_dir / "uipc_workspace"
    uipc_ws.mkdir(parents=True, exist_ok=True)

    seed = int(cfg["seed"]["value"])
    random.seed(seed)
    np.random.seed(seed)

    gel_cfg = cfg["gel_block"]
    lx, ly, lz = [float(x) for x in gel_cfg["size_m"]["value"]]
    hc = float(gel_cfg["core_half_width_m"]["value"])
    xs = graded_1d_symmetric(hc, int(mesh_cfg["n_core_half"]), lx / 2.0, int(mesh_cfg["n_out_xy"]))
    ys = xs.copy()
    zs = np.linspace(-lz, 0.0, int(mesh_cfg["nz"]) + 1, dtype=np.float64)
    gv, gt = build_alt5_tet_mesh_from_axes(xs, ys, zs)
    core_dx = float(hc / int(mesh_cfg["n_core_half"]))

    E = float(gel_cfg["youngs_modulus_pa"]["value"])
    nu = float(nu_override if nu_override is not None else gel_cfg["poisson_ratio"]["value"])
    rho = float(gel_cfg["density_kg_m3"]["value"])
    mod_info = snh_moduli_for_target(E, nu)
    rest_data = precompute_tet_rest(gv, gt, rho)

    tet = G.tetmesh(gv, gt)
    G.label_surface(tet)
    C.StableNeoHookean().apply_to(tet, C.ElasticModuli.lame(mod_info["lam_in"], mod_info["mu_in"]), rho)
    fixed_mask = gv[:, 2] <= -lz + 1e-12
    free_mask = ~fixed_mask
    uipc.view(tet.vertices().find("is_fixed"))[fixed_mask] = 1

    ind_cfg = cfg["indenter"]
    R = float(ind_cfg["radius_m"]["value"])
    gap0 = float(ind_cfg["initial_gap_m"]["value"])
    sv, sf = build_icosphere(R, (0.0, 0.0, R + gap0), subdiv=int(ind_cfg["icosphere_subdiv"]["value"]))
    sph = G.trimesh(sv, sf)
    G.label_surface(sph)
    C.AffineBodyConstitution().apply_to(sph, float(ind_cfg["abd_stiffness_pa"]["value"]), float(ind_cfg["abd_density_kg_m3"]["value"]))
    sr = [float(x) for x in ind_cfg["constraint_strength_ratio"]["value"]]
    C.SoftTransformConstraint().apply_to(sph, np.array([[sr[0]], [sr[1]]], dtype=np.float64))

    sol_cfg = json.loads(json.dumps(cfg["physics_solver"]))
    sol_cfg["dt_s"]["value"] = dt_s
    grav = np.asarray([float(x) for x in sol_cfg["gravity_m_s2"]["value"]], dtype=np.float64)
    f_grav_nodal = rest_data["nodal_mass"][:, None] * grav[None, :]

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
    islot, _ = io.geometries().create(sph)

    base_dt = float(cfg["physics_solver"]["dt_s"]["value"])
    scale = round(base_dt / dt_s)
    n_settle = int(ind_cfg["motion"]["gravity_settle_steps"]["value"]) * scale
    n_press = int(ind_cfg["motion"]["press_steps"]["value"]) * scale
    n_hold = int(ind_cfg["motion"]["hold_steps"]["value"]) * scale
    n_retract = int(ind_cfg["motion"]["retract_steps"]["value"]) * scale
    total_steps = n_settle + n_press + n_hold + n_retract
    travel = float(ind_cfg["motion"]["total_travel_m"]["value"])

    def commanded_dz(step: int) -> float:
        if step <= n_settle:
            return 0.0
        s = step - n_settle
        if s <= n_press:
            return -travel * (s / n_press)
        if s <= n_press + n_hold:
            return -travel
        s3 = min(s - (n_press + n_hold), n_retract)
        return -travel * (1.0 - s3 / n_retract)

    def cb(info: uipc.Animation.UpdateInfo) -> None:
        T = np.eye(4, dtype=np.float64)
        T[2, 3] = commanded_dz(int(info.frame()))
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

    top_idx = np.where(gv[:, 2] >= -1e-12)[0]
    top_r = np.hypot(gv[top_idx, 0], gv[top_idx, 1])
    near_mask = top_r <= 2.5 * R
    apex_i = int(top_idx[np.argmin(top_r)])
    sph_hom = np.hstack([sv, np.ones((sv.shape[0], 1), dtype=np.float64)])

    prev_pos = gv.copy()
    z_settled_top = np.zeros_like(gv[top_idx, 2])
    hold_step = n_settle + n_press + n_hold
    hold_profile = None

    rows: list[dict] = []
    failed_steps = 0
    nan_steps = 0
    strict_err_steps = 0
    min_tet_j_overall = float("inf")
    min_gap_overall = float("inf")
    min_sph_gap_overall = float("inf")

    for step in range(1, total_steps + 1):
        t0 = time.perf_counter()
        world.advance()
        wall_s = time.perf_counter() - t0
        world.retrieve()
        stats = eng.frame_stats()
        st = eng.status()
        eng_err = bool(st.has_error()) if hasattr(st, "has_error") else False

        cur_pos = uipc.view(gslot.geometry().positions()).reshape(-1, 3).copy()
        T_act = uipc.view(islot.geometry().transforms())[0].copy()
        center_cur = (T_act @ np.array([0.0, 0.0, R + gap0, 1.0]))[:3]
        sph_cur = (sph_hom @ T_act.T)[:, :3]
        if step == n_settle:
            z_settled_top = cur_pos[top_idx, 2].copy()

        cmd_dz = commanded_dz(step)
        act_dz = float(T_act[2, 3])
        delta_actual = float(z_settled_top[np.argmin(top_r)] - cur_pos[apex_i, 2]) if step >= n_settle else 0.0

        min_gap = point_to_convex_trimesh_signed_gap(cur_pos[top_idx[near_mask]], sph_cur, sf, center_cur)
        min_sph_gap = float(np.min(np.linalg.norm(cur_pos[top_idx] - center_cur[None, :], axis=1) - R))

        cf = extract_contact_forces(world, dt_s, (gel_off, gel_off + gel_n), (ind_off, ind_off + ind_n))
        f_sim_z = float(cf["ind_force_total_N"][2])
        f_hertz = hertz_sphere_force(E, nu, R, delta_actual)
        f_dim = dimitriadis_bonded_force(E, nu, R, lz, delta_actual)
        a_hertz = hertz_sphere_radius(R, delta_actual)

        top_fz = -cf["gel_vertex_force_N"][top_idx, 2]
        fmax = float(np.max(top_fz)) if len(top_fz) else 0.0
        contact_mask = (top_fz > 0.01 * fmax) if fmax > 1e-9 else np.zeros(len(top_idx), dtype=bool)
        if np.any(contact_mask):
            a_lo = float(np.max(top_r[contact_mask]))
            outside = top_r > a_lo + 1e-12
            a_hi = float(np.min(top_r[outside])) if np.any(outside) else a_lo
            a_mid = 0.5 * (a_lo + a_hi)
        else:
            a_lo = a_hi = a_mid = 0.0
        halo_mask = np.linalg.norm(cf["gel_vertex_force_N"][top_idx], axis=1) > 1e-9
        a_ipc_halo = float(np.max(top_r[halo_mask])) if np.any(halo_mask) else 0.0

        snh_st = evaluate_snh_state(cur_pos, gt, rest_data, mod_info["mu_s"], mod_info["lam_s"])
        vel_bdf1 = (cur_pos - prev_pos) / dt_s
        e_kin = float(0.5 * np.sum(rest_data["nodal_mass"] * np.sum(vel_bdf1 * vel_bdf1, axis=1)))
        e_el = float(snh_st["e_elastic"])
        e_ratio = e_kin / e_el if e_el > 1e-15 else 0.0

        r_free = snh_st["f_int"][free_mask] + f_grav_nodal[free_mask] + cf["gel_vertex_force_N"][free_mask]
        eq_res_rel = float(np.linalg.norm(r_free) / max(abs(f_sim_z), 1e-6))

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

        min_tet_j_overall = min(min_tet_j_overall, snh_st["min_J"])
        min_gap_overall = min(min_gap_overall, min_gap)
        min_sph_gap_overall = min(min_sph_gap_overall, min_sph_gap)
        prev_pos = cur_pos

        if step == hold_step:
            hold_profile = {
                "r": np.hypot(cur_pos[top_idx, 0], cur_pos[top_idx, 1]),
                "delta_sim": z_settled_top - cur_pos[top_idx, 2],
                "delta_actual": delta_actual,
                "top_xy": gv[top_idx, :2],
            }

        rows.append({
            "step": step,
            "t_s": round(step * dt_s, 6),
            "cmd_dz_m": cmd_dz,
            "actual_dz_m": act_dz,
            "tracking_lag_m": abs(act_dz - cmd_dz),
            "min_gap_m": min_gap,
            "min_sphere_gap_m": min_sph_gap,
            "actual_gel_delta_m": delta_actual,
            "F_sim_z_N": f_sim_z,
            "F_hertz_N": f_hertz,
            "F_dimitriadis_N": f_dim,
            "a_sim_lo_m": a_lo,
            "a_sim_mid_m": a_mid,
            "a_sim_hi_m": a_hi,
            "a_ipc_halo_m": a_ipc_halo,
            "a_hertz_m": a_hertz,
            "chi_a_over_h": a_hertz / lz,
            "E_kin_J": e_kin,
            "E_elastic_J": e_el,
            "E_ratio": e_ratio,
            "eq_residual_rel": eq_res_rel,
            "min_tet_J": snh_st["min_J"],
            "newton_iters": int(stats.get("newton_iterations", 0)),
            "pcg_iters": int(stats.get("linear_solver_iterations", 0)),
            "wall_s": round(wall_s, 6),
            "strict_err": eng_err,
        })

    # Retraction recovery relative to gravity-settled baseline at end of retraction
    retract_err = float(np.max(np.abs(cur_pos[top_idx, 2] - z_settled_top)))
    assert hold_profile is not None
    recovery_rel = retract_err / hold_profile["delta_actual"]

    csv_path = out_dir / "metrics.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    np.savez(
        out_dir / "profile_hold.npz",
        r=hold_profile["r"],
        delta_sim=hold_profile["delta_sim"],
        top_xy=hold_profile["top_xy"],
        delta_actual=np.array(hold_profile["delta_actual"]),
    )

    hold_row = rows[hold_step - 1]
    load_rows = rows[n_settle : n_settle + n_press]
    hold_rows = rows[n_settle + n_press : hold_step]
    return {
        "case": case_name,
        "nu": nu,
        "dt_s": dt_s,
        "n_verts": int(gv.shape[0]),
        "n_tets": int(gt.shape[0]),
        "core_dx_m": core_dx,
        "total_steps": total_steps,
        "failed_steps": failed_steps,
        "nan_steps": nan_steps,
        "strict_err_steps": strict_err_steps,
        "min_tet_J_overall": min_tet_j_overall,
        "min_gap_overall_m": min_gap_overall,
        "min_sphere_gap_overall_m": min_sph_gap_overall,
        "max_tracking_lag_m": float(max(r["tracking_lag_m"] for r in rows)),
        "hold_delta_actual_m": hold_row["actual_gel_delta_m"],
        "hold_F_sim_z_N": hold_row["F_sim_z_N"],
        "hold_F_hertz_N": hold_row["F_hertz_N"],
        "hold_F_dimitriadis_N": hold_row["F_dimitriadis_N"],
        "hold_a_sim_lo_m": hold_row["a_sim_lo_m"],
        "hold_a_sim_mid_m": hold_row["a_sim_mid_m"],
        "hold_a_sim_hi_m": hold_row["a_sim_hi_m"],
        "hold_a_ipc_halo_m": hold_row["a_ipc_halo_m"],
        "hold_a_hertz_m": hold_row["a_hertz_m"],
        "hold_chi_a_over_h": hold_row["chi_a_over_h"],
        "hold_eq_residual_rel": hold_row["eq_residual_rel"],
        "retraction_recovery_abs_m": retract_err,
        "retraction_recovery_rel": recovery_rel,
        "max_energy_ratio_loading": float(max(r["E_ratio"] for r in load_rows)),
        "max_energy_ratio_hold": float(max(r["E_ratio"] for r in hold_rows)),
        "mean_newton_iters": float(np.mean([r["newton_iters"] for r in rows])),
        "mean_pcg_iters": float(np.mean([r["pcg_iters"] for r in rows])),
        "total_wall_s": float(sum(r["wall_s"] for r in rows)),
        "csv_path": str(csv_path),
        "profile_path": str(out_dir / "profile_hold.npz"),
    }


def interpolate_radial_profile(r_pts: np.ndarray, d_pts: np.ndarray, r_grid: np.ndarray) -> np.ndarray:
    """Bin/average radial displacement onto a fixed 1D grid for cross-mesh profile comparison."""
    out = np.zeros_like(r_grid)
    dr = r_grid[1] - r_grid[0]
    for idx, rg in enumerate(r_grid):
        m = np.abs(r_pts - rg) <= max(0.75 * dr, 0.0007)
        if np.any(m):
            out[idx] = float(np.mean(d_pts[m]))
        else:
            nearest = int(np.argmin(np.abs(r_pts - rg)))
            out[idx] = float(d_pts[nearest])
    return out


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--runs-dir", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()

    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    dt_base = float(cfg["physics_solver"]["dt_s"]["value"])
    dt_fine = float(cfg["timestep_study"]["dt_fine_s"])
    nu_diag = float(cfg["gel_block"]["diagnostic_poisson_ratio"]["value"])

    cases: dict[str, dict] = {}
    for mname in ["coarse", "medium", "fine"]:
        cases[mname] = run_thin_case(cfg, mname, cfg["meshes"][mname], dt_base, None, args.runs_dir / mname)
    cases["medium_dt005"] = run_thin_case(
        cfg, "medium_dt005", cfg["meshes"][cfg["timestep_study"]["mesh"]], dt_fine, None, args.runs_dir / "medium_dt005"
    )
    cases["medium_nu048_diag"] = run_thin_case(
        cfg, "medium_nu048_diag", cfg["meshes"]["medium"], dt_base, nu_diag, args.runs_dir / "medium_nu048_diag"
    )

    th = cfg["thresholds"]
    fine = cases["fine"]
    med = cases["medium"]
    med_dt = cases["medium_dt005"]

    mesh_force_diff = abs(med["hold_F_sim_z_N"] - fine["hold_F_sim_z_N"]) / fine["hold_F_sim_z_N"]
    dt_force_diff = abs(med["hold_F_sim_z_N"] - med_dt["hold_F_sim_z_N"]) / med_dt["hold_F_sim_z_N"]

    p_med = np.load(med["profile_path"])
    p_fine = np.load(fine["profile_path"])
    r_grid = np.linspace(0.0, float(th["profile_r_max_m"]), 25)
    prof_m = interpolate_radial_profile(p_med["r"], p_med["delta_sim"], r_grid)
    prof_f = interpolate_radial_profile(p_fine["r"], p_fine["delta_sim"], r_grid)
    prof_nrmse = float(np.sqrt(np.mean((prof_m - prof_f) ** 2)) / fine["hold_delta_actual_m"])

    rad_tol = max(float(th["contact_radius_rel_tol"]) * fine["hold_a_sim_mid_m"], med["core_dx_m"])
    rad_diff = abs(med["hold_a_sim_mid_m"] - fine["hold_a_sim_mid_m"])

    gated_cases = [cases[k] for k in ["coarse", "medium", "fine", "medium_dt005"]]
    all_healthy = all(
        c["failed_steps"] == 0 and c["nan_steps"] == 0 and c["strict_err_steps"] == 0 and c["min_tet_J_overall"] > 0.0 and c["min_gap_overall_m"] > 0.0
        for c in gated_cases
    )

    checks = [
        {"name": "Thin-layer solver health (4 gated runs)", "threshold": "0 failed/NaN/strict, J>0, gap>0", "actual": f"all_healthy={all_healthy}", "passed": all_healthy},
        {"name": "Thin-layer mesh convergence (med vs fine force)", "threshold": f"rel_diff <= {th['mesh_conv_force_med_vs_fine']}", "actual": f"{mesh_force_diff:.4f} (med={med['hold_F_sim_z_N']:.4f} vs fine={fine['hold_F_sim_z_N']:.4f} N)", "passed": mesh_force_diff <= float(th["mesh_conv_force_med_vs_fine"])},
        {"name": "Thin-layer mesh convergence (profile NRMSE)", "threshold": f"NRMSE <= {th['mesh_conv_profile_nrmse']}", "actual": f"{prof_nrmse:.4f}", "passed": prof_nrmse <= float(th["mesh_conv_profile_nrmse"])},
        {"name": "Thin-layer mesh convergence (contact radius)", "threshold": f"|a_med - a_fine| <= {rad_tol*1e3:.3f} mm", "actual": f"{rad_diff*1e3:.3f} mm (med={med['hold_a_sim_mid_m']*1e3:.2f}, fine={fine['hold_a_sim_mid_m']*1e3:.2f})", "passed": rad_diff <= rad_tol},
        {"name": "Thin-layer timestep convergence (dt 0.01 vs 0.005)", "threshold": f"rel_diff <= {th['dt_conv_force']}", "actual": f"{dt_force_diff:.4f}", "passed": dt_force_diff <= float(th["dt_conv_force"])},
        {"name": "Thin-layer fine static equilibrium (hold)", "threshold": f"rel <= {th['static_eq_residual_fine']}", "actual": f"{fine['hold_eq_residual_rel']:.3e}", "passed": fine["hold_eq_residual_rel"] <= float(th["static_eq_residual_fine"])},
        {"name": "Thin-layer fine quasi-static energy ratio", "threshold": f"hold <= {th['energy_ratio_hold_max']}, load <= {th['energy_ratio_loading_max']}", "actual": f"hold={fine['max_energy_ratio_hold']:.3e}, load={fine['max_energy_ratio_loading']:.3e}", "passed": fine["max_energy_ratio_hold"] <= float(th["energy_ratio_hold_max"]) and fine["max_energy_ratio_loading"] <= float(th["energy_ratio_loading_max"])},
        {"name": "Thin-layer fine retraction recovery", "threshold": f"rel <= {th['retraction_recovery_rel_max']}", "actual": f"{fine['retraction_recovery_rel']:.3e} ({fine['retraction_recovery_abs_m']*1e6:.2f} um)", "passed": fine["retraction_recovery_rel"] <= float(th["retraction_recovery_rel_max"])},
        {"name": "Thin-layer fine indenter tracking lag", "threshold": f"<= {th['tracking_lag_max_m']:.1e} m", "actual": f"{fine['max_tracking_lag_m']:.3e} m", "passed": fine["max_tracking_lag_m"] <= float(th["tracking_lag_max_m"])},
    ]

    overall = all(c["passed"] for c in checks)
    payload = {
        "cases": cases,
        "mesh_conv_force_med_vs_fine": mesh_force_diff,
        "mesh_conv_profile_nrmse": prof_nrmse,
        "mesh_conv_contact_radius_diff_m": rad_diff,
        "dt_conv_force": dt_force_diff,
        "nu048_diagnostic_stiffening_ratio": cases["medium_nu048_diag"]["hold_F_sim_z_N"] / med["hold_F_sim_z_N"],
        "checks": checks,
        "passed": overall,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps({"passed": overall, "mesh_force_diff": mesh_force_diff, "dt_force_diff": dt_force_diff, "prof_nrmse": prof_nrmse}, indent=2))
    return 0 if overall else 1


if __name__ == "__main__":
    raise SystemExit(main())
