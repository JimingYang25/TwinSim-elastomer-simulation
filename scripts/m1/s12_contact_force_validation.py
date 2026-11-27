"""Stage s12: Independent validation of ContactSystemFeature.contact_gradient force extraction."""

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
    build_box_trimesh,
    evaluate_snh_state,
    extract_contact_forces,
    make_option_a_scene_config,
    precompute_tet_rest,
    snh_moduli_for_target,
)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--hertz-json", required=True, type=Path)
    parser.add_argument("--runs-dir", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()

    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    hertz = json.loads(args.hertz_json.read_text(encoding="utf-8"))
    seed = int(cfg["seed"]["value"])
    random.seed(seed)
    np.random.seed(seed)

    args.runs_dir.mkdir(parents=True, exist_ok=True)
    uipc_ws = args.runs_dir / "uipc_workspace"
    uipc_ws.mkdir(parents=True, exist_ok=True)

    gel_cfg = cfg["gel_block"]
    lx, ly, lz = [float(x) for x in gel_cfg["size_m"]["value"]]
    nx, ny, nz = [int(x) for x in gel_cfg["grid_cells"]["value"]]
    xs = np.linspace(-lx / 2.0, lx / 2.0, nx + 1, dtype=np.float64)
    ys = np.linspace(-ly / 2.0, ly / 2.0, ny + 1, dtype=np.float64)
    zs = np.linspace(-lz, 0.0, nz + 1, dtype=np.float64)
    gv, gt = build_alt5_tet_mesh_from_axes(xs, ys, zs)

    E = float(gel_cfg["youngs_modulus_pa"]["value"])
    nu = float(gel_cfg["poisson_ratio"]["value"])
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
    ind_size = tuple(float(x) for x in ind_cfg["size_m"]["value"])
    gap0 = float(ind_cfg["initial_gap_m"]["value"])
    iv, it = build_box_trimesh(ind_size, (0.0, 0.0, gap0 + ind_size[2] / 2.0))
    box = G.trimesh(iv, it)
    G.label_surface(box)
    C.AffineBodyConstitution().apply_to(box, float(ind_cfg["abd_stiffness_pa"]["value"]), float(ind_cfg["abd_density_kg_m3"]["value"]))
    sr = [float(x) for x in ind_cfg["constraint_strength_ratio"]["value"]]
    C.SoftTransformConstraint().apply_to(box, np.array([[sr[0]], [sr[1]]], dtype=np.float64))

    sol_cfg = cfg["physics_solver"]
    dt_s = float(sol_cfg["dt_s"]["value"])
    grav = np.asarray([float(x) for x in sol_cfg["gravity_m_s2"]["value"]], dtype=np.float64)
    f_grav_nodal = rest_data["nodal_mass"][:, None] * grav[None, :]

    scene_cfg = make_option_a_scene_config(sol_cfg)
    scene = uipc.Scene(scene_cfg)
    scene.validate_config()
    mu_fric = float(sol_cfg["friction_mu"]["value"])
    scene.contact_tabular().default_model(mu_fric, float(sol_cfg["contact_resistance_pa"]["value"]), True)

    go = scene.objects().create("gel")
    gslot, _ = go.geometries().create(tet)
    io = scene.objects().create("indenter")
    islot, _ = io.geometries().create(box)

    n_press = int(ind_cfg["motion"]["press_steps"]["value"])
    n_hold = int(ind_cfg["motion"]["hold_steps"]["value"])
    n_slide = int(ind_cfg["motion"]["slide_steps"]["value"])
    total_steps = n_press + n_hold + n_slide
    press_d = float(ind_cfg["motion"]["press_depth_m"]["value"])
    slide_dx = float(ind_cfg["motion"]["slide_dx_m"]["value"])

    def commanded_pose(step: int) -> tuple[float, float]:
        if step <= 0:
            return 0.0, 0.0
        if step <= n_press:
            return 0.0, -press_d * (step / n_press)
        if step <= n_press + n_hold:
            return 0.0, -press_d
        s3 = min(step - (n_press + n_hold), n_slide)
        return slide_dx * (s3 / n_slide), -press_d

    def cb(info: uipc.Animation.UpdateInfo) -> None:
        dx, dz = commanded_pose(int(info.frame()))
        T = np.eye(4, dtype=np.float64)
        T[0, 3] = dx
        T[2, 3] = dz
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

    rows: list[dict] = []
    max_unassigned = 0
    max_act_react_rel = 0.0
    failed_steps = 0

    for step in range(1, total_steps + 1):
        t0 = time.perf_counter()
        world.advance()
        wall_s = time.perf_counter() - t0
        world.retrieve()
        stats = eng.frame_stats()
        st = eng.status()
        eng_err = bool(st.has_error()) if hasattr(st, "has_error") else False
        if (not world.is_valid()) or (not stats.get("converged", True)) or eng_err:
            failed_steps += 1

        cur_pos = uipc.view(gslot.geometry().positions()).reshape(-1, 3).copy()
        T_act = uipc.view(islot.geometry().transforms())[0].copy()
        cf = extract_contact_forces(world, dt_s, (gel_off, gel_off + gel_n), (ind_off, ind_off + ind_n))
        snh_st = evaluate_snh_state(cur_pos, gt, rest_data, mod_info["mu_s"], mod_info["lam_s"])

        # Independent FEM internal + gravity force on free vertices vs contact force
        r_free = snh_st["f_int"][free_mask] + f_grav_nodal[free_mask] + cf["gel_vertex_force_N"][free_mask]
        f_ind_tot = cf["ind_force_total_N"]
        f_ind_norm = cf["ind_force_normal_N"]
        f_ind_fric = cf["ind_force_friction_N"]
        f_gel_tot = cf["gel_force_total_N"]
        f_mag = float(np.linalg.norm(f_ind_tot))

        # Fixed-base reaction force R_base = -(f_int_fixed + f_grav_fixed)
        r_base = -np.sum(snh_st["f_int"][fixed_mask] + f_grav_nodal[fixed_mask], axis=0)
        # Global gel balance: R_base + F_contact_gel + F_grav_gel_total (free+fixed handled) -> R_base_on_gel = sum_fixed(f_int + f_grav)
        # Wait: sum_all(f_int + f_grav + f_contact) = 0 in static eq -> F_contact_gel + sum_free(f_int+f_grav) + sum_fixed(f_int+f_grav) = 0
        # On free nodes sum_free(f_int+f_grav+f_contact) = 0 => sum_fixed(f_int+f_grav) = -F_contact_gel_total_minus_free_grav
        f_gel_grav_tot = np.sum(f_grav_nodal, axis=0)
        base_eq_vec = r_base + f_gel_tot + f_gel_grav_tot
        base_eq_rel = float(np.linalg.norm(base_eq_vec) / max(f_mag, 1e-9))
        free_eq_rel = float(np.linalg.norm(r_free) / max(f_mag, 1e-9))
        free_sum_eq_rel = float(np.linalg.norm(np.sum(r_free, axis=0)) / max(f_mag, 1e-9))

        act_react_rel = cf["action_reaction_residual_N"] / max(f_mag, 1e-9) if f_mag > 1e-9 else 0.0
        max_unassigned = max(max_unassigned, cf["unassigned_vertices"])
        max_act_react_rel = max(max_act_react_rel, act_react_rel)

        coulomb_ratio = abs(float(f_ind_tot[0])) / max(float(f_ind_tot[2]), 1e-12) if f_ind_tot[2] > 1e-9 else 0.0
        cmd_dx, cmd_dz = commanded_pose(step)

        rows.append({
            "step": step,
            "t_s": round(step * dt_s, 6),
            "cmd_dx_m": cmd_dx,
            "actual_dx_m": float(T_act[0, 3]),
            "cmd_dz_m": cmd_dz,
            "actual_dz_m": float(T_act[2, 3]),
            "F_ind_x_N": float(f_ind_tot[0]),
            "F_ind_z_N": float(f_ind_tot[2]),
            "F_ind_norm_x_N": float(f_ind_norm[0]),
            "F_ind_norm_z_N": float(f_ind_norm[2]),
            "F_ind_fric_x_N": float(f_ind_fric[0]),
            "F_ind_fric_z_N": float(f_ind_fric[2]),
            "F_gel_x_N": float(f_gel_tot[0]),
            "F_gel_z_N": float(f_gel_tot[2]),
            "R_base_x_N": float(r_base[0]),
            "R_base_z_N": float(r_base[2]),
            "coulomb_ratio": coulomb_ratio,
            "free_eq_rel": free_eq_rel,
            "free_sum_eq_rel": free_sum_eq_rel,
            "base_eq_rel": base_eq_rel,
            "act_react_rel": act_react_rel,
            "wall_s": round(wall_s, 6),
        })

    csv_path = args.runs_dir / "force_validation.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    th = cfg["thresholds"]
    hold_end = rows[n_press + n_hold - 1]
    slide_start = int(th["steady_slide_step_start"])
    steady_rows = [r for r in rows if r["step"] >= slide_start]
    mean_coulomb = float(np.mean([r["coulomb_ratio"] for r in steady_rows]))
    coulomb_rel_err = abs(mean_coulomb - mu_fric) / mu_fric

    # dt^2 scaling & invariance from Hertz medium (dt=0.01 vs dt=0.005)
    hm = hertz["cases"]["medium"]
    hm5 = hertz["cases"]["medium_dt005"]
    g1 = abs(hm["hold_grad_details"]["raw_ind_grad_z"])
    g2 = abs(hm5["hold_grad_details"]["raw_ind_grad_z"])
    dt2_ratio = g1 / g2
    dt2_ratio_err = abs(dt2_ratio - 4.0) / 4.0
    dt_force_inv_err = abs(hm["hold_F_sim_z_N"] - hm5["hold_F_sim_z_N"]) / hm5["hold_F_sim_z_N"]
    hertz_fine_err = abs(hertz["cases"]["fine"]["hold_force_rel_err_hertz"])

    slide_end = rows[-1]
    sign_ok = (
        hold_end["F_ind_z_N"] > 0.0
        and hold_end["F_gel_z_N"] < 0.0
        and slide_end["F_ind_x_N"] < 0.0
        and slide_end["F_gel_x_N"] > 0.0
        and abs(slide_end["F_ind_fric_x_N"]) > abs(slide_end["F_ind_norm_x_N"])
    )

    checks = [
        {"name": "Vertex partitioning (0 unassigned contact verts)", "threshold": "== 0", "actual": f"{max_unassigned}", "passed": max_unassigned <= int(th["unassigned_vertices_max"])},
        {"name": "Global action-reaction balance (all 100 steps)", "threshold": f"<= {th['action_reaction_rel_max']:.1e}", "actual": f"{max_act_react_rel:.3e}", "passed": max_act_react_rel <= float(th["action_reaction_rel_max"])},
        {"name": "Sign & +N/+F separation (press & +X slide)", "threshold": "F_ind_z>0, F_ind_x<0, |F_fric_x|>|F_norm_x|", "actual": f"hold_Fz={hold_end['F_ind_z_N']:+.4f} N, slide_Fx={slide_end['F_ind_x_N']:+.4f} N (fric={slide_end['F_ind_fric_x_N']:+.4f}, norm={slide_end['F_ind_norm_x_N']:+.4f})", "passed": sign_ok},
        {"name": "dt^2 scaling ratio (Hertz med dt=0.01 vs 0.005)", "threshold": f"|ratio - 4.0|/4.0 <= {th['dt2_ratio_rel_err_max']}", "actual": f"ratio={dt2_ratio:.5f} (rel_err={dt2_ratio_err:.4e})", "passed": dt2_ratio_err <= float(th["dt2_ratio_rel_err_max"])},
        {"name": "Physical force invariance across dt", "threshold": f"rel_diff <= {th['dt_force_invariance_rel_max']}", "actual": f"{dt_force_inv_err:.4e}", "passed": dt_force_inv_err <= float(th["dt_force_invariance_rel_max"])},
        {"name": "Independent FEM normal equilibrium (hold step 50)", "threshold": f"free <= {th['normal_eq_rel_max']}, base <= {th['base_reaction_eq_rel_max']}", "actual": f"free={hold_end['free_eq_rel']:.3e}, base={hold_end['base_eq_rel']:.3e}", "passed": hold_end["free_eq_rel"] <= float(th["normal_eq_rel_max"]) and hold_end["base_eq_rel"] <= float(th["base_reaction_eq_rel_max"])},
        {"name": "Independent FEM tangential+normal equilibrium (slide step 100)", "threshold": f"free <= {th['tangential_eq_rel_max']}, base <= {th['base_reaction_eq_rel_max']}", "actual": f"free={slide_end['free_eq_rel']:.3e}, base={slide_end['base_eq_rel']:.3e}", "passed": slide_end["free_eq_rel"] <= float(th["tangential_eq_rel_max"]) and slide_end["base_eq_rel"] <= float(th["base_reaction_eq_rel_max"])},
        {"name": "Dynamic Coulomb friction ratio (steps 75-100)", "threshold": f"|ratio - {mu_fric}|/{mu_fric} <= {th['coulomb_ratio_rel_err_max']}", "actual": f"mean={mean_coulomb:.4f} (rel_err={coulomb_rel_err:.4f})", "passed": coulomb_rel_err <= float(th["coulomb_ratio_rel_err_max"])},
        {"name": "Analytical Hertz fine force agreement", "threshold": f"<= {th['hertz_fine_force_rel_max']}", "actual": f"{hertz_fine_err:.4f}", "passed": hertz_fine_err <= float(th["hertz_fine_force_rel_max"])},
    ]

    validated = (failed_steps == 0) and all(c["passed"] for c in checks)
    payload = {
        "contact_gradient_validation_status": "validated" if validated else "unvalidated",
        "failed_steps": failed_steps,
        "dt2_ratio": dt2_ratio,
        "dt2_ratio_rel_err": dt2_ratio_err,
        "dt_force_invariance_rel_err": dt_force_inv_err,
        "mean_coulomb_ratio_steady": mean_coulomb,
        "coulomb_rel_err": coulomb_rel_err,
        "hold_end": hold_end,
        "slide_end": slide_end,
        "csv_path": str(csv_path),
        "checks": checks,
        "passed": validated,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps({"validation_status": payload["contact_gradient_validation_status"], "mean_coulomb": mean_coulomb, "dt2_ratio": dt2_ratio}, indent=2))
    return 0 if validated else 1


if __name__ == "__main__":
    raise SystemExit(main())
