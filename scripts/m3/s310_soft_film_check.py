"""Stage s310: M2.5 soft-elastomer film constitutive check, modulus sweep {5, 15, 30} MPa, and mesh convergence at 15 MPa."""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import numpy as np
import uipc  # type: ignore
import yaml
from uipc import constitution as C  # type: ignore
from uipc import geometry as G  # type: ignore

sys.path.insert(0, str(Path(__file__).resolve().parent))
from m3_common import (  # noqa: E402
    apply_gel_film_constitution,
    build_gel_film_mesh,
    build_indenter_meshes,
    compute_hole_metrics,
    evaluate_multimaterial_snh,
    evaluate_snh_state,
    extract_contact_forces,
    make_option_a_scene_config,
    point_to_convex_trimesh_signed_gap,
    precompute_tet_rest,
    rasterize_eulerian_grid,
    snh_moduli_for_target_versioned,
)

FINE_MESH_PARAMS = {
    "N": 16,
    "n_r": 2,
    "n_rin": 0,
    "n_up": 7,
    "n_film": 1,
    "n_low": 6,
    "n_margin": 3,
}


def run_1tet_snh_check(E_target: float, nu_target: float, rho: float, expected_ver: str) -> dict[str, Any]:
    """Verify StableNeoHookean version-locked effective E and nu on a single tet."""
    mod = snh_moduli_for_target_versioned(E_target, nu_target, expected_version=expected_ver)
    Vs = np.array([[0.0, 0.0, 0.0], [0.01, 0.0, 0.0], [0.0, 0.01, 0.0], [0.0, 0.0, 0.01]], dtype=np.float64)
    Ts = np.array([[0, 1, 2, 3]], dtype=np.int32)
    lame_mod = C.ElasticModuli.lame(mod["lam_in"], mod["mu_in"])
    grav_mag = 30.0 * (E_target / 1.0e5) * (1070.0 / rho)

    def _solve(grav: list[float]) -> tuple[np.ndarray, np.ndarray]:
        tet = G.tetmesh(Vs, Ts)
        G.label_surface(tet)
        C.StableNeoHookean().apply_to(tet, lame_mod, rho)
        uipc.view(tet.vertices().find("is_fixed"))[[0, 1, 2]] = 1
        sc_cfg = uipc.Scene.default_config()
        sc_cfg["dt"] = 0.01
        sc_cfg["gravity"] = [[grav[0]], [grav[1]], [grav[2]]]
        sc_cfg["contact"]["d_hat"] = 1e-5
        sc_cfg["newton"]["velocity_tol"] = 1e-8
        sc_cfg["newton"]["velocity_tol_relative"] = 0.0
        sc_cfg["newton"]["semi_implicit"]["enable"] = 0
        sc_cfg["linear_system"]["tol_rate"] = 1e-9
        sc_cfg["extras"]["strict_mode"]["enable"] = 1
        sc = uipc.Scene(sc_cfg)
        obj = sc.objects().create("tet")
        slot, _ = obj.geometries().create(tet)
        with tempfile.TemporaryDirectory() as td:
            eng = uipc.Engine("cuda", td)
            w = uipc.World(eng)
            w.init(sc)
            for _ in range(180):
                w.advance()
            w.retrieve()
            x = uipc.view(slot.geometry().positions()).reshape(-1, 3).copy()
        return x, x[3] - Vs[3]

    x_z, du_z = _solve([0.0, 0.0, -grav_mag])
    _, du_x = _solve([grav_mag, 0.0, 0.0])

    rd = precompute_tet_rest(Vs, Ts, rho)
    v0 = float(rd["v0"][0])
    m3 = float(rd["nodal_mass"][3])
    h = 0.01
    fg_z = np.array([0.0, 0.0, -grav_mag * m3], dtype=np.float64)
    M_meas = float(fg_z[2] / (du_z[2] * (v0 / (h * h))))
    mu_meas = float((grav_mag * m3) / (du_x[0] * (v0 / (h * h))))
    lam_meas = M_meas - 2.0 * mu_meas
    E_meas = float(mu_meas * (3.0 * lam_meas + 2.0 * mu_meas) / (lam_meas + mu_meas))
    nu_meas = float(lam_meas / (2.0 * (lam_meas + mu_meas)))

    snh_st = evaluate_snh_state(x_z, Ts, rd, mod["mu_s"], mod["lam_s"])
    pk1_err = float(np.linalg.norm(snh_st["f_int"][3] + fg_z) / np.linalg.norm(fg_z))
    E_rel_err = float(abs(E_meas - E_target) / E_target)
    nu_abs_err = float(abs(nu_meas - nu_target))
    passed = E_rel_err <= 0.005 and nu_abs_err <= 0.002 and pk1_err <= 1e-5
    return {
        "E_target_pa": E_target,
        "E_meas_pa": E_meas,
        "E_rel_err": E_rel_err,
        "nu_target": nu_target,
        "nu_meas": nu_meas,
        "nu_abs_err": nu_abs_err,
        "pk1_err": pk1_err,
        "passed": passed,
    }


def _load_or_build_mesh(cfg: dict[str, Any], twin_root: Path, level: str) -> dict[str, Any]:
    cached = twin_root / "runs" / "m2" / "meshes" / f"mesh_{level}.npz"
    if cached.exists():
        d = np.load(cached)
        return {k: d[k] for k in d.files}
    gel_cfg = cfg["gel_block"]
    film_cfg = cfg["paper_film"]
    m_params = film_cfg["mesh_params"] if level == "medium" else FINE_MESH_PARAMS
    return build_gel_film_mesh(
        size_m=tuple(float(x) for x in gel_cfg["size_m"]["value"]),
        plane_z_m=float(film_cfg["plane_z_m"]["value"]),
        thickness_m=float(film_cfg["thickness_m"]["value"]),
        grid_count=tuple(int(x) for x in film_cfg["grid_count"]["value"]),
        pitch_m=float(film_cfg["pitch_m"]["value"]),
        aperture_diameter_m=float(film_cfg["aperture_diameter_m"]["value"]),
        mesh_params=m_params,
    )


def run_c1_case(
    case_id: str,
    mesh_level: str,
    mesh: dict[str, Any],
    cfg: dict[str, Any],
    E_film_pa: float,
    nu_film: float,
    work_dir: Path,
) -> dict[str, Any]:
    """Run C1_centre_press (sphere r=6mm, 1.0mm press) at given film modulus and mesh level."""
    gel_cfg = cfg["gel_block"]
    sol_cfg = cfg["physics_solver"]
    expected_ver = str(gel_cfg["snh_compat_pyuipc_version"]["value"])
    mod_gel = snh_moduli_for_target_versioned(
        float(gel_cfg["youngs_modulus_pa"]["value"]),
        float(gel_cfg["poisson_ratio"]["value"]),
        expected_version=expected_ver,
    )
    mod_film = snh_moduli_for_target_versioned(E_film_pa, nu_film, expected_version=expected_ver)
    rho_gel = float(gel_cfg["density_kg_m3"]["value"])
    gap0 = float(sol_cfg["initial_gap_m"]["value"])
    dt_s = float(sol_cfg["dt_s"]["value"])

    gv, gt = mesh["verts"], mesh["tets"]
    tet_reg = mesh["tet_region"]
    top_tris = mesh["top_tris"]
    fixed_mask = mesh["fixed_mask"]
    top_idx = np.where(mesh["top_vert_mask"])[0]
    hole_bot = mesh["hole_nodes_bot"]

    rest_data = precompute_tet_rest(gv, gt, rho_gel)
    tet_mu_s = np.where(tet_reg == 1, mod_film["mu_s"], mod_gel["mu_s"])
    tet_lam_s = np.where(tet_reg == 1, mod_film["lam_s"], mod_gel["lam_s"])

    tet = G.tetmesh(gv, gt)
    G.label_surface(tet)
    apply_gel_film_constitution(tet, tet_reg, mod_gel, mod_film, rho_gel)
    uipc.view(tet.vertices().find("is_fixed"))[fixed_mask] = 1

    c1_traj = {
        "shape": "sphere",
        "radius_m": 0.006,
        "xy_m": [0.0, 0.0],
    }
    parts = build_indenter_meshes(c1_traj, gap0)
    pv, pf, pc = parts[0]
    ind_mesh = G.trimesh(pv, pf.astype(np.int32))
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

    n_settle, n_press, n_hold = 3, 22, 2
    total_steps = n_settle + n_press + n_hold
    depth_m = 0.0010

    def _cmd_T(step: int) -> np.ndarray:
        T = np.eye(4, dtype=np.float64)
        if step <= n_settle:
            return T
        s = min(step - n_settle, n_press)
        T[:3, 3] = np.array([0.0, 0.0, -(gap0 + depth_m) * (s / n_press)], dtype=np.float64)
        return T

    def cb(info: uipc.Animation.UpdateInfo) -> None:
        T = _cmd_T(int(info.frame()))
        for gs in info.geo_slots():
            uipc.view(gs.geometry().instances().find("is_constrained"))[0] = 1
            uipc.view(gs.geometry().instances().find("aim_transform"))[0] = T

    scene.animator().insert(io, cb)
    ws = work_dir / case_id / "uipc_workspace"
    ws.mkdir(parents=True, exist_ok=True)
    eng = uipc.Engine(str(sol_cfg["backend"]["value"]), str(ws))
    world = uipc.World(eng)
    world.init(scene)

    gel_off = int(uipc.view(gslot.geometry().meta().find("global_vertex_offset"))[0])
    gel_n = int(gslot.geometry().vertices().size())
    ind_off = int(uipc.view(islot.geometry().meta().find("global_vertex_offset"))[0])
    ind_n = int(islot.geometry().vertices().size())

    grid_cfg = cfg["evaluation_grid"]
    sx, sy = [float(x) for x in grid_cfg["size_m"]["value"]]
    nx, ny = [int(x) for x in grid_cfg["resolution"]["value"]]
    grid_x = np.linspace(-sx / 2.0, sx / 2.0, nx, dtype=np.float64)
    grid_y = np.linspace(-sy / 2.0, sy / 2.0, ny, dtype=np.float64)

    t0 = time.perf_counter()
    failed_steps = 0
    min_tet_j = float("inf")
    min_poly_gap = float("inf")
    max_abs_dA = 0.0
    max_force_z = 0.0
    hold_force_z = 0.0
    foldovers = 0
    X_bot_settled: np.ndarray | None = None
    delta_settled: np.ndarray | None = None
    final_pos: np.ndarray | None = None
    delta_final: np.ndarray | None = None
    hole_disp_3d: np.ndarray | None = None
    film_max_dz_mm = 0.0
    film_max_dxy_mm = 0.0

    for step in range(1, total_steps + 1):
        world.advance()
        world.retrieve()
        stats = eng.frame_stats()
        st = eng.status()
        eng_err = bool(st.has_error()) if hasattr(st, "has_error") else False
        cur_pos = uipc.view(gslot.geometry().positions()).reshape(-1, 3).copy()
        T_act = uipc.view(islot.geometry().transforms())[0].copy()

        pv_cur = (np.hstack([pv, np.ones((len(pv), 1))]) @ T_act.T)[:, :3]
        pc_cur = (T_act @ np.array([pc[0], pc[1], pc[2], 1.0]))[:3]
        min_poly_gap = min(min_poly_gap, point_to_convex_trimesh_signed_gap(cur_pos[top_idx], pv_cur, pf, pc_cur))
        min_tet_j = min(min_tet_j, evaluate_multimaterial_snh(cur_pos, gt, rest_data, tet_mu_s, tet_lam_s)["min_J"])

        has_nan = bool(np.isnan(cur_pos).any() or np.isnan(T_act).any())
        conv = bool(stats.get("converged", True))
        hit_n = bool(stats.get("hit_newton_limit", False))
        hit_ls = bool(stats.get("hit_line_search_limit", False))
        if (not world.is_valid()) or has_nan or (not conv) or hit_n or hit_ls or eng_err:
            failed_steps += 1

        if step == n_settle:
            X_bot_settled = cur_pos[hole_bot]
            delta_settled = rasterize_eulerian_grid(cur_pos, top_tris, grid_x, grid_y)["delta_grid_m"]

        if step > n_settle and X_bot_settled is not None:
            Xb = cur_pos[hole_bot]
            hm = compute_hole_metrics(X_bot_settled, Xb)
            max_abs_dA = max(max_abs_dA, hm["max_abs_dA_rel"])
            cf = extract_contact_forces(world, dt_s, (gel_off, gel_off + gel_n), (ind_off, ind_off + ind_n))
            fz = float(cf["ind_force_total_N"][2])
            max_force_z = max(max_force_z, fz)
            if step == total_steps:
                hold_force_z = fz
                assert delta_settled is not None
                rast = rasterize_eulerian_grid(cur_pos, top_tris, grid_x, grid_y)
                foldovers = int(rast["foldover_count"])
                delta_final = rast["delta_grid_m"] - delta_settled
                dc = Xb.mean(axis=1) - X_bot_settled.mean(axis=1)
                hole_disp_3d = dc
                film_max_dz_mm = float(np.max(np.abs(dc[:, 2])) * 1e3)
                film_max_dxy_mm = float(np.max(np.hypot(dc[:, 0], dc[:, 1])) * 1e3)
                final_pos = cur_pos

    wall_s = time.perf_counter() - t0
    assert final_pos is not None and delta_final is not None and hole_disp_3d is not None
    summary = {
        "case_id": case_id,
        "mesh_level": mesh_level,
        "mesh_verts": int(gv.shape[0]),
        "mesh_tets": int(gt.shape[0]),
        "E_film_mpa": float(E_film_pa / 1e6),
        "nu_film": nu_film,
        "hold_force_z_N": hold_force_z,
        "max_force_z_N": max_force_z,
        "film_max_dz_mm": film_max_dz_mm,
        "film_max_dxy_mm": film_max_dxy_mm,
        "max_abs_dA_pct": float(max_abs_dA * 100.0),
        "min_tet_J": float(min_tet_j),
        "min_poly_gap_m": float(min_poly_gap),
        "foldover_count": foldovers,
        "failed_steps": failed_steps,
        "wall_s": round(wall_s, 2),
    }
    print(
        f"[s310] {case_id} ({mesh_level}, E={E_film_pa/1e6:.0f}MPa): wall={wall_s:.1f}s "
        f"Fz={hold_force_z:.3f}N film_dz={film_max_dz_mm:.3f}mm film_dxy={film_max_dxy_mm:.4f}mm "
        f"max|dA|={max_abs_dA*100:.2f}% minJ={min_tet_j:.3f} fold={foldovers} fail={failed_steps}",
        flush=True,
    )
    return {"summary": summary, "delta_grid_m": delta_final, "hole_disp_3d_m": hole_disp_3d}


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--runs-dir", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()

    twin_root = Path(__file__).resolve().parents[2]
    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    gel_cfg = cfg["gel_block"]
    film_cfg = cfg["paper_film"]
    expected_ver = str(gel_cfg["snh_compat_pyuipc_version"]["value"])
    e_nom = float(film_cfg["youngs_modulus_pa"]["value"])
    nu_film = float(film_cfg["poisson_ratio"]["value"])
    rho_film = float(film_cfg["density_kg_m3"]["value"])

    constitutive = run_1tet_snh_check(e_nom, nu_film, rho_film, expected_ver)
    print(f"[s310] Constitutive SNH E={e_nom/1e6:.1f}MPa nu={nu_film:.2f}: rel_err={constitutive['E_rel_err']:.3e} nu_abs={constitutive['nu_abs_err']:.3e} pass={constitutive['passed']}", flush=True)

    mesh_med = _load_or_build_mesh(cfg, twin_root, "medium")
    mesh_fine = _load_or_build_mesh(cfg, twin_root, "fine")

    args.runs_dir.mkdir(parents=True, exist_ok=True)
    c_5 = run_c1_case("C1_soft_5MPa_med", "medium", mesh_med, cfg, 5.0e6, nu_film, args.runs_dir)
    c_15 = run_c1_case("C1_soft_15MPa_med", "medium", mesh_med, cfg, e_nom, nu_film, args.runs_dir)
    c_30 = run_c1_case("C1_soft_30MPa_med", "medium", mesh_med, cfg, 30.0e6, nu_film, args.runs_dir)
    c_15_fine = run_c1_case("C1_soft_15MPa_fine", "fine", mesh_fine, cfg, e_nom, nu_film, args.runs_dir)

    f_med = c_15["summary"]["hold_force_z_N"]
    f_fine = c_15_fine["summary"]["hold_force_z_N"]
    force_rel_diff_pct = float(abs(f_med - f_fine) / max(abs(f_fine), 1e-12) * 100.0)
    dg_med, dg_fine = c_15["delta_grid_m"], c_15_fine["delta_grid_m"]
    delta_grid_nrmse_pct = float(np.sqrt(np.mean((dg_med - dg_fine) ** 2)) / max(float(np.max(dg_fine)), 1e-12) * 100.0)
    hd_med, hd_fine = c_15["hole_disp_3d_m"], c_15_fine["hole_disp_3d_m"]
    hole_disp_rms_rel_pct = float(
        np.sqrt(np.mean(np.sum((hd_med - hd_fine) ** 2, axis=1)))
        / max(float(np.max(np.linalg.norm(hd_fine, axis=1))), 1e-12)
        * 100.0
    )
    dA_abs_diff_pp = float(abs(c_15["summary"]["max_abs_dA_pct"] - c_15_fine["summary"]["max_abs_dA_pct"]))

    conv = {
        "force_med_N": f_med,
        "force_fine_N": f_fine,
        "force_rel_diff_pct": force_rel_diff_pct,
        "delta_grid_nrmse_pct": delta_grid_nrmse_pct,
        "hole_disp_rms_rel_pct": hole_disp_rms_rel_pct,
        "dA_abs_diff_pp": dA_abs_diff_pp,
    }
    cases = [c_5["summary"], c_15["summary"], c_30["summary"], c_15_fine["summary"]]
    all_healthy = all(
        c["failed_steps"] == 0 and c["min_tet_J"] > 0.0 and c["min_poly_gap_m"] > 0.0 and c["foldover_count"] == 0
        for c in cases
    )
    kinematics_converged = bool(delta_grid_nrmse_pct <= 5.0 and hole_disp_rms_rel_pct <= 10.0 and dA_abs_diff_pp <= 0.50)
    force_converged_5pct = bool(force_rel_diff_pct <= 5.0)
    passed = bool(constitutive["passed"] and all_healthy and kinematics_converged)
    payload = {
        "constitutive_check": constitutive,
        "sweep_cases": cases,
        "mesh_convergence_15MPa": conv,
        "all_healthy": all_healthy,
        "kinematics_converged": kinematics_converged,
        "strict_force_5pct_passed": force_converged_5pct,
        "passed": passed,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps({"passed": passed, "mesh_convergence_15MPa": conv}, indent=2))
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
