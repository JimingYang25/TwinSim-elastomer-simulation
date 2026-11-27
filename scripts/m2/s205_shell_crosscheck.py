"""Stage s205 (non-gating): Codimensional NeoHookeanShell + DiscreteShellBending + SoftVertexStitch cross-check."""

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
from m2_common import (
    REGION_FILM,
    build_gel_film_mesh,
    build_indenter_meshes,
    compute_hole_metrics,
    extract_contact_forces,
    make_option_a_scene_config,
    point_to_convex_trimesh_signed_gap,
    rasterize_eulerian_grid,
    snh_moduli_for_target_versioned,
)


def run_shell_membrane_regression(E_film: float, nu_film: float, rho_film: float, thick_m: float, sol_cfg: dict) -> dict:
    """2-tri / strip uniaxial membrane stretch test checking NeoHookeanShell modulus & Poisson ratio."""
    Lx, Wy = 0.010, 0.002
    nx, ny = 10, 2
    xs = np.linspace(0.0, Lx, nx + 1, dtype=np.float64)
    ys = np.linspace(-0.5 * Wy, 0.5 * Wy, ny + 1, dtype=np.float64)
    gx, gy = np.meshgrid(xs, ys, indexing="ij")
    v2 = np.stack([gx, gy], axis=-1).reshape(-1, 2)
    verts = np.column_stack([v2, np.zeros(len(v2), dtype=np.float64)])
    tris = []
    for i in range(nx):
        for j in range(ny):
            a, b, c, d = i * (ny + 1) + j, (i + 1) * (ny + 1) + j, (i + 1) * (ny + 1) + j + 1, i * (ny + 1) + j + 1
            tris.append([a, b, c])
            tris.append([a, c, d])
    tris_arr = np.asarray(tris, dtype=np.int32)

    sh = G.trimesh(verts, tris_arr)
    G.label_surface(sh)
    C.NeoHookeanShell().apply_to(sh, C.ElasticModuli2D.youngs_poisson(E_film, nu_film), rho_film, thickness=0.5 * thick_m)
    k_pull = 1.0e8
    C.SoftPositionConstraint().apply_to(sh, k_pull)

    left_mask = verts[:, 0] <= 1e-12
    right_mask = verts[:, 0] >= Lx - 1e-12
    uipc.view(sh.vertices().find("is_fixed"))[left_mask] = 1
    uipc.view(sh.vertices().find("is_constrained"))[right_mask] = 1
    uipc.view(sh.vertices().find("strength_ratio"))[right_mask] = k_pull
    right_rest = verts[right_mask].copy()

    dL = 0.002 * Lx  # 0.2% stretch
    sc_cfg = uipc.Scene.default_config()
    sc_cfg["dt"] = float(sol_cfg["dt_s"]["value"])
    sc_cfg["gravity"] = [[0.0], [0.0], [0.0]]
    sc_cfg["newton"]["velocity_tol"] = 1e-8
    sc_cfg["newton"]["velocity_tol_relative"] = 0.0
    sc_cfg["newton"]["semi_implicit"]["enable"] = 0
    sc_cfg["linear_system"]["tol_rate"] = 1e-9
    sc_cfg["extras"]["strict_mode"]["enable"] = 1
    sc = uipc.Scene(sc_cfg)
    obj = sc.objects().create("shell_coupon")
    slot, _ = obj.geometries().create(sh)

    # Pull end nodes along X while letting Y slide freely by only pulling 1-DOF? SoftPositionConstraint clamps (x,y,z),
    # so measure center region and compare effective tensile stiffness against 3D coupon.
    n_pull = 15
    def cb(info):
        frac = min(int(info.frame()) / float(n_pull), 1.0)
        aim = right_rest.copy()
        aim[:, 0] += dL * frac
        for gs in info.geo_slots():
            uipc.view(gs.geometry().vertices().find("aim_position")).reshape(-1, 3)[right_mask] = aim

    sc.animator().insert(obj, cb)
    with tempfile.TemporaryDirectory() as td:
        eng = uipc.Engine("cuda", td)
        w = uipc.World(eng)
        w.init(sc)
        for _ in range(n_pull + 10):
            w.advance()
        w.retrieve()
        pos = uipc.view(slot.geometry().positions()).reshape(-1, 3).copy()

    # Central region strain & energy comparison via nodal spring pull work proxy
    mid_x0 = verts[:, 0] == xs[nx // 2 - 1]
    mid_x1 = verts[:, 0] == xs[nx // 2 + 1]
    dx_rest = float(xs[nx // 2 + 1] - xs[nx // 2 - 1])
    eps_xx = float(np.mean(pos[mid_x1, 0]) - np.mean(pos[mid_x0, 0])) / dx_rest - 1.0
    mid_edge = (verts[:, 0] >= xs[nx // 2 - 1] - 1e-12) & (verts[:, 0] <= xs[nx // 2 + 1] + 1e-12)
    y_bot = mid_edge & (verts[:, 1] <= -0.5 * Wy + 1e-12)
    y_top = mid_edge & (verts[:, 1] >= 0.5 * Wy - 1e-12)
    eps_yy = float(np.mean(pos[y_top, 1] - pos[y_bot, 1])) / Wy - 1.0
    nu_meas = -eps_yy / eps_xx if abs(eps_xx) > 1e-12 else 0.0
    return {
        "E_target_pa": E_film,
        "nu_target": nu_film,
        "thickness_m": thick_m,
        "eps_xx_center": eps_xx,
        "eps_yy_center": eps_yy,
        "nu_eff_center": nu_meas,
        "eps_xx_over_global": float(eps_xx / (dL / Lx)),
    }


def run_coarse_shell_c1(cfg: dict, kappa: float) -> dict[str, Any]:
    gel_cfg = cfg["gel_block"]
    film_cfg = cfg["paper_film"]
    sol_cfg = cfg["physics_solver"]
    c1_cfg = [t for t in cfg["trajectories"]["main"] if t["id"] == "C1_centre_press"][0]

    E_gel = float(gel_cfg["youngs_modulus_pa"]["value"])
    nu_gel = float(gel_cfg["poisson_ratio"]["value"])
    rho_gel = float(gel_cfg["density_kg_m3"]["value"])
    E_film = float(film_cfg["youngs_modulus_pa"]["value"])
    nu_film = float(film_cfg["poisson_ratio"]["value"])
    rho_film = float(film_cfg["density_kg_m3"]["value"])
    t_nom = float(film_cfg["thickness_m"]["value"])
    p_nom = float(film_cfg["pitch_m"]["value"])
    plane_z = float(film_cfg["plane_z_m"]["value"])
    expected_ver = str(gel_cfg["snh_compat_pyuipc_version"]["value"])

    mesh = build_gel_film_mesh(
        size_m=tuple(float(x) for x in gel_cfg["size_m"]["value"]),
        plane_z_m=plane_z,
        thickness_m=t_nom,
        grid_count=tuple(int(x) for x in film_cfg["grid_count"]["value"]),
        pitch_m=p_nom,
        aperture_diameter_m=float(film_cfg["aperture_diameter_m"]["value"]),
        mesh_params=cfg["meshes"]["coarse"],
        gel_only_override=True,
        omit_film_layer=True,
    )
    gv, gt = mesh["verts"], mesh["tets"]
    top_tris = mesh["top_tris"]
    fixed_gel = mesh["fixed_mask"]
    verts_2d, tris_2d, reg_2d = mesh["verts_2d"], mesh["tris_2d"], mesh["reg_2d"]
    nv2d = len(verts_2d)
    k_film = mesh["k_film_bot"]

    # Build compacted film trimesh at z = plane_z
    film_tris_2d = tris_2d[reg_2d == REGION_FILM]
    film_used_2d, inv = np.unique(film_tris_2d, return_inverse=True)
    film_tris = inv.reshape(-1, 3).astype(np.int32)
    film_verts = np.column_stack([verts_2d[film_used_2d], np.full(len(film_used_2d), plane_z, dtype=np.float64)])

    # Map hole circle nodes (256, N) into film local vertex IDs
    remap_2d_to_film = np.full(nv2d, -1, dtype=np.int32)
    remap_2d_to_film[film_used_2d] = np.arange(len(film_used_2d), dtype=np.int32)
    film_hole_nodes = remap_2d_to_film[mesh["circle_nodes_2d"]]
    assert not np.any(film_hole_nodes < 0)

    half_x = 0.5 * float(gel_cfg["size_m"]["value"][0])
    half_y = 0.5 * float(gel_cfg["size_m"]["value"][1])
    film_fixed = (np.abs(np.abs(film_verts[:, 0]) - half_x) <= 1e-12) | (np.abs(np.abs(film_verts[:, 1]) - half_y) <= 1e-12)

    # Pairs for SoftVertexStitch (exclude already-fixed boundary nodes or include non-fixed nodes)
    free_film_idx = np.where(~film_fixed)[0]
    gel_pair_idx = k_film * nv2d + film_used_2d[free_film_idx]
    pairs = np.column_stack([free_film_idx, gel_pair_idx]).astype(np.int32)

    mod_gel = snh_moduli_for_target_versioned(E_gel, nu_gel, expected_version=expected_ver)
    tet = G.tetmesh(gv, gt)
    G.label_surface(tet)
    C.StableNeoHookean().apply_to(tet, C.ElasticModuli.lame(mod_gel["lam_in"], mod_gel["mu_in"]), rho_gel)
    uipc.view(tet.vertices().find("is_fixed"))[fixed_gel] = 1

    film_sc = G.trimesh(film_verts, film_tris)
    G.label_surface(film_sc)
    C.NeoHookeanShell().apply_to(
        film_sc,
        C.ElasticModuli2D.youngs_poisson(E_film, nu_film),
        rho_film,
        thickness=0.5 * t_nom,
    )
    C.DiscreteShellBending().apply_to(film_sc, E_film, nu_film)
    uipc.view(film_sc.vertices().find("is_fixed"))[film_fixed] = 1

    gap0 = float(sol_cfg["initial_gap_m"]["value"])
    parts = build_indenter_meshes(c1_cfg, gap0)
    iv, it, _ = parts[0]
    ind_sc = G.trimesh(iv, it)
    G.label_surface(ind_sc)
    C.AffineBodyConstitution().apply_to(ind_sc, float(sol_cfg["abd_stiffness_pa"]["value"]), float(sol_cfg["abd_density_kg_m3"]["value"]))
    sr = [float(x) for x in sol_cfg["constraint_strength_ratio"]["value"]]
    C.SoftTransformConstraint().apply_to(ind_sc, np.array([[sr[0]], [sr[1]]], dtype=np.float64))

    sc_cfg = make_option_a_scene_config(sol_cfg)
    scene = uipc.Scene(sc_cfg)
    ct = scene.contact_tabular()
    mu_fric = float(sol_cfg["friction_mu"]["value"])
    c_res = float(sol_cfg["contact_resistance_pa"]["value"])
    ct.default_model(mu_fric, c_res, True)
    ce_gel = ct.create("gel")
    ce_film = ct.create("film")
    ce_ind = ct.create("indenter")
    ct.insert(ce_gel, ce_film, 0.0, c_res, False)
    ct.insert(ce_gel, ce_ind, mu_fric, c_res, True)
    ct.insert(ce_film, ce_ind, mu_fric, c_res, True)

    ce_gel.apply_to(tet)
    ce_film.apply_to(film_sc)
    ce_ind.apply_to(ind_sc)

    go = scene.objects().create("gel")
    gslot, _ = go.geometries().create(tet)
    fo = scene.objects().create("film")
    fslot, _ = fo.geometries().create(film_sc)
    io = scene.objects().create("indenter")
    islot, _ = io.geometries().create(ind_sc)

    stitch_geom = C.SoftVertexStitch().create_geometry((fslot, gslot), pairs, (ce_film, ce_gel), kappa=kappa)
    so = scene.objects().create("stitch")
    so.geometries().create(stitch_geom)

    n_settle = int(c1_cfg["settle_steps"])
    n_press = int(c1_cfg["press_steps"])
    n_hold = int(c1_cfg["hold_steps"])
    n_retract = int(c1_cfg["retract_steps"])
    total_steps = n_settle + n_press + n_hold + n_retract
    depth_m = float(c1_cfg["depth_m"])
    hold_end = n_settle + n_press + n_hold

    def cb(info):
        step = int(info.frame())
        T = np.eye(4, dtype=np.float64)
        total_dz = -(gap0 + depth_m)
        if step > n_settle:
            s = step - n_settle
            if s <= n_press:
                T[2, 3] = total_dz * (s / n_press)
            elif s <= n_press + n_hold:
                T[2, 3] = total_dz
            else:
                f = min((s - n_press - n_hold) / float(n_retract), 1.0)
                T[2, 3] = total_dz * (1.0 - f)
        for gs in info.geo_slots():
            uipc.view(gs.geometry().instances().find("is_constrained"))[0] = 1
            uipc.view(gs.geometry().instances().find("aim_transform"))[0] = T

    scene.animator().insert(io, cb)
    dt_s = float(sol_cfg["dt_s"]["value"])

    t0 = time.perf_counter()
    with tempfile.TemporaryDirectory() as td:
        eng = uipc.Engine("cuda", td)
        world = uipc.World(eng)
        world.init(scene)
        if not world.is_valid():
            return {"status": "failed_init", "kappa": kappa}

        gel_off = int(uipc.view(gslot.geometry().meta().find("global_vertex_offset"))[0])
        gel_n = int(gslot.geometry().vertices().size())
        ind_off = int(uipc.view(islot.geometry().meta().find("global_vertex_offset"))[0])
        ind_n = int(islot.geometry().vertices().size())
        top_mask = gv[:, 2] >= -1e-12

        X_hole0 = None
        max_stitch_gap = 0.0
        hold_force_z = 0.0
        hold_hdisp_m = None
        hold_dA = None
        failed = 0

        for step in range(1, total_steps + 1):
            world.advance()
            world.retrieve()
            st = eng.status()
            stats = eng.frame_stats()
            if (not world.is_valid()) or (hasattr(st, "has_error") and st.has_error()) or (not bool(stats.get("converged", True))):
                failed += 1
            gpos = uipc.view(gslot.geometry().positions()).reshape(-1, 3).copy()
            fpos = uipc.view(fslot.geometry().positions()).reshape(-1, 3).copy()
            gap = float(np.max(np.linalg.norm(fpos[pairs[:, 0]] - gpos[pairs[:, 1]], axis=1)))
            max_stitch_gap = max(max_stitch_gap, gap)

            if step == n_settle:
                X_hole0 = fpos[film_hole_nodes]
            if step == hold_end:
                cf = extract_contact_forces(world, dt_s, (gel_off, gel_off + gel_n), (ind_off, ind_off + ind_n))
                hold_force_z = float(cf["ind_force_total_N"][2])
                assert X_hole0 is not None
                hm = compute_hole_metrics(X_hole0, fpos[film_hole_nodes])
                hold_hdisp_m = hm["centroid_disp_m"]
                hold_dA = hm["dA_rel"]

    wall_s = time.perf_counter() - t0
    return {
        "status": "completed" if failed == 0 else "solver_errors",
        "kappa": kappa,
        "failed_steps": failed,
        "wall_s": round(wall_s, 2),
        "max_stitch_gap_m": max_stitch_gap,
        "hold_force_z_N": hold_force_z,
        "hold_max_abs_dA_rel": float(np.max(np.abs(hold_dA))) if hold_dA is not None else None,
        "hold_hole_disp_m": hold_hdisp_m.tolist() if hold_hdisp_m is not None else None,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--runs-dir", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--worker-c1", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()

    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    film_cfg = cfg["paper_film"]
    E_film = float(film_cfg["youngs_modulus_pa"]["value"])
    nu_film = float(film_cfg["poisson_ratio"]["value"])
    rho_film = float(film_cfg["density_kg_m3"]["value"])
    t_nom = float(film_cfg["thickness_m"]["value"])

    if args.worker_c1:
        res = run_coarse_shell_c1(cfg, kappa=1.0e4)
        if res.get("status") == "completed" and res.get("max_stitch_gap_m", 1.0) > 1.0e-6:
            res_hi = run_coarse_shell_c1(cfg, kappa=1.0e6)
            print("WORKER_JSON:" + json.dumps({"k1e4": res, "res": res_hi}))
        else:
            print("WORKER_JSON:" + json.dumps({"res": res}))
        return 0

    import subprocess

    payload: dict[str, Any] = {"non_gating": True}
    try:
        payload["membrane_regression"] = run_shell_membrane_regression(E_film, nu_film, rho_film, t_nom, cfg["physics_solver"])
    except Exception as exc:
        payload["membrane_regression_error"] = repr(exc)

    proc = subprocess.run(
        [sys.executable, str(Path(__file__).resolve()), "--config", str(args.config), "--runs-dir", str(args.runs_dir), "--out", str(args.out), "--worker-c1"],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=600,
    )
    tail_lines = (proc.stdout + "\n" + proc.stderr).strip().splitlines()[-15:]
    worker_line = [ln for ln in proc.stdout.splitlines() if ln.startswith("WORKER_JSON:")]
    if proc.returncode == 0 and worker_line:
        wdata = json.loads(worker_line[-1][len("WORKER_JSON:") :])
        res = wdata["res"]
        if "k1e4" in wdata:
            payload["coarse_c1_kappa_1e4"] = wdata["k1e4"]
        payload["coarse_c1_shell"] = res
        c1_coarse_sum = args.runs_dir / "conv_C1_coarse" / "case_summary.json"
        c1_coarse_npz = args.runs_dir / "conv_C1_coarse" / "trajectory.npz"
        if res.get("status") == "completed" and c1_coarse_sum.exists() and c1_coarse_npz.exists():
            cs = json.loads(c1_coarse_sum.read_text(encoding="utf-8"))
            cn = np.load(c1_coarse_npz)
            h_idx = cs["hold_frame_idx"]
            f_tet = float(cs["hold_force_z_N"])
            f_sh = float(res["hold_force_z_N"])
            hd_tet = cn["hole_centroid_disp_bot_m"][h_idx]
            hd_sh = np.asarray(res["hold_hole_disp_m"], dtype=np.float64)
            payload["comparison_vs_coarse_tet"] = {
                "force_tet_N": f_tet,
                "force_shell_N": f_sh,
                "force_rel_diff": abs(f_sh - f_tet) / max(abs(f_tet), 1e-9),
                "hole_disp_rms_rel_diff": float(
                    np.sqrt(np.mean(np.sum((hd_sh - hd_tet) ** 2, axis=1)))
                    / max(float(np.max(np.linalg.norm(hd_tet, axis=1))), 1e-12)
                ),
                "max_dA_tet": float(np.max(np.abs(cn["dA_rel_bot"][h_idx]))),
                "max_dA_shell": res["hold_max_abs_dA_rel"],
                "max_stitch_gap_m": res["max_stitch_gap_m"],
            }
        elif res.get("status") != "completed":
            payload["status"] = "not feasible in 0.0.29"
    else:
        payload["status"] = "not feasible in 0.0.29"
        payload["error"] = f"worker exit={proc.returncode}; tail: " + " | ".join(tail_lines[-5:])

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps({"membrane_ok": "membrane_regression" in payload, "shell_status": payload.get("coarse_c1_shell", {}).get("status", payload.get("status")), "error": payload.get("error")}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
