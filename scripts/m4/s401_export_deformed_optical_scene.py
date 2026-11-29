"""Stage s401: Export synchronized rest & deformed coupled soft-film optical scene NPZ from pyuipc."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import uipc  # type: ignore
import yaml
from uipc import constitution as C  # type: ignore
from uipc import geometry as G  # type: ignore

M3_DIR = Path(__file__).resolve().parents[1] / "m3"
sys.path.insert(0, str(M3_DIR))
from m3_common import (  # noqa: E402
    REGION_FILM,
    apply_gel_film_constitution,
    build_indenter_meshes,
    evaluate_multimaterial_snh,
    extract_contact_forces,
    load_m3_medium_mesh,
    make_option_a_scene_config,
    point_to_convex_trimesh_signed_gap,
    precompute_tet_rest,
    rasterize_eulerian_grid,
    snh_moduli_for_target_versioned,
)


def extract_film_boundary_tris(verts: np.ndarray, tets: np.ndarray, tet_region: np.ndarray) -> np.ndarray:
    """Extract all boundary triangles enclosing REGION_FILM tetrahedra, oriented outward from the film."""
    film_tets = tets[tet_region == REGION_FILM]
    # All 4 faces per tet + the opposite 4th vertex index for outward normal orientation
    f_specs = [
        (1, 2, 3, 0),
        (0, 3, 2, 1),
        (0, 1, 3, 2),
        (0, 2, 1, 3),
    ]
    face_map: dict[tuple[int, int, int], tuple[int, int, int, int]] = {}
    counts: dict[tuple[int, int, int], int] = {}
    for tet in film_tets:
        for i0, i1, i2, iopp in f_specs:
            a, b, c, d = int(tet[i0]), int(tet[i1]), int(tet[i2]), int(tet[iopp])
            key = tuple(sorted((a, b, c)))
            counts[key] = counts.get(key, 0) + 1
            if counts[key] == 1:
                face_map[key] = (a, b, c, d)

    out_tris = []
    for key, cnt in counts.items():
        if cnt == 1:
            a, b, c, d = face_map[key]
            pa, pb, pc, pd = verts[a], verts[b], verts[c], verts[d]
            n = np.cross(pb - pa, pc - pa)
            if float(np.dot(n, pa - pd)) < 0.0:
                out_tris.append([a, c, b])
            else:
                out_tris.append([a, b, c])
    return np.asarray(out_tris, dtype=np.int32)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--m4-config", required=True, type=Path)
    parser.add_argument("--out-npz", required=True, type=Path)
    parser.add_argument("--out-json", required=True, type=Path)
    parser.add_argument("--work-dir", required=True, type=Path)
    args = parser.parse_args()

    twin_root = Path(__file__).resolve().parents[2]
    workspace = twin_root.parent
    m4_cfg = yaml.safe_load(args.m4_config.read_text(encoding="utf-8"))
    ref_cfg_path = workspace / str(m4_cfg["reference_physics_case"]["config_file"]["value"])
    traj_id = str(m4_cfg["reference_physics_case"]["trajectory_id"]["value"])
    cfg = yaml.safe_load(ref_cfg_path.read_text(encoding="utf-8"))

    traj_cfg = None
    for sp in ("train", "test"):
        for t in cfg["trajectories"][sp]:
            if t["id"] == traj_id:
                traj_cfg = t
                break
    if traj_cfg is None:
        raise ValueError(f"Reference trajectory {traj_id} not found in {ref_cfg_path}")

    mesh = load_m3_medium_mesh(cfg, twin_root)
    gel_cfg = cfg["gel_block"]
    film_cfg = cfg["paper_film"]
    sol_cfg = cfg["physics_solver"]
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
    gap0 = float(sol_cfg["initial_gap_m"]["value"])
    dt_s = float(sol_cfg["dt_s"]["value"])

    gv, gt = mesh["verts"], mesh["tets"]
    tet_reg = mesh["tet_region"]
    top_tris = mesh["top_tris"].astype(np.int32)
    film_tris = extract_film_boundary_tris(gv, gt, tet_reg)
    fixed_mask = mesh["fixed_mask"]
    top_idx = np.where(mesh["top_vert_mask"])[0]
    hole_bot = mesh["hole_nodes_bot"].astype(np.int32)
    hole_top = mesh["hole_nodes_top"].astype(np.int32)
    hole_rc = np.array([[i, j] for i in range(16) for j in range(16)], dtype=np.int32)

    rest_data = precompute_tet_rest(gv, gt, rho_gel)
    tet_mu_s = np.where(tet_reg == 1, mod_film["mu_s"], mod_gel["mu_s"])
    tet_lam_s = np.where(tet_reg == 1, mod_film["lam_s"], mod_gel["lam_s"])

    tet = G.tetmesh(gv, gt)
    G.label_surface(tet)
    apply_gel_film_constitution(tet, tet_reg, mod_gel, mod_film, rho_gel)
    uipc.view(tet.vertices().find("is_fixed"))[fixed_mask] = 1

    parts = build_indenter_meshes(traj_cfg, gap0)
    iv, it, pc = parts[0]
    ind_mesh = G.trimesh(iv, it.astype(np.int32))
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
    total_steps = n_settle + n_press + n_hold
    depth_m = float(traj_cfg["depth_m"])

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
    uipc_ws = args.work_dir / "uipc_workspace"
    uipc_ws.mkdir(parents=True, exist_ok=True)
    eng = uipc.Engine(str(sol_cfg["backend"]["value"]), str(uipc_ws))
    world = uipc.World(eng)
    world.init(scene)

    gel_off = int(uipc.view(gslot.geometry().meta().find("global_vertex_offset"))[0])
    gel_n = int(gslot.geometry().vertices().size())
    ind_off = int(uipc.view(islot.geometry().meta().find("global_vertex_offset"))[0])
    ind_n = int(islot.geometry().vertices().size())

    gx = np.linspace(-0.016, 0.016, 33, dtype=np.float64)
    gy = np.linspace(-0.016, 0.016, 33, dtype=np.float64)

    t0 = time.perf_counter()
    pos_rest: np.ndarray | None = None
    pos_def: np.ndarray | None = None
    T_def: np.ndarray | None = None
    failed = 0
    min_j = float("inf")
    min_gap = float("inf")
    foldovers = 0
    max_fz = 0.0

    for step in range(1, total_steps + 1):
        world.advance()
        world.retrieve()
        stats = eng.frame_stats()
        st = eng.status()
        eng_err = bool(st.has_error()) if hasattr(st, "has_error") else False
        cur_pos = uipc.view(gslot.geometry().positions()).reshape(-1, 3).copy()
        T_act = uipc.view(islot.geometry().transforms())[0].copy()

        pv_cur = (np.hstack([iv, np.ones((len(iv), 1))]) @ T_act.T)[:, :3]
        pc_cur = (T_act @ np.array([pc[0], pc[1], pc[2], 1.0]))[:3]
        min_gap = min(min_gap, point_to_convex_trimesh_signed_gap(cur_pos[top_idx], pv_cur, it, pc_cur))
        min_j = min(min_j, evaluate_multimaterial_snh(cur_pos, gt, rest_data, tet_mu_s, tet_lam_s)["min_J"])

        has_nan = bool(np.isnan(cur_pos).any() or np.isnan(T_act).any())
        if (not world.is_valid()) or has_nan or (not stats.get("converged", True)) or eng_err:
            failed += 1

        if step == n_settle:
            pos_rest = cur_pos.copy()
        if step == total_steps:
            pos_def = cur_pos.copy()
            T_def = T_act.copy()
            rast = rasterize_eulerian_grid(cur_pos, top_tris, gx, gy)
            foldovers = int(rast["foldover_count"])
            cf = extract_contact_forces(world, dt_s, (gel_off, gel_off + gel_n), (ind_off, ind_off + ind_n))
            max_fz = float(cf["ind_force_total_N"][2])

    wall_s = time.perf_counter() - t0
    assert pos_rest is not None and pos_def is not None and T_def is not None
    ind_verts_def = (np.hstack([iv, np.ones((len(iv), 1))]) @ T_def.T)[:, :3]
    ind_verts_rest_out = iv.copy()
    ind_verts_rest_out[:, 2] += 0.015  # Out of scene for clean non-contact reference

    args.out_npz.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        args.out_npz,
        verts_rest=pos_rest,
        verts_def=pos_def,
        gel_top_tris=top_tris,
        film_tris=film_tris,
        hole_nodes_bot=hole_bot,
        hole_nodes_top=hole_top,
        hole_rc=hole_rc,
        indenter_tris=it.astype(np.int32),
        indenter_verts_rest=ind_verts_rest_out,
        indenter_verts_def=ind_verts_def,
        T_ind_def=T_def,
        ind_center_rest_contact=pc,
    )

    healthy = failed == 0 and min_j > 0.0 and min_gap > 0.0 and foldovers == 0
    summary = {
        "trajectory_id": traj_id,
        "film_E_mpa": float(film_cfg["youngs_modulus_pa"]["value"]) / 1e6,
        "gel_verts": int(gv.shape[0]),
        "gel_top_tris": int(top_tris.shape[0]),
        "film_boundary_tris": int(film_tris.shape[0]),
        "indenter_tris": int(it.shape[0]),
        "failed_steps": failed,
        "min_tet_J": float(min_j),
        "min_poly_gap_m": float(min_gap),
        "foldover_count": foldovers,
        "final_force_z_N": max_fz,
        "wall_s": round(wall_s, 2),
        "npz_path": str(args.out_npz),
        "healthy": healthy,
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)
    return 0 if healthy else 1


if __name__ == "__main__":
    raise SystemExit(main())
