"""Shared M3 utilities: reuses M2 coupled gel-film mechanics and M1.5 feature extraction, plus Lagrangian grid mapping."""

from __future__ import annotations

import math
import sys
from pathlib import Path
from typing import Any

import numpy as np

M15_DIR = Path(__file__).resolve().parents[1] / "m1_5"
M2_DIR = Path(__file__).resolve().parents[1] / "m2"
sys.path.insert(0, str(M15_DIR))
sys.path.insert(0, str(M2_DIR))

from m15_common import (  # noqa: E402
    build_indenter_meshes,
    evaluate_snh_state,
    extract_aperture_features,
    extract_contact_forces,
    make_option_a_scene_config,
    point_to_convex_trimesh_signed_gap,
    precompute_tet_rest,
    rasterize_eulerian_grid,
    rotation_matrix_axis_angle,
    snh_moduli_for_target_versioned,
)
from m2_common import (  # noqa: E402
    REGION_FILM,
    REGION_GEL,
    apply_gel_film_constitution,
    build_gel_film_mesh,
    compute_hole_metrics,
    evaluate_multimaterial_snh,
)

__all__ = [
    "REGION_FILM",
    "REGION_GEL",
    "apply_gel_film_constitution",
    "build_gel_film_mesh",
    "build_indenter_meshes",
    "compute_hole_metrics",
    "eval_top_grid_displacement",
    "evaluate_multimaterial_snh",
    "evaluate_snh_state",
    "extract_aperture_features",
    "extract_contact_forces",
    "load_m3_medium_mesh",
    "make_option_a_scene_config",
    "point_to_convex_trimesh_signed_gap",
    "precompute_tet_rest",
    "precompute_top_grid_barycentric",
    "rasterize_eulerian_grid",
    "rotation_matrix_axis_angle",
    "snh_moduli_for_target_versioned",
]


def load_m3_medium_mesh(cfg: dict[str, Any], twin_root: Path) -> dict[str, Any]:
    """Load verified M2 medium mesh ONLY if config matches M2 exact geometry/discretization, else rebuild."""
    gel_cfg = cfg["gel_block"]
    film_cfg = cfg["paper_film"]
    size_m = tuple(float(x) for x in gel_cfg["size_m"]["value"])
    plane_z_m = float(film_cfg["plane_z_m"]["value"])
    thickness_m = float(film_cfg["thickness_m"]["value"])
    grid_count = tuple(int(x) for x in film_cfg["grid_count"]["value"])
    pitch_m = float(film_cfg["pitch_m"]["value"])
    diam_m = float(film_cfg["aperture_diameter_m"]["value"])
    mp = film_cfg["mesh_params"]

    matches_m2_baseline = (
        abs(size_m[0] - 0.04) < 1e-9
        and abs(size_m[1] - 0.04) < 1e-9
        and abs(size_m[2] - 0.007) < 1e-9
        and abs(plane_z_m - (-0.002)) < 1e-9
        and abs(thickness_m - 0.00008) < 1e-9
        and grid_count == (16, 16)
        and abs(pitch_m - 0.0021) < 1e-9
        and abs(diam_m - 0.0015) < 1e-9
        and int(mp["N"]) == 12
        and int(mp["n_r"]) == 2
        and int(mp["n_rin"]) == 0
        and int(mp["n_up"]) == 5
        and int(mp["n_film"]) == 1
        and int(mp["n_low"]) == 4
        and int(mp["n_margin"]) == 3
    )
    m2_cached = twin_root / "runs" / "m2" / "meshes" / "mesh_medium.npz"
    if matches_m2_baseline and m2_cached.exists():
        d = np.load(m2_cached)
        return {k: d[k] for k in d.files}
    return build_gel_film_mesh(
        size_m=size_m,
        plane_z_m=plane_z_m,
        thickness_m=thickness_m,
        grid_count=grid_count,
        pitch_m=pitch_m,
        aperture_diameter_m=diam_m,
        mesh_params=mp,
    )


def precompute_top_grid_barycentric(
    verts: np.ndarray,
    top_tris: np.ndarray,
    grid_x: np.ndarray,
    grid_y: np.ndarray,
) -> dict[str, Any]:
    """Compute exact 2D P1 barycentric weights inside rest top_tris (z=0) for every Eulerian grid point."""
    gx, gy = np.meshgrid(grid_x, grid_y, indexing="ij")
    pts = np.column_stack([gx.ravel(), gy.ravel()])  # (G, 2)
    n_g = len(pts)

    tri_xy = verts[top_tris, :2]  # (T, 3, 2)
    ax, ay = tri_xy[:, 0, 0], tri_xy[:, 0, 1]
    bx, by = tri_xy[:, 1, 0], tri_xy[:, 1, 1]
    cx, cy = tri_xy[:, 2, 0], tri_xy[:, 2, 1]
    area2 = (bx - ax) * (cy - ay) - (by - ay) * (cx - ax)

    tx_min = np.minimum(np.minimum(ax, bx), cx) - 1e-11
    tx_max = np.maximum(np.maximum(ax, bx), cx) + 1e-11
    ty_min = np.minimum(np.minimum(ay, by), cy) - 1e-11
    ty_max = np.maximum(np.maximum(ay, by), cy) + 1e-11

    tri_ids = np.full(n_g, -1, dtype=np.int32)
    bary = np.zeros((n_g, 3), dtype=np.float64)

    for g in range(n_g):
        px, py = float(pts[g, 0]), float(pts[g, 1])
        cands = np.where((px >= tx_min) & (px <= tx_max) & (py >= ty_min) & (py <= ty_max))[0]
        best_min = -1e9
        best_t = -1
        best_w = None
        for t in cands:
            a2 = float(area2[t])
            if abs(a2) <= 1e-18:
                continue
            w0 = ((bx[t] - px) * (cy[t] - py) - (by[t] - py) * (cx[t] - px)) / a2
            w1 = ((cx[t] - px) * (ay[t] - py) - (cy[t] - py) * (ax[t] - px)) / a2
            w2 = 1.0 - w0 - w1
            mw = min(w0, w1, w2)
            if mw > best_min:
                best_min = mw
                best_t = int(t)
                best_w = (w0, w1, w2)
        if best_t < 0 or best_min < -1e-9 or best_w is None:
            raise RuntimeError(f"Top grid point ({px}, {py}) not covered by top_tris (best_min={best_min})")
        tri_ids[g] = best_t
        bary[g] = np.asarray(best_w, dtype=np.float64)

    reconstructed = np.sum(tri_xy[tri_ids] * bary[:, :, None], axis=1)
    max_rest_err_m = float(np.max(np.linalg.norm(reconstructed - pts, axis=1)))
    return {
        "tri_ids": tri_ids,
        "bary": bary,
        "grid_shape": (len(grid_x), len(grid_y)),
        "max_rest_err_m": max_rest_err_m,
    }


def eval_top_grid_displacement(
    cur_pos: np.ndarray,
    settled_pos: np.ndarray,
    top_tris: np.ndarray,
    tri_ids: np.ndarray,
    bary: np.ndarray,
    grid_shape: tuple[int, int],
) -> np.ndarray:
    """Evaluate Lagrangian 3D surface displacement u = cur_pos - settled_pos at rest grid nodes -> (nx, ny, 3)."""
    u_vert = cur_pos - settled_pos
    u_pts = np.sum(u_vert[top_tris[tri_ids]] * bary[:, :, None], axis=1)
    return u_pts.reshape(grid_shape[0], grid_shape[1], 3)
