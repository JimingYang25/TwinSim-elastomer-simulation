"""Shared M2 utilities: conforming layered O-grid gel+film mesh, material assignment, hole metrics, and M1.5 reuse."""

from __future__ import annotations

import math
import sys
from pathlib import Path
from typing import Any

import numpy as np
import uipc  # type: ignore
from uipc import constitution as C  # type: ignore
from uipc import geometry as G  # type: ignore

M15_DIR = Path(__file__).resolve().parents[1] / "m1_5"
sys.path.insert(0, str(M15_DIR))
from m15_common import (  # noqa: E402
    _polygon_area_normal_3d,
    build_indenter_meshes,
    evaluate_snh_state,
    extract_contact_forces,
    make_option_a_scene_config,
    point_to_convex_trimesh_signed_gap,
    precompute_tet_rest,
    rasterize_eulerian_grid,
    rotation_matrix_axis_angle,
    snh_moduli_for_target_versioned,
)

REGION_GEL = 0
REGION_FILM = 1

__all__ = [
    "REGION_GEL",
    "REGION_FILM",
    "build_indenter_meshes",
    "evaluate_snh_state",
    "extract_contact_forces",
    "make_option_a_scene_config",
    "point_to_convex_trimesh_signed_gap",
    "precompute_tet_rest",
    "rasterize_eulerian_grid",
    "rotation_matrix_axis_angle",
    "snh_moduli_for_target_versioned",
    "build_gel_film_mesh",
    "apply_gel_film_constitution",
    "compute_mesh_quality",
    "compute_hole_metrics",
    "evaluate_multimaterial_snh",
    "compute_contact_radius_est",
]


def _geometric_margin_pos(start: float, end: float, dx0: float, n_steps: int) -> np.ndarray:
    """Strictly increasing 1D coordinates from start to end with n_steps, matching initial step ~dx0."""
    span = end - start
    if span <= 0.0:
        raise ValueError(f"Invalid margin span {start}..{end}")
    if n_steps <= 1:
        return np.array([start, end], dtype=np.float64)
    lo, hi = 0.25, 10.0
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        s = sum(dx0 * (mid ** k) for k in range(1, n_steps + 1))
        if s < span:
            lo = mid
        else:
            hi = mid
    r = 0.5 * (lo + hi)
    pts = [start]
    for k in range(1, n_steps + 1):
        pts.append(pts[-1] + dx0 * (r ** k))
    pts[-1] = end
    return np.asarray(pts, dtype=np.float64)


def _graded_interval(z_start: float, z_end: float, n_steps: int, growth_from_start: float = 1.0) -> np.ndarray:
    """1D points from z_start to z_end using geometric step ratio growth_from_start."""
    if n_steps <= 1 or abs(growth_from_start - 1.0) < 1e-12:
        return np.linspace(z_start, z_end, n_steps + 1, dtype=np.float64)
    weights = np.array([growth_from_start ** k for k in range(n_steps)], dtype=np.float64)
    cum = np.concatenate([[0.0], np.cumsum(weights) / np.sum(weights)])
    arr = z_start + (z_end - z_start) * cum
    arr[0] = z_start
    arr[-1] = z_end
    return arr


def build_2d_ogrid_mesh(
    size_xy: tuple[float, float],
    grid_count: tuple[int, int],
    pitch_m: float,
    aperture_diameter_m: float,
    N: int,
    n_r: int,
    n_rin: int,
    n_margin: int,
) -> dict[str, Any]:
    """Build conforming 2D quad->tri mesh with O-grid hole cells (FILM/HOLE) and outer FILM margin."""
    if N % 4 != 0:
        raise ValueError(f"N must be divisible by 4, got {N}")
    lx, ly = float(size_xy[0]), float(size_xy[1])
    nx_h, ny_h = int(grid_count[0]), int(grid_count[1])
    if nx_h * pitch_m >= lx - 1e-6 or ny_h * pitch_m >= ly - 1e-6:
        raise ValueError("Hole array does not fit strictly inside sensor footprint.")

    r_ap = 0.5 * float(aperture_diameter_m)
    k_side = N // 4
    h_cell = 0.5 * float(pitch_m)
    if r_ap >= h_cell - 1e-6:
        raise ValueError(f"Aperture radius {r_ap} >= half pitch {h_cell}")
    h_core = 0.4 * r_ap

    def square_perimeter_offsets(half_s: float) -> np.ndarray:
        pts = []
        # Bottom: (-h, -h) -> (+h, -h)
        for k in range(k_side):
            pts.append([-half_s + 2.0 * half_s * k / k_side, -half_s])
        # Right: (+h, -h) -> (+h, +h)
        for k in range(k_side):
            pts.append([half_s, -half_s + 2.0 * half_s * k / k_side])
        # Top: (+h, +h) -> (-h, +h)
        for k in range(k_side):
            pts.append([half_s - 2.0 * half_s * k / k_side, half_s])
        # Left: (-h, +h) -> (-h, -h)
        for k in range(k_side):
            pts.append([-half_s, half_s - 2.0 * half_s * k / k_side])
        return np.asarray(pts, dtype=np.float64)

    s_off = square_perimeter_offsets(h_cell)
    q_off = square_perimeter_offsets(h_core)
    s_norm = np.linalg.norm(s_off, axis=1, keepdims=True)
    c_off = r_ap * (s_off / s_norm)

    # Order indices on circle starting nearest to theta = 0 (+X), proceeding CCW
    angles = np.mod(np.arctan2(c_off[:, 1], c_off[:, 0]), 2.0 * math.pi)
    start_idx = int(np.argmin(np.minimum(angles, 2.0 * math.pi - angles)))
    ccw_order_from_pos_x = np.roll(np.arange(N, dtype=np.int32), -start_idx)

    raw_pts: list[np.ndarray] = []
    raw_tris: list[list[int]] = []
    raw_reg: list[int] = []
    circle_raw_ids = np.empty((nx_h * ny_h, N), dtype=np.int32)
    pt_cursor = 0

    def add_quad(a: int, b: int, c: int, d: int, reg: int) -> None:
        raw_tris.append([a, b, c])
        raw_reg.append(reg)
        raw_tris.append([a, c, d])
        raw_reg.append(reg)

    # 1. Build 16x16 O-grid cells
    h_idx = 0
    for ix in range(nx_h):
        xc = (ix - 0.5 * (nx_h - 1)) * pitch_m
        for iy in range(ny_h):
            yc = (iy - 0.5 * (ny_h - 1)) * pitch_m
            ctr = np.array([xc, yc], dtype=np.float64)

            # Outer ring: m=0 is circle, m=n_r is cell square
            ring_ids = np.empty((n_r + 1, N), dtype=np.int32)
            for m in range(n_r + 1):
                alpha = m / float(n_r)
                layer_pts = ctr[None, :] + (1.0 - alpha) * c_off + alpha * s_off
                raw_pts.append(layer_pts)
                ring_ids[m] = np.arange(pt_cursor, pt_cursor + N, dtype=np.int32)
                pt_cursor += N
            for m in range(n_r):
                for t in range(N):
                    t2 = (t + 1) % N
                    add_quad(
                        int(ring_ids[m, t]),
                        int(ring_ids[m + 1, t]),
                        int(ring_ids[m + 1, t2]),
                        int(ring_ids[m, t2]),
                        REGION_FILM,
                    )

            # Record circle nodes ordered from +X CCW
            circle_raw_ids[h_idx] = ring_ids[0, ccw_order_from_pos_x]

            # Hole interior (HOLE / REGION_GEL): conforming center-vertex radial fan
            raw_pts.append(ctr[None, :])
            center_vid = pt_cursor
            pt_cursor += 1
            c_unit_off = c_off / r_ap  # unit radial vectors along perimeter order 0..N-1

            if n_rin <= 0:
                for t in range(N):
                    t2 = (t + 1) % N
                    raw_tris.append([center_vid, int(ring_ids[0, t]), int(ring_ids[0, t2])])
                    raw_reg.append(REGION_GEL)
            else:
                in_ring_ids = np.empty((n_rin + 1, N), dtype=np.int32)
                for m in range(n_rin):
                    rm = r_ap * (m + 1) / float(n_rin + 1)
                    layer_pts = ctr[None, :] + rm * c_unit_off
                    raw_pts.append(layer_pts)
                    in_ring_ids[m] = np.arange(pt_cursor, pt_cursor + N, dtype=np.int32)
                    pt_cursor += N
                in_ring_ids[n_rin] = ring_ids[0]
                for t in range(N):
                    t2 = (t + 1) % N
                    raw_tris.append([center_vid, int(in_ring_ids[0, t]), int(in_ring_ids[0, t2])])
                    raw_reg.append(REGION_GEL)
                for m in range(n_rin):
                    for t in range(N):
                        t2 = (t + 1) % N
                        add_quad(
                            int(in_ring_ids[m, t]),
                            int(in_ring_ids[m + 1, t]),
                            int(in_ring_ids[m + 1, t2]),
                            int(in_ring_ids[m, t2]),
                            REGION_GEL,
                        )

            h_idx += 1

    # 2. Outer margin (FILM): tensor-product grid outside [-half_arr_x, +half_arr_x] x [-half_arr_y, +half_arr_y]
    half_arr_x = 0.5 * nx_h * pitch_m
    half_arr_y = 0.5 * ny_h * pitch_m
    half_lx, half_ly = 0.5 * lx, 0.5 * ly
    dx_arr = pitch_m / k_side

    x_arr = np.linspace(-half_arr_x, half_arr_x, nx_h * k_side + 1, dtype=np.float64)
    y_arr = np.linspace(-half_arr_y, half_arr_y, ny_h * k_side + 1, dtype=np.float64)
    xr = _geometric_margin_pos(half_arr_x, half_lx, dx_arr, n_margin)
    xl = -xr[::-1]
    xs_m = np.concatenate([xl[:-1], x_arr, xr[1:]])

    yr = _geometric_margin_pos(half_arr_y, half_ly, dx_arr, n_margin)
    yl = -yr[::-1]
    ys_m = np.concatenate([yl[:-1], y_arr, yr[1:]])

    mgx, mgy = np.meshgrid(xs_m, ys_m, indexing="ij")
    m_pts = np.stack([mgx, mgy], axis=-1).reshape(-1, 2)
    raw_pts.append(m_pts)
    nx_m, ny_m = len(xs_m), len(ys_m)
    m_ids = (np.arange(pt_cursor, pt_cursor + nx_m * ny_m, dtype=np.int32)).reshape(nx_m, ny_m)
    pt_cursor += nx_m * ny_m

    for i in range(nx_m - 1):
        xc = 0.5 * (xs_m[i] + xs_m[i + 1])
        for j in range(ny_m - 1):
            yc = 0.5 * (ys_m[j] + ys_m[j + 1])
            if abs(xc) > half_arr_x or abs(yc) > half_arr_y:
                add_quad(
                    int(m_ids[i, j]),
                    int(m_ids[i + 1, j]),
                    int(m_ids[i + 1, j + 1]),
                    int(m_ids[i, j + 1]),
                    REGION_FILM,
                )

    all_pts = np.vstack(raw_pts)
    tris_raw = np.asarray(raw_tris, dtype=np.int32)
    reg_2d = np.asarray(raw_reg, dtype=np.int32)

    # Deduplicate vertices at 1e-9 m precision
    keys = np.round(all_pts * 1e9).astype(np.int64)
    _, first_idx, inv = np.unique(keys, axis=0, return_index=True, return_inverse=True)
    order = np.argsort(first_idx)
    remap = np.empty(len(first_idx), dtype=np.int32)
    remap[order] = np.arange(len(first_idx), dtype=np.int32)
    verts_2d_all = all_pts[first_idx[order]]
    vert_map = remap[inv]

    tris_2d = vert_map[tris_raw]
    circle_nodes_2d = vert_map[circle_raw_ids]

    # Prune any unreferenced vertices (e.g. interior margin-grid points inside hole array)
    used_ids = np.unique(tris_2d)
    if len(used_ids) != len(verts_2d_all):
        prune_map = np.full(len(verts_2d_all), -1, dtype=np.int32)
        prune_map[used_ids] = np.arange(len(used_ids), dtype=np.int32)
        verts_2d = verts_2d_all[used_ids]
        tris_2d = prune_map[tris_2d]
        circle_nodes_2d = prune_map[circle_nodes_2d]
        if np.any(circle_nodes_2d < 0):
            raise AssertionError("Circle boundary node pruned unexpectedly!")
    else:
        verts_2d = verts_2d_all

    if len(np.unique(tris_2d)) != len(verts_2d):
        raise AssertionError("Unreferenced 2D vertices remain!")

    # Ensure positive CCW 2D area
    p0 = verts_2d[tris_2d[:, 0]]
    p1 = verts_2d[tris_2d[:, 1]]
    p2 = verts_2d[tris_2d[:, 2]]
    area2 = (p1[:, 0] - p0[:, 0]) * (p2[:, 1] - p0[:, 1]) - (p1[:, 1] - p0[:, 1]) * (p2[:, 0] - p0[:, 0])
    flip = area2 < 0.0
    if np.any(flip):
        tris_2d[flip, 1], tris_2d[flip, 2] = tris_2d[flip, 2], tris_2d[flip, 1]
        p0 = verts_2d[tris_2d[:, 0]]
        p1 = verts_2d[tris_2d[:, 1]]
        p2 = verts_2d[tris_2d[:, 2]]
        area2 = (p1[:, 0] - p0[:, 0]) * (p2[:, 1] - p0[:, 1]) - (p1[:, 1] - p0[:, 1]) * (p2[:, 0] - p0[:, 0])
    if not np.all(area2 > 0.0):
        raise AssertionError(f"Degenerate 2D triangle found: min area2 = {area2.min()}")

    # Conforming 2D topology checks
    u_keys = np.round(verts_2d * 1e9).astype(np.int64)
    if len(np.unique(u_keys, axis=0)) != len(verts_2d):
        raise AssertionError("Duplicate 2D vertices remain after merge!")

    edges = np.vstack([tris_2d[:, [0, 1]], tris_2d[:, [1, 2]], tris_2d[:, [2, 0]]])
    edges_sorted = np.sort(edges, axis=1)
    uniq_edges, edge_counts = np.unique(edges_sorted, axis=0, return_counts=True)
    if not np.all((edge_counts == 1) | (edge_counts == 2)):
        raise AssertionError(f"Non-manifold 2D edge counts: {np.unique(edge_counts)}")
    bnd_edges = uniq_edges[edge_counts == 1]
    bnd_mid = 0.5 * (verts_2d[bnd_edges[:, 0]] + verts_2d[bnd_edges[:, 1]])
    on_outer = (np.abs(np.abs(bnd_mid[:, 0]) - half_lx) < 1e-8) | (
        np.abs(np.abs(bnd_mid[:, 1]) - half_ly) < 1e-8
    )
    if not np.all(on_outer):
        raise AssertionError(f"Found {int(np.sum(~on_outer))} interior hanging edges in 2D mesh!")

    total_area = float(0.5 * np.sum(area2))
    expected_area = lx * ly
    if abs(total_area - expected_area) > 1e-9:
        raise AssertionError(f"2D area mismatch: {total_area} vs {expected_area}")

    return {
        "verts_2d": verts_2d,
        "tris_2d": tris_2d,
        "reg_2d": reg_2d,
        "circle_nodes_2d": circle_nodes_2d,  # (256, N)
        "total_area_m2": total_area,
        "interior_hanging_edges": int(np.sum(~on_outer)),
        "duplicate_verts": 0,
    }


def build_gel_film_mesh(
    size_m: tuple[float, float, float],
    plane_z_m: float,
    thickness_m: float,
    grid_count: tuple[int, int],
    pitch_m: float,
    aperture_diameter_m: float,
    mesh_params: dict[str, int],
    gel_only_override: bool = False,
    omit_film_layer: bool = False,
) -> dict[str, Any]:
    """Build full 3D conforming layered O-grid tet mesh for DualTac gel + perforated polymer film.

    If omit_film_layer=True (for s205 shell cross-check), collapses film thickness to a single node
    plane at plane_z_m without a 3D film layer.
    """
    lx, ly, lz = float(size_m[0]), float(size_m[1]), float(size_m[2])
    m2d = build_2d_ogrid_mesh(
        size_xy=(lx, ly),
        grid_count=grid_count,
        pitch_m=pitch_m,
        aperture_diameter_m=aperture_diameter_m,
        N=int(mesh_params["N"]),
        n_r=int(mesh_params["n_r"]),
        n_rin=int(mesh_params["n_rin"]),
        n_margin=int(mesh_params["n_margin"]),
    )
    verts_2d = m2d["verts_2d"]
    tris_2d = m2d["tris_2d"]
    reg_2d = m2d["reg_2d"]
    nv2d = len(verts_2d)

    n_up = int(mesh_params["n_up"])
    n_film = int(mesh_params["n_film"])
    n_low = int(mesh_params["n_low"])

    if omit_film_layer:
        zs_low = _graded_interval(-lz, plane_z_m, n_low, growth_from_start=1.0 / 1.25)
        zs_up = _graded_interval(plane_z_m, 0.0, n_up, growth_from_start=1.0 / 1.12)
        zs = np.concatenate([zs_low[:-1], zs_up])
        k_film_bot = n_low
        k_film_top = n_low
        z_film_top = plane_z_m
    else:
        z_film_bot = plane_z_m - 0.5 * thickness_m
        z_film_top = plane_z_m + 0.5 * thickness_m
        # Finer near z_film_bot (larger step at -lz -> shrink toward film: growth < 1)
        zs_low = _graded_interval(-lz, z_film_bot, n_low, growth_from_start=1.0 / 1.28)
        zs_film = np.linspace(z_film_bot, z_film_top, n_film + 1, dtype=np.float64)
        # Slightly graded toward z = 0 (shrink toward z = 0: growth < 1)
        zs_up = _graded_interval(z_film_top, 0.0, n_up, growth_from_start=1.0 / 1.12)
        zs = np.concatenate([zs_low[:-1], zs_film[:-1], zs_up])
        k_film_bot = n_low
        k_film_top = n_low + n_film

    nz = len(zs) - 1
    verts = np.empty((len(zs) * nv2d, 3), dtype=np.float64)
    for k, zv in enumerate(zs):
        verts[k * nv2d : (k + 1) * nv2d, :2] = verts_2d
        verts[k * nv2d : (k + 1) * nv2d, 2] = zv

    # Sorted-index conforming prism-to-3-tet split
    tris_sorted = np.sort(tris_2d, axis=1)
    v0 = tris_sorted[:, 0]
    v1 = tris_sorted[:, 1]
    v2 = tris_sorted[:, 2]
    nt2d = len(tris_2d)

    tets_list = []
    reg_list = []
    for k in range(nz):
        boff = k * nv2d
        toff = (k + 1) * nv2d
        v0b, v1b, v2b = boff + v0, boff + v1, boff + v2
        v0t, v1t, v2t = toff + v0, toff + v1, toff + v2
        t1 = np.column_stack([v0b, v1b, v2b, v2t])
        t2 = np.column_stack([v0b, v1b, v1t, v2t])
        t3 = np.column_stack([v0b, v0t, v1t, v2t])
        tets_k = np.empty((nt2d * 3, 4), dtype=np.int32)
        tets_k[0::3] = t1
        tets_k[1::3] = t2
        tets_k[2::3] = t3
        tets_list.append(tets_k)

        in_film_z = (not omit_film_layer) and (not gel_only_override) and (k_film_bot <= k < k_film_top)
        if in_film_z:
            rk = np.repeat(reg_2d, 3).astype(np.int32)
        else:
            rk = np.zeros(nt2d * 3, dtype=np.int32)
        reg_list.append(rk)

    tets = np.vstack(tets_list)
    tet_region = np.concatenate(reg_list)

    p0 = verts[tets[:, 0]]
    vols = (
        np.linalg.det(
            np.stack([verts[tets[:, 1]] - p0, verts[tets[:, 2]] - p0, verts[tets[:, 3]] - p0], axis=2)
        )
        / 6.0
    )
    neg = vols < 0.0
    if np.any(neg):
        tets[neg, 2], tets[neg, 3] = tets[neg, 3], tets[neg, 2]
        p0 = verts[tets[:, 0]]
        vols = (
            np.linalg.det(
                np.stack([verts[tets[:, 1]] - p0, verts[tets[:, 2]] - p0, verts[tets[:, 3]] - p0], axis=2)
            )
            / 6.0
        )
    if not np.all(vols > 0.0):
        raise AssertionError(f"Non-positive 3D tet volume after split: min={vols.min()}")

    # Top surface triangles at z = 0 (k = nz)
    top_tris = (tris_2d + nz * nv2d).astype(np.int32)
    tp0 = verts[top_tris[:, 0]]
    tn = np.cross(verts[top_tris[:, 1]] - tp0, verts[top_tris[:, 2]] - tp0)
    tflip = tn[:, 2] < 0.0
    if np.any(tflip):
        top_tris[tflip, 1], top_tris[tflip, 2] = top_tris[tflip, 2], top_tris[tflip, 1]

    # Boundary conditions:
    # 1. Rigid acrylic bottom plane: z <= -lz + 1e-12
    # 2. Potted side walls (lower part + film outer edge): (|x|==lx/2 or |y|==ly/2) AND z <= z_film_top + 1e-12
    tol = 1e-12
    half_x, half_y = 0.5 * lx, 0.5 * ly
    on_bottom = verts[:, 2] <= -lz + tol
    on_side = (np.abs(np.abs(verts[:, 0]) - half_x) <= tol) | (np.abs(np.abs(verts[:, 1]) - half_y) <= tol)
    below_top_film = verts[:, 2] <= z_film_top + tol
    fixed_mask = on_bottom | (on_side & below_top_film)

    hole_nodes_bot = (k_film_bot * nv2d + m2d["circle_nodes_2d"]).astype(np.int32)
    hole_nodes_top = (k_film_top * nv2d + m2d["circle_nodes_2d"]).astype(np.int32)

    return {
        "verts": verts,
        "tets": tets,
        "tet_region": tet_region,
        "top_tris": top_tris,
        "fixed_mask": fixed_mask,
        "hole_nodes_bot": hole_nodes_bot,  # primary camera-facing z = -2 - t/2, (256, N)
        "hole_nodes_top": hole_nodes_top,  # z = -2 + t/2, (256, N)
        "verts_2d": verts_2d,
        "tris_2d": tris_2d,
        "reg_2d": reg_2d,
        "circle_nodes_2d": m2d["circle_nodes_2d"],
        "zs": zs,
        "k_film_bot": k_film_bot,
        "k_film_top": k_film_top,
        "top_vert_mask": verts[:, 2] >= -tol,
        "mesh_2d_checks": {
            "total_area_m2": m2d["total_area_m2"],
            "interior_hanging_edges": m2d["interior_hanging_edges"],
            "duplicate_verts": m2d["duplicate_verts"],
        },
    }


def apply_gel_film_constitution(
    tet_sc: Any,
    tet_region: np.ndarray,
    mod_gel: dict[str, Any],
    mod_film: dict[str, Any],
    gel_density_kg_m3: float,
) -> None:
    """Apply StableNeoHookean and assign per-tet mu_in / lam_in overrides for gel (0) vs film (1)."""
    C.StableNeoHookean().apply_to(
        tet_sc,
        C.ElasticModuli.lame(mod_gel["lam_in"], mod_gel["mu_in"]),
        float(gel_density_kg_m3),
    )
    mu_slot = tet_sc.tetrahedra().find("mu")
    lam_slot = tet_sc.tetrahedra().find("lambda")
    if mu_slot is None or lam_slot is None:
        raise RuntimeError("pyuipc tet geometry missing per-tet 'mu' or 'lambda' attributes!")
    mu_arr = np.where(tet_region == REGION_FILM, mod_film["mu_in"], mod_gel["mu_in"]).astype(np.float64)
    lam_arr = np.where(tet_region == REGION_FILM, mod_film["lam_in"], mod_gel["lam_in"]).astype(np.float64)
    uipc.view(mu_slot)[:] = mu_arr[:, None] if uipc.view(mu_slot).ndim == 2 else mu_arr
    uipc.view(lam_slot)[:] = lam_arr[:, None] if uipc.view(lam_slot).ndim == 2 else lam_arr


def evaluate_multimaterial_snh(
    cur_pos: np.ndarray,
    tets: np.ndarray,
    rest_data: dict[str, Any],
    tet_mu_s: np.ndarray,
    tet_lam_s: np.ndarray,
) -> dict[str, Any]:
    """Vectorized StableNeoHookean energy and deformation gradient Jacobian min/max for heterogeneous tets."""
    p0 = cur_pos[tets[:, 0]]
    ds = np.stack(
        [cur_pos[tets[:, 1]] - p0, cur_pos[tets[:, 2]] - p0, cur_pos[tets[:, 3]] - p0],
        axis=2,
    )
    F = ds @ rest_data["dm_inv"]
    J = np.linalg.det(F)
    ic = np.sum(F * F, axis=(1, 2))
    psi = 0.5 * tet_mu_s * (ic - 3.0) - tet_mu_s * (J - 1.0) + 0.5 * tet_lam_s * ((J - 1.0) ** 2)
    e_elastic = float(np.sum(rest_data["v0"] * psi))
    return {
        "e_elastic": e_elastic,
        "min_J": float(np.min(J)),
        "max_J": float(np.max(J)),
    }


def compute_mesh_quality(verts: np.ndarray, tets: np.ndarray, tet_region: np.ndarray) -> dict[str, Any]:
    """Compute volume, edge-to-inradius aspect ratio, and minimum dihedral angle statistics."""
    p = verts[tets]  # (M, 4, 3)
    e01 = p[:, 1] - p[:, 0]
    e02 = p[:, 2] - p[:, 0]
    e03 = p[:, 3] - p[:, 0]
    e12 = p[:, 2] - p[:, 1]
    e13 = p[:, 3] - p[:, 1]
    e23 = p[:, 3] - p[:, 2]

    vols = np.sum(e01 * np.cross(e02, e03), axis=1) / 6.0
    edge_lens = np.stack(
        [
            np.linalg.norm(e01, axis=1),
            np.linalg.norm(e02, axis=1),
            np.linalg.norm(e03, axis=1),
            np.linalg.norm(e12, axis=1),
            np.linalg.norm(e13, axis=1),
            np.linalg.norm(e23, axis=1),
        ],
        axis=1,
    )
    l_max = np.max(edge_lens, axis=1)
    l_min = np.min(edge_lens, axis=1)

    # 4 outward/inward face normals for dihedral angle & inradius (surface area)
    n0 = np.cross(e12, e13)
    n1 = np.cross(e02, e03)
    n2 = np.cross(e01, e03)
    n3 = np.cross(e01, e02)
    areas = 0.5 * (
        np.linalg.norm(n0, axis=1)
        + np.linalg.norm(n1, axis=1)
        + np.linalg.norm(n2, axis=1)
        + np.linalg.norm(n3, axis=1)
    )
    inradius = 3.0 * np.maximum(vols, 1e-30) / np.maximum(areas, 1e-30)
    aspect_ratio = l_max / (2.0 * math.sqrt(6.0) * inradius)  # normalized so regular tet == 1.0

    # Pairwise dihedral angles from face normals (pointing away from opposite vertex)
    faces = [(0, 1, 2, 3), (1, 2, 3, 0), (0, 2, 3, 1), (0, 1, 3, 2)]
    normals = []
    for a, b, c, d in faces:
        fn = np.cross(p[:, b] - p[:, a], p[:, c] - p[:, a])
        dot_opp = np.sum(fn * (p[:, d] - p[:, a]), axis=1)
        fn[dot_opp > 0.0] *= -1.0  # outward normal
        fn /= np.maximum(np.linalg.norm(fn, axis=1, keepdims=True), 1e-30)
        normals.append(fn)

    min_cos_neg = np.ones(len(tets), dtype=np.float64)
    min_dihedral = np.full(len(tets), 180.0, dtype=np.float64)
    for i in range(4):
        for j in range(i + 1, 4):
            cos_ij = np.clip(-np.sum(normals[i] * normals[j], axis=1), -1.0, 1.0)
            ang = np.degrees(np.arccos(cos_ij))
            min_dihedral = np.minimum(min_dihedral, ang)
    del min_cos_neg

    return {
        "n_verts": int(len(verts)),
        "n_tets": int(len(tets)),
        "n_film_tets": int(np.sum(tet_region == REGION_FILM)),
        "n_gel_tets": int(np.sum(tet_region == REGION_GEL)),
        "min_tet_vol_m3": float(np.min(vols)),
        "max_tet_vol_m3": float(np.max(vols)),
        "min_edge_len_m": float(np.min(l_min)),
        "max_edge_len_m": float(np.max(l_max)),
        "max_aspect_ratio": float(np.max(aspect_ratio)),
        "median_aspect_ratio": float(np.median(aspect_ratio)),
        "min_dihedral_deg": float(np.min(min_dihedral)),
    }


def compute_hole_metrics(X_settled: np.ndarray, X_cur: np.ndarray) -> dict[str, Any]:
    """Compute hole-polygon 3D best-fit-plane area change dA/A0, centroid displacement, and out-of-plane deflection."""
    # Best-fit plane projection area via SVD normal per hole + 3D centroid displacement
    c0 = np.mean(X_settled, axis=1)
    ct = np.mean(X_cur, axis=1)
    disp = ct - c0  # (256, 3)

    # Vectorized SVD on (N_holes, M_pts, 3) for exact best-fit plane of each hole
    rel0 = X_settled - c0[:, None, :]
    relt = X_cur - ct[:, None, :]
    _, _, vt0 = np.linalg.svd(rel0, full_matrices=False)
    _, _, vtt = np.linalg.svd(relt, full_matrices=False)
    # Project onto top-2 singular vectors (2D coordinates in best-fit plane)
    p0_2d = np.einsum("nmk,nik->nmi", rel0, vt0[:, :2, :])
    pt_2d = np.einsum("nmk,nik->nmi", relt, vtt[:, :2, :])

    nxt0 = np.roll(p0_2d, -1, axis=1)
    nxtt = np.roll(pt_2d, -1, axis=1)
    A0 = 0.5 * np.abs(np.sum(p0_2d[:, :, 0] * nxt0[:, :, 1] - p0_2d[:, :, 1] * nxt0[:, :, 0], axis=1))
    At = 0.5 * np.abs(np.sum(pt_2d[:, :, 0] * nxtt[:, :, 1] - pt_2d[:, :, 1] * nxtt[:, :, 0], axis=1))
    dA_rel = (At - A0) / np.maximum(A0, 1e-18)

    _, n_hat, nonplan = _polygon_area_normal_3d(X_cur, ct)
    return {
        "centroid_disp_m": disp,
        "centroid_disp_mag_m": np.linalg.norm(disp, axis=1),
        "out_of_plane_dz_m": disp[:, 2],
        "dA_rel": dA_rel,
        "A0_m2": A0,
        "At_m2": At,
        "max_abs_dA_rel": float(np.max(np.abs(dA_rel))),
        "max_centroid_disp_m": float(np.max(np.linalg.norm(disp, axis=1))),
        "max_abs_dz_m": float(np.max(np.abs(disp[:, 2]))),
        "n_hat": n_hat,
        "max_nonplanarity_m": float(np.max(nonplan)),
    }


def compute_contact_radius_est(
    cur_pos: np.ndarray,
    top_vert_mask: np.ndarray,
    parts: list[tuple[np.ndarray, np.ndarray, np.ndarray]],
    T_act: np.ndarray,
    threshold_m: float = 1.5e-5,
) -> float:
    """Estimate apparent contact radius on top gel surface from vertices within polyhedral gap threshold."""
    top_pts = cur_pos[top_vert_mask]
    # Compute signed gap for each top vertex to union of convex indenter parts
    min_gaps = np.full(len(top_pts), np.inf, dtype=np.float64)
    for pv, pf, pc in parts:
        pv_cur = (np.hstack([pv, np.ones((len(pv), 1))]) @ T_act.T)[:, :3]
        pc_cur = (T_act @ np.array([pc[0], pc[1], pc[2], 1.0]))[:3]
        v0 = pv_cur[pf[:, 0]]
        v1 = pv_cur[pf[:, 1]]
        v2 = pv_cur[pf[:, 2]]
        fn = np.cross(v1 - v0, v2 - v0)
        fn /= np.maximum(np.linalg.norm(fn, axis=1, keepdims=True), 1e-30)
        flip = np.sum(fn * (v0 - pc_cur[None, :]), axis=1) < 0.0
        fn[flip] *= -1.0
        d_plane = np.sum(fn * v0, axis=1)
        hs = top_pts @ fn.T - d_plane[None, :]
        gaps = np.max(hs, axis=1)
        min_gaps = np.minimum(min_gaps, gaps)

    active = top_pts[min_gaps <= threshold_m]
    if len(active) == 0:
        return 0.0
    ctr = np.mean(active[:, :2], axis=0)
    return float(np.max(np.linalg.norm(active[:, :2] - ctr[None, :], axis=1)))
