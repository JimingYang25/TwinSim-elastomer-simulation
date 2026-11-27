"""Shared M1.5 utilities: version-guarded SNH moduli, convex indenters, barycentric aperture embedding, Eulerian rasterizer, and 3D/2D feature extraction."""

from __future__ import annotations

import importlib.metadata
import math
import sys
from pathlib import Path
from typing import Any

import numpy as np

M1_DIR = Path(__file__).resolve().parents[1] / "m1"
sys.path.insert(0, str(M1_DIR))
from m1_common import (  # noqa: E402
    build_icosphere,
    evaluate_snh_state,
    extract_contact_forces,
    make_option_a_scene_config,
    point_to_convex_trimesh_signed_gap,
    precompute_tet_rest,
)

__all__ = [
    "evaluate_snh_state",
    "extract_contact_forces",
    "make_option_a_scene_config",
    "point_to_convex_trimesh_signed_gap",
    "precompute_tet_rest",
    "snh_moduli_for_target_versioned",
    "build_uniform_gel_mesh_with_maps",
    "build_indenter_meshes",
    "build_virtual_apertures",
    "embed_points_barycentric",
    "eval_embedded_points",
    "rasterize_eulerian_grid",
    "extract_aperture_features",
    "rotation_matrix_euler_xyz_deg",
    "rotation_matrix_axis_angle",
]


def snh_moduli_for_target_versioned(
    E_target: float,
    nu_target: float,
    expected_version: str = "0.0.29",
) -> dict[str, Any]:
    """Version-locked StableNeoHookean conversion compatibility correction for pyuipc 0.0.29.

    pyuipc 0.0.29 (released Oct 18, 2026) maps input (mu_in, lam_in) to Smith et al. (2018)
    parameters (4/3 mu_in, lam_in + 5/6 mu_in). Official libuipc docs recorded a fix on
    Oct 19, 2026, so this inverse correction MUST NEVER be applied blindly to newer versions.
    """
    installed = importlib.metadata.version("pyuipc")
    if installed != expected_version:
        raise RuntimeError(
            f"pyuipc version mismatch: expected {expected_version!r} (pre-Oct-19-2026 SNH mapping), "
            f"found {installed!r}. Re-run s150 constitutive test before updating conversion."
        )
    mu_t = E_target / (2.0 * (1.0 + nu_target))
    lam_t = E_target * nu_target / ((1.0 + nu_target) * (1.0 - 2.0 * nu_target))
    mu_in = 0.75 * mu_t
    lam_in = lam_t + 0.375 * mu_t
    mu_s = (4.0 / 3.0) * mu_in
    lam_s = lam_in + (5.0 / 6.0) * mu_in
    return {
        "pyuipc_version": installed,
        "E_target": float(E_target),
        "nu_target": float(nu_target),
        "mu_target": float(mu_t),
        "lam_target": float(lam_t),
        "mu_in": float(mu_in),
        "lam_in": float(lam_in),
        "mu_s": float(mu_s),
        "lam_s": float(lam_s),
    }


def build_uniform_gel_mesh_with_maps(
    size_m: tuple[float, float, float],
    grid_cells: tuple[int, int, int],
) -> dict[str, Any]:
    """Build uniform alt-5-tet mesh with cell->tet lookup table and top-surface triangle topology."""
    lx, ly, lz = float(size_m[0]), float(size_m[1]), float(size_m[2])
    nx, ny, nz = int(grid_cells[0]), int(grid_cells[1]), int(grid_cells[2])
    xs = np.linspace(-lx / 2.0, lx / 2.0, nx + 1, dtype=np.float64)
    ys = np.linspace(-ly / 2.0, ly / 2.0, ny + 1, dtype=np.float64)
    zs = np.linspace(-lz, 0.0, nz + 1, dtype=np.float64)

    gx, gy, gz = np.meshgrid(xs, ys, zs, indexing="ij")
    verts = np.stack([gx, gy, gz], axis=-1).reshape(-1, 3)

    def vid(i: np.ndarray | int, j: np.ndarray | int, k: np.ndarray | int) -> Any:
        return (i * (ny + 1) + j) * (nz + 1) + k

    ii, jj, kk = np.meshgrid(np.arange(nx), np.arange(ny), np.arange(nz), indexing="ij")
    even = ((ii + jj + kk) % 2) == 0

    v000 = vid(ii, jj, kk)
    v100 = vid(ii + 1, jj, kk)
    v010 = vid(ii, jj + 1, kk)
    v110 = vid(ii + 1, jj + 1, kk)
    v001 = vid(ii, jj, kk + 1)
    v101 = vid(ii + 1, jj, kk + 1)
    v011 = vid(ii, jj + 1, kk + 1)
    v111 = vid(ii + 1, jj + 1, kk + 1)

    tets_grid = np.empty((nx, ny, nz, 5, 4), dtype=np.int32)
    t_even = np.stack(
        [
            np.stack([v000, v100, v110, v101], axis=-1),
            np.stack([v000, v110, v010, v011], axis=-1),
            np.stack([v000, v001, v101, v011], axis=-1),
            np.stack([v111, v110, v101, v011], axis=-1),
            np.stack([v000, v110, v101, v011], axis=-1),
        ],
        axis=-2,
    )
    t_odd = np.stack(
        [
            np.stack([v100, v110, v010, v111], axis=-1),
            np.stack([v000, v100, v010, v001], axis=-1),
            np.stack([v100, v101, v111, v001], axis=-1),
            np.stack([v010, v111, v011, v001], axis=-1),
            np.stack([v100, v010, v111, v001], axis=-1),
        ],
        axis=-2,
    )
    tets_grid[even] = t_even[even]
    tets_grid[~even] = t_odd[~even]

    tets = tets_grid.reshape(-1, 4)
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
        raise AssertionError(f"Non-positive tet volume: min={vols.min()}")

    cell_to_tets = (np.arange(nx * ny * nz * 5, dtype=np.int32)).reshape(nx, ny, nz, 5)

    # Exact top-surface triangles matching k = nz - 1 cell parity with +Z upward orientation
    ti, tj = np.meshgrid(np.arange(nx), np.arange(ny), indexing="ij")
    te = ((ti + tj + (nz - 1)) % 2) == 0
    a00 = vid(ti, tj, nz)
    a10 = vid(ti + 1, tj, nz)
    a01 = vid(ti, tj + 1, nz)
    a11 = vid(ti + 1, tj + 1, nz)
    top_tris_grid = np.empty((nx, ny, 2, 3), dtype=np.int32)
    top_tris_grid[te, 0] = np.stack([a00[te], a10[te], a01[te]], axis=-1)
    top_tris_grid[te, 1] = np.stack([a11[te], a01[te], a10[te]], axis=-1)
    top_tris_grid[~te, 0] = np.stack([a00[~te], a10[~te], a11[~te]], axis=-1)
    top_tris_grid[~te, 1] = np.stack([a00[~te], a11[~te], a01[~te]], axis=-1)
    top_tris = top_tris_grid.reshape(-1, 3)

    # Ensure +Z normal at rest
    tp0 = verts[top_tris[:, 0]]
    tn = np.cross(verts[top_tris[:, 1]] - tp0, verts[top_tris[:, 2]] - tp0)
    tflip = tn[:, 2] < 0.0
    if np.any(tflip):
        top_tris[tflip, 1], top_tris[tflip, 2] = top_tris[tflip, 2], top_tris[tflip, 1]

    return {
        "verts": verts,
        "tets": tets,
        "xs": xs,
        "ys": ys,
        "zs": zs,
        "cell_to_tets": cell_to_tets,
        "top_tris": top_tris,
    }


def rotation_matrix_euler_xyz_deg(euler_xyz_deg: tuple[float, float, float]) -> np.ndarray:
    rx, ry, rz = [math.radians(float(a)) for a in euler_xyz_deg]
    cx, sx = math.cos(rx), math.sin(rx)
    cy, sy = math.cos(ry), math.sin(ry)
    cz, sz = math.cos(rz), math.sin(rz)
    Rx = np.array([[1.0, 0.0, 0.0], [0.0, cx, -sx], [0.0, sx, cx]], dtype=np.float64)
    Ry = np.array([[cy, 0.0, sy], [0.0, 1.0, 0.0], [-sy, 0.0, cy]], dtype=np.float64)
    Rz = np.array([[cz, -sz, 0.0], [sz, cz, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    return Rz @ Ry @ Rx


def rotation_matrix_axis_angle(axis: np.ndarray, angle_rad: float) -> np.ndarray:
    norm = float(np.linalg.norm(axis))
    if norm < 1e-15 or abs(angle_rad) < 1e-15:
        return np.eye(3, dtype=np.float64)
    k = axis / norm
    K = np.array([[0.0, -k[2], k[1]], [k[2], 0.0, -k[0]], [-k[1], k[0], 0.0]], dtype=np.float64)
    return np.eye(3, dtype=np.float64) + math.sin(angle_rad) * K + (1.0 - math.cos(angle_rad)) * (K @ K)


def _orient_outward(verts: np.ndarray, tris: np.ndarray, center: np.ndarray) -> np.ndarray:
    f = tris.copy()
    p0 = verts[f[:, 0]]
    fn = np.cross(verts[f[:, 1]] - p0, verts[f[:, 2]] - p0)
    flip = np.sum(fn * (p0 - center[None, :]), axis=1) < 0.0
    if np.any(flip):
        f[flip, 1], f[flip, 2] = f[flip, 2], f[flip, 1]
    return f


def _place_with_gap0(verts: np.ndarray, xy_m: tuple[float, float], gap0: float) -> tuple[np.ndarray, np.ndarray]:
    """Translate local centered mesh so min_z == gap0 and COM sits at (xy_m[0], xy_m[1], center_z)."""
    dz = gap0 - float(np.min(verts[:, 2]))
    shift = np.array([float(xy_m[0]), float(xy_m[1]), dz], dtype=np.float64)
    placed = verts + shift[None, :]
    center = shift.copy()
    return placed, center


def _build_extruded_convex(
    ring_xz: np.ndarray,
    length_m: float,
    yaw_deg: float,
    xy_m: tuple[float, float],
    gap0: float,
    n_len: int = 4,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Extrude a closed CCW 2D (x, z) convex ring along local Y and rotate by yaw_deg."""
    n_ring = len(ring_xz)
    y_vals = np.linspace(-length_m / 2.0, length_m / 2.0, n_len + 1, dtype=np.float64)
    verts_list = []
    for y in y_vals:
        for x, z in ring_xz:
            verts_list.append([x, y, z])
    c_xz = np.mean(ring_xz, axis=0)
    c0_idx = len(verts_list)
    verts_list.append([float(c_xz[0]), -length_m / 2.0, float(c_xz[1])])
    c1_idx = len(verts_list)
    verts_list.append([float(c_xz[0]), +length_m / 2.0, float(c_xz[1])])
    verts = np.asarray(verts_list, dtype=np.float64)

    tris: list[list[int]] = []
    for j in range(n_len):
        for i in range(n_ring):
            i2 = (i + 1) % n_ring
            a0, a1 = j * n_ring + i, j * n_ring + i2
            b0, b1 = (j + 1) * n_ring + i, (j + 1) * n_ring + i2
            tris.append([a0, b0, a1])
            tris.append([a1, b0, b1])
    for i in range(n_ring):
        i2 = (i + 1) % n_ring
        tris.append([c0_idx, i, i2])
        o = n_len * n_ring
        tris.append([c1_idx, o + i2, o + i])

    R = rotation_matrix_euler_xyz_deg((0.0, 0.0, yaw_deg))
    verts = verts @ R.T
    placed, center = _place_with_gap0(verts, xy_m, gap0)
    f = _orient_outward(placed, np.asarray(tris, dtype=np.int32), center)
    return placed, f, center


def build_indenter_meshes(traj_cfg: dict[str, Any], gap0: float) -> list[tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """Build list of closed convex (verts, tris, center) meshes for a trajectory specification."""
    shape = str(traj_cfg["shape"])
    if shape == "sphere":
        R = float(traj_cfg["radius_m"])
        sv, sf = build_icosphere(R, (0.0, 0.0, 0.0), subdiv=3)
        placed, center = _place_with_gap0(sv, tuple(traj_cfg["xy_m"]), gap0)
        return [(placed, sf, center)]

    if shape == "ellipsoid":
        radii = np.asarray(traj_cfg["radii_m"], dtype=np.float64)
        uv, sf = build_icosphere(1.0, (0.0, 0.0, 0.0), subdiv=3)
        lv = uv * radii[None, :]
        Rot = rotation_matrix_euler_xyz_deg(tuple(traj_cfg["euler_xyz_deg"]))
        lv = lv @ Rot.T
        placed, center = _place_with_gap0(lv, tuple(traj_cfg["xy_m"]), gap0)
        f = _orient_outward(placed, sf, center)
        return [(placed, f, center)]

    if shape == "superellipsoid_box":
        he = np.asarray(traj_cfg["half_extents_m"], dtype=np.float64)
        p = float(traj_cfg["power_p"])
        uv, sf = build_icosphere(1.0, (0.0, 0.0, 0.0), subdiv=3)
        lv = he[None, :] * np.sign(uv) * (np.abs(uv) ** p)
        Rot = rotation_matrix_euler_xyz_deg(tuple(traj_cfg["euler_xyz_deg"]))
        lv = lv @ Rot.T
        placed, center = _place_with_gap0(lv, tuple(traj_cfg["xy_m"]), gap0)
        f = _orient_outward(placed, sf, center)
        return [(placed, f, center)]

    if shape == "cylinder":
        R = float(traj_cfg["radius_m"])
        L = float(traj_cfg["length_m"])
        yaw = float(traj_cfg.get("yaw_deg", 0.0))
        ang = np.linspace(0.0, 2.0 * math.pi, 36, endpoint=False)
        ring = np.stack([R * np.cos(ang), R * np.sin(ang)], axis=1)
        placed, f, center = _build_extruded_convex(ring, L, yaw, tuple(traj_cfg["xy_m"]), gap0, n_len=4)
        return [(placed, f, center)]

    if shape == "rounded_wedge":
        r_tip = float(traj_cfg["r_tip_m"])
        hw = float(traj_cfg["half_w_m"])
        h = float(traj_cfg["height_m"])
        L = float(traj_cfg["length_m"])
        yaw = float(traj_cfg.get("yaw_deg", 0.0))
        # Minkowski rounded triangle: corners (-hw, +0.4*h), (+hw, +0.4*h), (0, -0.6*h)
        corners = [
            np.array([0.0, -0.6 * h]),
            np.array([hw, 0.4 * h]),
            np.array([-hw, 0.4 * h]),
        ]
        # Outward normal angle spans for the 3 vertices in CCW order
        # Bottom tip edges go up-right and up-left; left corner goes down-right/right; right corner goes up-left/left
        spans = [
            (-math.pi + math.atan2(h, hw), -math.atan2(h, hw)),
            (-math.atan2(h, hw), math.pi / 2.0),
            (math.pi / 2.0, math.pi + math.atan2(h, hw)),
        ]
        pts = []
        for c, (a0, a1) in zip(corners, spans):
            for a in np.linspace(a0, a1, 8):
                pts.append(c + r_tip * np.array([math.cos(a), math.sin(a)]))
        ring = np.asarray(pts, dtype=np.float64)
        placed, f, center = _build_extruded_convex(ring, L, yaw, tuple(traj_cfg["xy_m"]), gap0, n_len=4)
        return [(placed, f, center)]

    if shape == "twin_spheres":
        r1 = float(traj_cfg["radius_1_m"])
        r2 = float(traj_cfg["radius_2_m"])
        xy1 = tuple(traj_cfg["xy_1_m"])
        xy2 = tuple(traj_cfg["xy_2_m"])
        zoff1 = float(traj_cfg.get("z_offset_1_m", 0.0))
        zoff2 = float(traj_cfg.get("z_offset_2_m", 0.0))
        sv1, sf1 = build_icosphere(r1, (0.0, 0.0, 0.0), subdiv=3)
        sv2, sf2 = build_icosphere(r2, (0.0, 0.0, 0.0), subdiv=3)
        p1, c1 = _place_with_gap0(sv1, xy1, gap0 + zoff1)
        p2, c2 = _place_with_gap0(sv2, xy2, gap0 + zoff2)
        return [(p1, sf1, c1), (p2, sf2, c2)]

    raise ValueError(f"Unknown indenter shape: {shape}")


def build_virtual_apertures(
    plane_z_m: float,
    grid_count: tuple[int, int],
    pitch_m: float,
    aperture_diameter_m: float,
    boundary_samples: int,
) -> dict[str, Any]:
    """Generate buried 16x16 virtual aperture boundary points (never hole centers as material points)."""
    nx_h, ny_h = int(grid_count[0]), int(grid_count[1])
    cx_vals = (np.arange(nx_h) - 0.5 * (nx_h - 1)) * pitch_m
    cy_vals = (np.arange(ny_h) - 0.5 * (ny_h - 1)) * pitch_m
    gx, gy = np.meshgrid(cx_vals, cy_vals, indexing="ij")
    centers_xy = np.stack([gx, gy], axis=-1).reshape(-1, 2)  # (256, 2)

    r_ap = 0.5 * aperture_diameter_m
    thetas = np.linspace(0.0, 2.0 * math.pi, boundary_samples, endpoint=False)
    circle_xy = np.stack([r_ap * np.cos(thetas), r_ap * np.sin(thetas)], axis=1)  # (M, 2)

    pts = np.empty((len(centers_xy), boundary_samples, 3), dtype=np.float64)
    pts[:, :, :2] = centers_xy[:, None, :] + circle_xy[None, :, :]
    pts[:, :, 2] = plane_z_m
    return {
        "centers_rest_xy": centers_xy.reshape(nx_h, ny_h, 2),
        "boundary_rest_xyz": pts,
        "r_ap_m": float(r_ap),
        "pitch_m": float(pitch_m),
        "plane_z_m": float(plane_z_m),
    }


def embed_points_barycentric(
    pts_flat: np.ndarray,
    verts: np.ndarray,
    tets: np.ndarray,
    xs: np.ndarray,
    ys: np.ndarray,
    zs: np.ndarray,
    cell_to_tets: np.ndarray,
) -> dict[str, Any]:
    """Compute exact P1 tetrahedral barycentric embedding for arbitrary rest points."""
    nx, ny, nz = len(xs) - 1, len(ys) - 1, len(zs) - 1
    ix = np.clip(np.searchsorted(xs, pts_flat[:, 0], side="right") - 1, 0, nx - 1)
    iy = np.clip(np.searchsorted(ys, pts_flat[:, 1], side="right") - 1, 0, ny - 1)
    iz = np.clip(np.searchsorted(zs, pts_flat[:, 2], side="right") - 1, 0, nz - 1)

    n_pts = len(pts_flat)
    tet_ids = np.empty(n_pts, dtype=np.int32)
    bary = np.empty((n_pts, 4), dtype=np.float64)

    for p_idx in range(n_pts):
        p = pts_flat[p_idx]
        cand_tets = cell_to_tets[ix[p_idx], iy[p_idx], iz[p_idx]]
        best_min_b = -1e9
        best_tid = int(cand_tets[0])
        best_b = np.zeros(4, dtype=np.float64)
        for tid in cand_tets:
            tv = verts[tets[tid]]  # (4, 3)
            M = np.column_stack([tv[1] - tv[0], tv[2] - tv[0], tv[3] - tv[0]])
            b123 = np.linalg.solve(M, p - tv[0])
            b4 = np.array([1.0 - b123.sum(), b123[0], b123[1], b123[2]], dtype=np.float64)
            mb = float(np.min(b4))
            if mb > best_min_b:
                best_min_b = mb
                best_tid = int(tid)
                best_b = b4
        if best_min_b < -1e-9:
            raise RuntimeError(f"Point {p} outside enclosing cell tets: min_bary={best_min_b}")
        tet_ids[p_idx] = best_tid
        bary[p_idx] = best_b

    reconstructed = np.sum(verts[tets[tet_ids]] * bary[:, :, None], axis=1)
    max_rest_err = float(np.max(np.linalg.norm(reconstructed - pts_flat, axis=1)))
    return {"tet_ids": tet_ids, "bary": bary, "max_rest_err_m": max_rest_err}


def eval_embedded_points(cur_pos: np.ndarray, tets: np.ndarray, tet_ids: np.ndarray, bary: np.ndarray) -> np.ndarray:
    """Evaluate deformed 3D coordinates of embedded material points."""
    return np.sum(cur_pos[tets[tet_ids]] * bary[:, :, None], axis=1)


def rasterize_eulerian_grid(
    cur_pos: np.ndarray,
    top_tris: np.ndarray,
    grid_x: np.ndarray,
    grid_y: np.ndarray,
) -> dict[str, Any]:
    """Exact Eulerian indentation delta(x, y) = -z_def(x, y) on fixed grid + foldover check."""
    nx_g, ny_g = len(grid_x), len(grid_y)
    dx_g = float(grid_x[1] - grid_x[0])
    dy_g = float(grid_y[1] - grid_y[0])
    x0_g, y0_g = float(grid_x[0]), float(grid_y[0])

    z_max = np.full((nx_g, ny_g), -np.inf, dtype=np.float64)
    z_min = np.full((nx_g, ny_g), np.inf, dtype=np.float64)
    hit_count = np.zeros((nx_g, ny_g), dtype=np.int32)

    v = cur_pos[top_tris]  # (T, 3, 3)
    ax, ay, az = v[:, 0, 0], v[:, 0, 1], v[:, 0, 2]
    bx, by, bz = v[:, 1, 0], v[:, 1, 1], v[:, 1, 2]
    cx, cy, cz = v[:, 2, 0], v[:, 2, 1], v[:, 2, 2]

    area2 = (bx - ax) * (cy - ay) - (by - ay) * (cx - ax)
    inverted_tris = int(np.sum(area2 <= 0.0))

    for t in range(len(top_tris)):
        a2 = float(area2[t])
        if a2 <= 1e-18:
            continue
        tx0, tx1 = float(min(ax[t], bx[t], cx[t])), float(max(ax[t], bx[t], cx[t]))
        ty0, ty1 = float(min(ay[t], by[t], cy[t])), float(max(ay[t], by[t], cy[t]))
        i0 = max(0, int(math.floor((tx0 - x0_g) / dx_g - 1e-6)))
        i1 = min(nx_g - 1, int(math.ceil((tx1 - x0_g) / dx_g + 1e-6)))
        j0 = max(0, int(math.floor((ty0 - y0_g) / dy_g - 1e-6)))
        j1 = min(ny_g - 1, int(math.ceil((ty1 - y0_g) / dy_g + 1e-6)))
        if i1 < i0 or j1 < j0:
            continue
        px = grid_x[i0 : i1 + 1, None]
        py = grid_y[None, j0 : j1 + 1]
        w0 = ((bx[t] - px) * (cy[t] - py) - (by[t] - py) * (cx[t] - px)) / a2
        w1 = ((cx[t] - px) * (ay[t] - py) - (cy[t] - py) * (ax[t] - px)) / a2
        w2 = 1.0 - w0 - w1
        inside = (w0 >= -1e-9) & (w1 >= -1e-9) & (w2 >= -1e-9)
        if not np.any(inside):
            continue
        zt = w0 * az[t] + w1 * bz[t] + w2 * cz[t]
        sub_zmax = z_max[i0 : i1 + 1, j0 : j1 + 1]
        sub_zmin = z_min[i0 : i1 + 1, j0 : j1 + 1]
        sub_cnt = hit_count[i0 : i1 + 1, j0 : j1 + 1]
        sub_zmax[inside] = np.maximum(sub_zmax[inside], zt[inside])
        sub_zmin[inside] = np.minimum(sub_zmin[inside], zt[inside])
        sub_cnt[inside] += 1

    uncovered = int(np.sum(hit_count == 0))
    multi_fold = int(np.sum((hit_count > 1) & ((z_max - z_min) > 1e-5)))
    delta_grid = np.where(hit_count > 0, -z_max, 0.0)
    return {
        "delta_grid_m": delta_grid,
        "inverted_tris": inverted_tris,
        "multi_valued_foldovers": multi_fold,
        "foldover_count": inverted_tris + multi_fold,
        "uncovered_grid_points": uncovered,
    }


def _polygon_area_and_perim_2d(pts: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Vectorized shoelace area and perimeter for closed polygons (N, M, 2)."""
    nxt = np.roll(pts, -1, axis=1)
    cross = pts[:, :, 0] * nxt[:, :, 1] - pts[:, :, 1] * nxt[:, :, 0]
    area = 0.5 * np.abs(np.sum(cross, axis=1))
    seg = np.linalg.norm(nxt - pts, axis=2)
    perim = np.sum(seg, axis=1)
    return area, perim


def _polygon_area_normal_3d(pts: np.ndarray, centers: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """3D polygon area, area-weighted unit normal (+Z), and RMS nonplanarity for (N, M, 3)."""
    rel = pts - centers[:, None, :]
    rel_nxt = np.roll(rel, -1, axis=1)
    tri_vec = 0.5 * np.cross(rel, rel_nxt)  # (N, M, 3)
    area = np.sum(np.linalg.norm(tri_vec, axis=2), axis=1)
    net_vec = np.sum(tri_vec, axis=1)
    # Orient normal toward +Z
    flip = net_vec[:, 2] < 0.0
    if np.any(flip):
        net_vec[flip] *= -1.0
    norms = np.linalg.norm(net_vec, axis=1, keepdims=True)
    n_hat = net_vec / np.maximum(norms, 1e-30)
    orth = np.sum(rel * n_hat[:, None, :], axis=2)
    nonplanarity = np.sqrt(np.mean(orth * orth, axis=1))
    return area, n_hat, nonplanarity


def extract_aperture_features(
    X0: np.ndarray,
    Xt: np.ndarray,
    K: np.ndarray,
    image_size_px: tuple[int, int],
    cam_to_gel_bottom_m: float,
    gel_thickness_m: float = 0.007,
    r_ap_m: float = 0.00075,
    boundary_noise_px: float = 0.0,
    rng: np.random.Generator | None = None,
) -> dict[str, Any]:
    """Derive center-only and center-plus-shape features strictly from deformed aperture boundary points.

    X0, Xt have shape (256, M, 3) in Sensor coordinates (frame S, SI metres).
    """
    n_ap, m_pts, _ = X0.shape
    c0 = np.mean(X0, axis=1)  # (256, 3)
    ct = np.mean(Xt, axis=1)
    dc = (ct - c0) * 1e3  # mm: (256, 3)

    # 3D boundary shape features
    A0_3d, _, _ = _polygon_area_normal_3d(X0, c0)
    At_3d, n_hat, nonplan = _polygon_area_normal_3d(Xt, ct)
    dA3d_rel = (At_3d - A0_3d) / np.maximum(A0_3d, 1e-18)

    rel0 = X0 - c0[:, None, :]
    relt = Xt - ct[:, None, :]
    S0_3d = np.einsum("nmi,nmj->nij", rel0, rel0) / m_pts
    St_3d = np.einsum("nmi,nmj->nij", relt, relt) / m_pts
    dS_3d = (St_3d - S0_3d) / (r_ap_m * r_ap_m)
    feat_3d_shape = np.column_stack([
        dA3d_rel,
        n_hat[:, 0],
        n_hat[:, 1],
        dS_3d[:, 0, 0],
        dS_3d[:, 1, 1],
        dS_3d[:, 0, 1],
        nonplan / r_ap_m,
    ])  # (256, 7)

    # Ideal OpenCV pinhole projection (camera optical center at z_S = -(gel_thickness_m + cam_to_gel_bottom_m))
    z_cam_s = -(gel_thickness_m + cam_to_gel_bottom_m)
    fx, fy = float(K[0, 0]), float(K[1, 1])
    cx, cy = float(K[0, 2]), float(K[1, 2])
    Z0_cam = X0[:, :, 2] - z_cam_s
    Zt_cam = Xt[:, :, 2] - z_cam_s

    u0 = np.empty((n_ap, m_pts, 2), dtype=np.float64)
    u0[:, :, 0] = fx * (X0[:, :, 0] / Z0_cam) + cx
    u0[:, :, 1] = fy * (X0[:, :, 1] / Z0_cam) + cy

    ut = np.empty((n_ap, m_pts, 2), dtype=np.float64)
    ut[:, :, 0] = fx * (Xt[:, :, 0] / Zt_cam) + cx
    ut[:, :, 1] = fy * (Xt[:, :, 1] / Zt_cam) + cy
    if boundary_noise_px > 0.0 and rng is not None:
        ut = ut + rng.normal(0.0, boundary_noise_px, size=ut.shape)

    W, H = int(image_size_px[0]), int(image_size_px[1])
    out_of_fov = int(
        np.sum((ut[:, :, 0] < 0.0) | (ut[:, :, 0] >= W) | (ut[:, :, 1] < 0.0) | (ut[:, :, 1] >= H))
    )

    uc0 = np.mean(u0, axis=1)
    uct = np.mean(ut, axis=1)
    duv = uct - uc0  # px: (256, 2)

    A0_2d, P0_2d = _polygon_area_and_perim_2d(u0)
    At_2d, Pt_2d = _polygon_area_and_perim_2d(ut)
    dA2d_rel = (At_2d - A0_2d) / np.maximum(A0_2d, 1e-12)
    dP2d_rel = (Pt_2d - P0_2d) / np.maximum(P0_2d, 1e-12)

    ru0 = u0 - uc0[:, None, :]
    rut = ut - uct[:, None, :]
    S0_2d = np.einsum("nmi,nmj->nij", ru0, ru0) / m_pts
    St_2d = np.einsum("nmi,nmj->nij", rut, rut) / m_pts
    r0_px2 = np.maximum(0.5 * (S0_2d[:, 0, 0] + S0_2d[:, 1, 1]), 1e-9)
    dS_2d = (St_2d - S0_2d) / r0_px2[:, None, None]
    feat_2d_shape = np.column_stack([
        dA2d_rel,
        dP2d_rel,
        dS_2d[:, 0, 0],
        dS_2d[:, 1, 1],
        dS_2d[:, 0, 1],
    ])  # (256, 5)

    # Static camera rest ray slopes (rx, ry) and perspective depth proxy Z0 * (1 - 1/sqrt(1 + dA/A)) in mm
    rx = (uc0[:, 0] - cx) / fx
    ry = (uc0[:, 1] - cy) / fy
    Z0_center_mm = float(np.mean(Z0_cam) * 1e3)
    persp_dz_mm = Z0_center_mm * (1.0 - 1.0 / np.sqrt(np.maximum(1.0 + dA2d_rel, 0.1)))

    return {
        "c0_m": c0,
        "ct_m": ct,
        "u0_px": u0,
        "ut_px": ut,
        "uc0_px": uc0,
        "uct_px": uct,
        "3D_center": dc,
        "3D_center_plus_shape": np.hstack([dc, feat_3d_shape]),
        "2D_center": duv,
        "2D_center_plus_shape": np.hstack([duv, feat_2d_shape]),
        "ray_slopes": np.column_stack([rx, ry]),
        "dA2d_rel": dA2d_rel,
        "persp_dz_mm": persp_dz_mm,
        "out_of_fov_count": out_of_fov,
    }
