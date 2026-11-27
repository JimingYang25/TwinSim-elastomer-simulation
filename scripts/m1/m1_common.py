"""Shared mesh, constitutive, analytical Hertz/Dimitriadis, and pyuipc helper functions for M1."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import uipc  # type: ignore
from uipc import constitution as C  # type: ignore
from uipc import core  # type: ignore
from uipc import geometry as G  # type: ignore


def snh_moduli_for_target(E_target: float, nu_target: float) -> dict[str, float]:
    """Compute pyuipc ElasticModuli inputs so small-strain response matches target (E, nu).

    pyuipc StableNeoHookean maps (mu_in, lam_in) -> (mu_s = 4/3 mu_in, lam_s = lam_in + 5/6 mu_in),
    giving small-strain Lame constants (mu_eff = mu_s = 4/3 mu_in, lam_eff = lam_s - mu_s = lam_in - 0.5 mu_in).
    Inverting this yields mu_in = 0.75 * mu_t, lam_in = lam_t + 0.375 * mu_t.
    """
    mu_t = E_target / (2.0 * (1.0 + nu_target))
    lam_t = E_target * nu_target / ((1.0 + nu_target) * (1.0 - 2.0 * nu_target))
    mu_in = 0.75 * mu_t
    lam_in = lam_t + 0.375 * mu_t
    mu_s = (4.0 / 3.0) * mu_in
    lam_s = lam_in + (5.0 / 6.0) * mu_in
    return {
        "E_target": float(E_target),
        "nu_target": float(nu_target),
        "mu_target": float(mu_t),
        "lam_target": float(lam_t),
        "mu_in": float(mu_in),
        "lam_in": float(lam_in),
        "mu_s": float(mu_s),
        "lam_s": float(lam_s),
    }


def graded_1d_symmetric(half_core: float, n_core_half: int, total_half: float, n_out: int) -> np.ndarray:
    """Symmetric 1D coordinates: uniform inside [-half_core, +half_core], geometrically graded outside."""
    core_pos = np.linspace(0.0, half_core, n_core_half + 1, dtype=np.float64)
    if n_out <= 0 or total_half <= half_core:
        pos = core_pos
    else:
        dx0 = half_core / n_core_half
        rem = total_half - half_core
        lo, hi = 1.0, 5.0
        for _ in range(70):
            mid = 0.5 * (lo + hi)
            s = sum(mid**k for k in range(1, n_out + 1))
            if s * dx0 < rem:
                lo = mid
            else:
                hi = mid
        r = 0.5 * (lo + hi)
        out = [half_core]
        for k in range(1, n_out + 1):
            out.append(out[-1] + dx0 * (r**k))
        out[-1] = total_half
        pos = np.concatenate([core_pos, np.asarray(out[1:], dtype=np.float64)])
    return np.concatenate([-pos[:0:-1], pos])


def graded_z_depth(core_depth: float, n_core: int, total_depth: float, n_out: int) -> np.ndarray:
    """Z coordinates from -total_depth up to 0.0: uniform inside [-core_depth, 0], graded below."""
    core = np.linspace(0.0, core_depth, n_core + 1, dtype=np.float64)
    if n_out <= 0 or total_depth <= core_depth:
        depths = core
    else:
        dz0 = core_depth / n_core
        rem = total_depth - core_depth
        lo, hi = 1.0, 5.0
        for _ in range(70):
            mid = 0.5 * (lo + hi)
            s = sum(mid**k for k in range(1, n_out + 1))
            if s * dz0 < rem:
                lo = mid
            else:
                hi = mid
        r = 0.5 * (lo + hi)
        out = [core_depth]
        for k in range(1, n_out + 1):
            out.append(out[-1] + dz0 * (r**k))
        out[-1] = total_depth
        depths = np.concatenate([core, np.asarray(out[1:], dtype=np.float64)])
    return -depths[::-1]


def build_alt5_tet_mesh_from_axes(xs: np.ndarray, ys: np.ndarray, zs: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Build a symmetric alternating-5-tet decomposition on tensor-product axes with positive volumes."""
    nx, ny, nz = len(xs) - 1, len(ys) - 1, len(zs) - 1
    gx, gy, gz = np.meshgrid(xs, ys, zs, indexing="ij")
    verts = np.stack([gx, gy, gz], axis=-1).reshape(-1, 3)

    ii, jj, kk = np.meshgrid(np.arange(nx), np.arange(ny), np.arange(nz), indexing="ij")
    ii, jj, kk = ii.ravel(), jj.ravel(), kk.ravel()

    def vid(i: np.ndarray, j: np.ndarray, k: np.ndarray) -> np.ndarray:
        return (i * (ny + 1) + j) * (nz + 1) + k

    v000 = vid(ii, jj, kk)
    v100 = vid(ii + 1, jj, kk)
    v010 = vid(ii, jj + 1, kk)
    v110 = vid(ii + 1, jj + 1, kk)
    v001 = vid(ii, jj, kk + 1)
    v101 = vid(ii + 1, jj, kk + 1)
    v011 = vid(ii, jj + 1, kk + 1)
    v111 = vid(ii + 1, jj + 1, kk + 1)

    even = ((ii + jj + kk) % 2) == 0
    t_even = np.stack(
        [
            np.stack([v000, v100, v110, v101], axis=1),
            np.stack([v000, v110, v010, v011], axis=1),
            np.stack([v000, v001, v101, v011], axis=1),
            np.stack([v111, v110, v101, v011], axis=1),
            np.stack([v000, v110, v101, v011], axis=1),
        ],
        axis=1,
    )[even].reshape(-1, 4)

    t_odd = np.stack(
        [
            np.stack([v100, v110, v010, v111], axis=1),
            np.stack([v000, v100, v010, v001], axis=1),
            np.stack([v100, v101, v111, v001], axis=1),
            np.stack([v010, v111, v011, v001], axis=1),
            np.stack([v100, v010, v111, v001], axis=1),
        ],
        axis=1,
    )[~even].reshape(-1, 4)

    ts = np.concatenate([t_even, t_odd], axis=0).astype(np.int32)
    p0 = verts[ts[:, 0]]
    vols = (
        np.linalg.det(
            np.stack([verts[ts[:, 1]] - p0, verts[ts[:, 2]] - p0, verts[ts[:, 3]] - p0], axis=2)
        )
        / 6.0
    )
    neg = vols < 0.0
    if np.any(neg):
        ts[neg, 2], ts[neg, 3] = ts[neg, 3], ts[neg, 2]
        p0 = verts[ts[:, 0]]
        vols = (
            np.linalg.det(
                np.stack([verts[ts[:, 1]] - p0, verts[ts[:, 2]] - p0, verts[ts[:, 3]] - p0], axis=2)
            )
            / 6.0
        )
    if not np.all(vols > 0.0):
        raise AssertionError(f"Non-positive tet volumes: min={vols.min()}")
    return verts, ts


def build_icosphere(radius_m: float, center_m: tuple[float, float, float], subdiv: int = 3) -> tuple[np.ndarray, np.ndarray]:
    """Build closed outward-oriented icosphere with vertex 0 aligned to bottom pole (0, 0, -R)."""
    t = (1.0 + math.sqrt(5.0)) / 2.0
    v = np.array(
        [
            [-1, t, 0], [1, t, 0], [-1, -t, 0], [1, -t, 0],
            [0, -1, t], [0, 1, t], [0, -1, -t], [0, 1, -t],
            [t, 0, -1], [t, 0, 1], [-t, 0, -1], [-t, 0, 1],
        ],
        dtype=np.float64,
    )
    v /= np.linalg.norm(v, axis=1, keepdims=True)
    # Rotate v[0] onto (0, 0, -1)
    a = v[0]
    b = np.array([0.0, 0.0, -1.0], dtype=np.float64)
    axis = np.cross(a, b)
    s = float(np.linalg.norm(axis))
    c = float(np.dot(a, b))
    k_mat = np.array(
        [[0.0, -axis[2], axis[1]], [axis[2], 0.0, -axis[0]], [-axis[1], axis[0], 0.0]],
        dtype=np.float64,
    )
    rot = np.eye(3) + k_mat + (k_mat @ k_mat) * ((1.0 - c) / (s * s + 1e-30))
    v = v @ rot.T

    f = np.array(
        [
            [0, 11, 5], [0, 5, 1], [0, 1, 7], [0, 7, 10], [0, 10, 11],
            [1, 5, 9], [5, 11, 4], [11, 10, 2], [10, 7, 6], [7, 1, 8],
            [3, 9, 4], [3, 4, 2], [3, 2, 6], [3, 6, 8], [3, 8, 9],
            [4, 9, 5], [2, 4, 11], [6, 2, 10], [8, 6, 7], [9, 8, 1],
        ],
        dtype=np.int32,
    )

    for _ in range(subdiv):
        mid_cache: dict[tuple[int, int], int] = {}
        v_list = v.tolist()

        def mid(i: int, j: int) -> int:
            key = (min(i, j), max(i, j))
            if key not in mid_cache:
                p = 0.5 * (np.asarray(v_list[i]) + np.asarray(v_list[j]))
                p /= np.linalg.norm(p)
                mid_cache[key] = len(v_list)
                v_list.append(p.tolist())
            return mid_cache[key]

        nf: list[list[int]] = []
        for ia, ib, ic in f:
            ab, bc, ca = mid(int(ia), int(ib)), mid(int(ib), int(ic)), mid(int(ic), int(ia))
            nf.extend([[int(ia), ab, ca], [int(ib), bc, ab], [int(ic), ca, bc], [ab, bc, ca]])
        v = np.asarray(v_list, dtype=np.float64)
        f = np.asarray(nf, dtype=np.int32)

    # Ensure outward winding
    p0 = v[f[:, 0]]
    fn = np.cross(v[f[:, 1]] - p0, v[f[:, 2]] - p0)
    flip = np.sum(fn * p0, axis=1) < 0.0
    f[flip, 1], f[flip, 2] = f[flip, 2], f[flip, 1]

    verts = v * radius_m + np.asarray(center_m, dtype=np.float64)
    return verts, f


def point_to_convex_trimesh_signed_gap(
    pts: np.ndarray,
    tri_v: np.ndarray,
    tri_f: np.ndarray,
    center: np.ndarray,
) -> float:
    """Minimum half-space signed clearance from points to a closed convex polyhedron (> 0 iff strictly outside)."""
    if len(pts) == 0:
        return float("inf")
    v0 = tri_v[tri_f[:, 0]]
    v1 = tri_v[tri_f[:, 1]]
    v2 = tri_v[tri_f[:, 2]]
    fn = np.cross(v1 - v0, v2 - v0)
    norms = np.linalg.norm(fn, axis=1, keepdims=True)
    fn = fn / np.maximum(norms, 1e-30)
    flip = np.sum(fn * (v0 - center[None, :]), axis=1) < 0.0
    if np.any(flip):
        fn[flip] *= -1.0
    d_plane = np.sum(fn * v0, axis=1)
    hs = pts @ fn.T - d_plane[None, :]
    return float(np.min(np.max(hs, axis=1)))


def build_box_trimesh(size_m: tuple[float, float, float], center_m: tuple[float, float, float]) -> tuple[np.ndarray, np.ndarray]:
    hx, hy, hz = size_m[0] / 2.0, size_m[1] / 2.0, size_m[2] / 2.0
    cx, cy, cz = center_m
    verts = np.array(
        [
            [cx - hx, cy - hy, cz - hz],
            [cx + hx, cy - hy, cz - hz],
            [cx + hx, cy + hy, cz - hz],
            [cx - hx, cy + hy, cz - hz],
            [cx - hx, cy - hy, cz + hz],
            [cx + hx, cy - hy, cz + hz],
            [cx + hx, cy + hy, cz + hz],
            [cx - hx, cy + hy, cz + hz],
        ],
        dtype=np.float64,
    )
    tris = np.array(
        [
            [0, 2, 1], [0, 3, 2],
            [4, 5, 6], [4, 6, 7],
            [0, 1, 5], [0, 5, 4],
            [2, 3, 7], [2, 7, 6],
            [0, 4, 7], [0, 7, 3],
            [1, 2, 6], [1, 6, 5],
        ],
        dtype=np.int32,
    )
    return verts, tris


def precompute_tet_rest(rest_pos: np.ndarray, tets: np.ndarray, density: float) -> dict[str, Any]:
    """Precompute Dm^{-1}, rest volumes, and lumped nodal masses for fast per-step FEM checks."""
    p0 = rest_pos[tets[:, 0]]
    dm = np.stack(
        [rest_pos[tets[:, 1]] - p0, rest_pos[tets[:, 2]] - p0, rest_pos[tets[:, 3]] - p0],
        axis=2,
    )  # (M, 3, 3)
    v0 = np.linalg.det(dm) / 6.0
    dm_inv = np.linalg.inv(dm)
    dm_inv_t = np.swapaxes(dm_inv, 1, 2)

    nodal_mass = np.zeros(rest_pos.shape[0], dtype=np.float64)
    elem_node_m = 0.25 * density * v0
    for c in range(4):
        np.add.at(nodal_mass, tets[:, c], elem_node_m)

    return {
        "v0": v0,
        "dm_inv": dm_inv,
        "dm_inv_t": dm_inv_t,
        "nodal_mass": nodal_mass,
    }


def evaluate_snh_state(
    cur_pos: np.ndarray,
    tets: np.ndarray,
    rest_data: dict[str, Any],
    mu_s: float,
    lam_s: float,
) -> dict[str, Any]:
    """Evaluate exact StableNeoHookean energy, min/max tet J, and nodal internal forces f_int = -dW/dx."""
    p0 = cur_pos[tets[:, 0]]
    ds = np.stack(
        [cur_pos[tets[:, 1]] - p0, cur_pos[tets[:, 2]] - p0, cur_pos[tets[:, 3]] - p0],
        axis=2,
    )
    F = ds @ rest_data["dm_inv"]  # (M, 3, 3)
    J = np.linalg.det(F)
    min_j = float(np.min(J))
    max_j = float(np.max(J))

    ic = np.sum(F * F, axis=(1, 2))
    psi = 0.5 * mu_s * (ic - 3.0) - mu_s * (J - 1.0) + 0.5 * lam_s * ((J - 1.0) ** 2)
    e_elastic = float(np.sum(rest_data["v0"] * psi))

    f_inv_t = np.swapaxes(np.linalg.inv(F), 1, 2)
    P = mu_s * F + ((lam_s * (J - 1.0) - mu_s) * J)[:, None, None] * f_inv_t
    H = (rest_data["v0"][:, None, None] * P) @ rest_data["dm_inv_t"]  # (M, 3, 3)

    grad_w = np.zeros_like(cur_pos)
    g1 = H[:, :, 0]
    g2 = H[:, :, 1]
    g3 = H[:, :, 2]
    g0 = -(g1 + g2 + g3)
    np.add.at(grad_w, tets[:, 0], g0)
    np.add.at(grad_w, tets[:, 1], g1)
    np.add.at(grad_w, tets[:, 2], g2)
    np.add.at(grad_w, tets[:, 3], g3)

    return {
        "e_elastic": e_elastic,
        "min_J": min_j,
        "max_J": max_j,
        "f_int": -grad_w,
        "grad_W": grad_w,
    }


def extract_contact_forces(
    world: uipc.World,
    dt_s: float,
    gel_range: tuple[int, int],
    ind_range: tuple[int, int],
) -> dict[str, Any]:
    """Extract ContactSystemFeature contact_gradient partitioned by gel vs indenter global vertex IDs."""
    csf = world.features().find(core.ContactSystemFeature)
    g0, g1 = gel_range
    i0, i1 = ind_range

    gel_n = np.zeros(3, dtype=np.float64)
    gel_f = np.zeros(3, dtype=np.float64)
    ind_n = np.zeros(3, dtype=np.float64)
    ind_f = np.zeros(3, dtype=np.float64)
    gel_vertex_grad = np.zeros((g1 - g0, 3), dtype=np.float64)
    unassigned = 0
    total_entries = 0
    per_type: dict[str, Any] = {}

    inv_dt2 = 1.0 / (dt_s * dt_s)
    for pt in csf.contact_primitive_types():
        geom = G.Geometry()
        csf.contact_gradient(pt, geom)
        i_slot = geom.instances().find("i")
        gr_slot = geom.instances().find("grad")
        if i_slot is None or gr_slot is None or i_slot.size() == 0:
            per_type[pt] = {"count": 0}
            continue
        idx = uipc.view(i_slot).reshape(-1)
        gr = uipc.view(gr_slot).reshape(-1, 3)
        total_entries += int(len(idx))

        mg = (idx >= g0) & (idx < g1)
        mi = (idx >= i0) & (idx < i1)
        unassigned += int(np.sum(~(mg | mi)))

        sg = gr[mg].sum(axis=0)
        si = gr[mi].sum(axis=0)
        if np.any(mg):
            np.add.at(gel_vertex_grad, idx[mg] - g0, gr[mg])

        if pt.endswith("+N"):
            gel_n += sg
            ind_n += si
        elif pt.endswith("+F"):
            gel_f += sg
            ind_f += si
        per_type[pt] = {
            "count": int(len(idx)),
            "gel_force": [float(-x * inv_dt2) for x in sg],
            "ind_force": [float(-x * inv_dt2) for x in si],
        }

    gel_tot_grad = gel_n + gel_f
    ind_tot_grad = ind_n + ind_f
    return {
        "total_entries": total_entries,
        "unassigned_vertices": unassigned,
        "per_type": per_type,
        "gel_force_normal_N": (-gel_n * inv_dt2),
        "gel_force_friction_N": (-gel_f * inv_dt2),
        "gel_force_total_N": (-gel_tot_grad * inv_dt2),
        "ind_force_normal_N": (-ind_n * inv_dt2),
        "ind_force_friction_N": (-ind_f * inv_dt2),
        "ind_force_total_N": (-ind_tot_grad * inv_dt2),
        "gel_vertex_force_N": (-gel_vertex_grad * inv_dt2),
        "action_reaction_residual_N": float(np.linalg.norm(-(gel_tot_grad + ind_tot_grad) * inv_dt2)),
    }


def make_option_a_scene_config(sol_cfg: dict[str, Any]) -> dict[str, Any]:
    """Create pyuipc Scene config inheriting Option A strict solver settings."""
    cfg = uipc.Scene.default_config()
    cfg["dt"] = float(sol_cfg["dt_s"]["value"])
    grav = [float(x) for x in sol_cfg["gravity_m_s2"]["value"]]
    cfg["gravity"] = [[grav[0]], [grav[1]], [grav[2]]]
    cfg["contact"]["d_hat"] = float(sol_cfg["d_hat_m"]["value"])
    cfg["contact"]["friction"]["enable"] = int(sol_cfg.get("friction_enable", {}).get("value", 1))
    if "contact_eps_velocity_m_s" in sol_cfg:
        cfg["contact"]["eps_velocity"] = float(sol_cfg["contact_eps_velocity_m_s"]["value"])
    cfg["newton"]["velocity_tol"] = float(sol_cfg["newton_velocity_tol_m_s"]["value"])
    cfg["newton"]["velocity_tol_relative"] = float(sol_cfg["newton_velocity_tol_relative"]["value"])
    cfg["newton"]["semi_implicit"]["enable"] = int(sol_cfg["newton_semi_implicit_enable"]["value"])
    cfg["linear_system"]["tol_rate"] = float(sol_cfg["linear_tol_rate"]["value"])
    cfg["extras"]["strict_mode"]["enable"] = int(sol_cfg["strict_mode_enable"]["value"])
    return cfg


def hertz_sphere_force(E: float, nu: float, R: float, delta: float) -> float:
    if delta <= 0.0:
        return 0.0
    e_star = E / (1.0 - nu * nu)
    return (4.0 / 3.0) * e_star * math.sqrt(R) * (delta ** 1.5)


def hertz_sphere_radius(R: float, delta: float) -> float:
    return math.sqrt(R * delta) if delta > 0.0 else 0.0


def hertz_surface_displacement(r: np.ndarray, R: float, delta: float) -> np.ndarray:
    """Analytical Hertz normal inward displacement w(r) >= 0 on half-space z=0 (Sneddon / Johnson)."""
    if delta <= 0.0:
        return np.zeros_like(r, dtype=np.float64)
    a = math.sqrt(R * delta)
    w = np.zeros_like(r, dtype=np.float64)
    inside = r <= a
    w[inside] = delta - (r[inside] ** 2) / (2.0 * R)
    outside = ~inside
    ro = r[outside]
    w[outside] = (
        (2.0 * a * a - ro * ro) * np.arcsin(a / ro) + a * np.sqrt(np.maximum(ro * ro - a * a, 0.0))
    ) / (math.pi * R)
    return w


def dimitriadis_bonded_force(E: float, nu: float, R: float, h: float, delta: float) -> float:
    """Dimitriadis et al. (2002) bonded finite-thickness correction to Hertz spherical indentation."""
    if delta <= 0.0:
        return 0.0
    f_h = hertz_sphere_force(E, nu, R, delta)
    chi = math.sqrt(R * delta) / h
    alpha0 = -(1.2876 - 1.4678 * nu + 1.3442 * nu * nu) / (1.0 - nu)
    beta0 = (0.6387 - 1.0277 * nu + 1.5164 * nu * nu) / (1.0 - nu)
    corr = (
        1.0
        - (2.0 * alpha0 / math.pi) * chi
        + (4.0 * alpha0 * alpha0 / (math.pi ** 2)) * (chi ** 2)
        - (8.0 / (math.pi ** 3)) * (alpha0 ** 3 + (4.0 * math.pi ** 2 / 15.0) * beta0) * (chi ** 3)
        + (16.0 * alpha0 / (math.pi ** 4)) * (alpha0 ** 3 + (3.0 * math.pi ** 2 / 5.0) * beta0) * (chi ** 4)
    )
    return f_h * corr
