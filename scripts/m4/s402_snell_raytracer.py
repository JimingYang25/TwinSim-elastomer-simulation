"""Stage s402: Independent pure-NumPy/OpenCV geometric Snell ray tracer (ZERO Blender imports)."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

M4_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(M4_DIR))
from m4_common import (  # noqa: E402
    load_m4_config_and_calib,
    project_points_pinhole,
    project_points_through_flat_slabs,
    refract_vector,
    undistorted_rays_in_sensor_frame,
)


class UniformXYGridMesh:
    """Fast vectorized 2D XY grid-binned Möller–Trumbore ray-triangle intersector for quasi-planar/compact meshes."""

    def __init__(self, verts: np.ndarray, tris: np.ndarray, x_min: float, x_max: float, y_min: float, y_max: float, n_cells: int = 48) -> None:
        self.verts = verts.astype(np.float64)
        self.tris = tris.astype(np.int32)
        self.v0 = self.verts[self.tris[:, 0]]
        self.v1 = self.verts[self.tris[:, 1]]
        self.v2 = self.verts[self.tris[:, 2]]
        self.e1 = self.v1 - self.v0
        self.e2 = self.v2 - self.v0
        fn = np.cross(self.e1, self.e2)
        self.normals = fn / np.maximum(np.linalg.norm(fn, axis=1, keepdims=True), 1e-15)
        vn = np.zeros_like(self.verts)
        np.add.at(vn, self.tris[:, 0], fn)
        np.add.at(vn, self.tris[:, 1], fn)
        np.add.at(vn, self.tris[:, 2], fn)
        self.v_normals = vn / np.maximum(np.linalg.norm(vn, axis=1, keepdims=True), 1e-15)

        self.x_min, self.x_max = float(x_min), float(x_max)
        self.y_min, self.y_max = float(y_min), float(y_max)
        self.n_cells = int(n_cells)
        self.dx = (self.x_max - self.x_min) / self.n_cells
        self.dy = (self.y_max - self.y_min) / self.n_cells

        tx_min = np.minimum(np.minimum(self.v0[:, 0], self.v1[:, 0]), self.v2[:, 0])
        tx_max = np.maximum(np.maximum(self.v0[:, 0], self.v1[:, 0]), self.v2[:, 0])
        ty_min = np.minimum(np.minimum(self.v0[:, 1], self.v1[:, 1]), self.v2[:, 1])
        ty_max = np.maximum(np.maximum(self.v0[:, 1], self.v1[:, 1]), self.v2[:, 1])

        ix0 = np.clip(np.floor((tx_min - self.x_min) / self.dx).astype(np.int32), 0, n_cells - 1)
        ix1 = np.clip(np.floor((tx_max - self.x_min) / self.dx).astype(np.int32), 0, n_cells - 1)
        iy0 = np.clip(np.floor((ty_min - self.y_min) / self.dy).astype(np.int32), 0, n_cells - 1)
        iy1 = np.clip(np.floor((ty_max - self.y_min) / self.dy).astype(np.int32), 0, n_cells - 1)

        bins: list[list[int]] = [[] for _ in range(n_cells * n_cells)]
        for ti in range(len(self.tris)):
            for cx in range(int(ix0[ti]), int(ix1[ti]) + 1):
                for cy in range(int(iy0[ti]), int(iy1[ti]) + 1):
                    bins[cx * n_cells + cy].append(ti)

        self.bin_arr = [np.asarray(b, dtype=np.int32) for b in bins]
        self.z_min = float(np.min(self.verts[:, 2])) - 1e-4
        self.z_max = float(np.max(self.verts[:, 2])) + 1e-4

    def intersect_rays(self, orig: np.ndarray, dirs: np.ndarray, ray_idx: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """
        Intersect rays (M, 3) orig, dirs starting just below z_min (or generic slab) against XY-binned tris.
        Returns (hit_mask (M,), t_hit (M,), tri_idx (M,), smooth_normal (M, 3)).
        """
        m = len(ray_idx)
        hit = np.zeros(m, dtype=bool)
        best_t = np.full(m, np.inf, dtype=np.float64)
        best_tri = np.full(m, -1, dtype=np.int32)
        best_uv = np.zeros((m, 2), dtype=np.float64)
        best_n = np.zeros((m, 3), dtype=np.float64)
        if m == 0:
            return hit, best_t, best_tri, best_n

        o = orig[ray_idx]
        d = dirs[ray_idx]
        dz = np.where(np.abs(d[:, 2]) > 1e-9, d[:, 2], 1e-9)
        t_lo = (self.z_min - o[:, 2]) / dz
        t_hi = (self.z_max - o[:, 2]) / dz
        px0 = o[:, 0] + np.minimum(t_lo, t_hi) * d[:, 0]
        px1 = o[:, 0] + np.maximum(t_lo, t_hi) * d[:, 0]
        py0 = o[:, 1] + np.minimum(t_lo, t_hi) * d[:, 1]
        py1 = o[:, 1] + np.maximum(t_lo, t_hi) * d[:, 1]

        cx0 = np.clip(np.floor((np.minimum(px0, px1) - self.x_min) / self.dx).astype(np.int32), 0, self.n_cells - 1)
        cx1 = np.clip(np.floor((np.maximum(px0, px1) - self.x_min) / self.dx).astype(np.int32), 0, self.n_cells - 1)
        cy0 = np.clip(np.floor((np.minimum(py0, py1) - self.y_min) / self.dy).astype(np.int32), 0, self.n_cells - 1)
        cy1 = np.clip(np.floor((np.maximum(py0, py1) - self.y_min) / self.dy).astype(np.int32), 0, self.n_cells - 1)

        # Group rays by their primary spanned cells; fast for single-cell or few-cell span
        ray_cells: dict[int, list[int]] = {}
        for i in range(m):
            for cx in range(int(cx0[i]), int(cx1[i]) + 1):
                for cy in range(int(cy0[i]), int(cy1[i]) + 1):
                    ray_cells.setdefault(cx * self.n_cells + cy, []).append(i)

        eps = 1e-9
        for cell_id, rlist in ray_cells.items():
            t_cand = self.bin_arr[cell_id]
            if len(t_cand) == 0:
                continue
            r_sub = np.asarray(rlist, dtype=np.int32)
            # Vectorized Möller-Trumbore over (len(r_sub), len(t_cand))
            or_ = o[r_sub][:, None, :]
            dr_ = d[r_sub][:, None, :]
            v0_ = self.v0[t_cand][None, :, :]
            e1_ = self.e1[t_cand][None, :, :]
            e2_ = self.e2[t_cand][None, :, :]

            pvec = np.cross(dr_, e2_)
            det = np.sum(e1_ * pvec, axis=-1)
            valid = np.abs(det) > 1e-13
            inv_det = np.where(valid, 1.0 / np.where(valid, det, 1.0), 0.0)
            tvec = or_ - v0_
            u = np.sum(tvec * pvec, axis=-1) * inv_det
            valid &= (u >= -eps) & (u <= 1.0 + eps)
            qvec = np.cross(tvec, e1_)
            v = np.sum(dr_ * qvec, axis=-1) * inv_det
            valid &= (v >= -eps) & (u + v <= 1.0 + eps)
            t = np.sum(e2_ * qvec, axis=-1) * inv_det
            valid &= t > 1e-7

            t_masked = np.where(valid, t, np.inf)
            loc_idx = np.argmin(t_masked, axis=1)
            loc_t = t_masked[np.arange(len(r_sub)), loc_idx]
            better = loc_t < best_t[r_sub]
            if np.any(better):
                upd_r = r_sub[better]
                ri = np.arange(len(r_sub))[better]
                ti_b = loc_idx[better]
                best_t[upd_r] = loc_t[better]
                best_tri[upd_r] = t_cand[ti_b]
                best_uv[upd_r, 0] = u[ri, ti_b]
                best_uv[upd_r, 1] = v[ri, ti_b]
                hit[upd_r] = True

        if np.any(hit):
            ht = best_tri[hit]
            bu = best_uv[hit, 0:1]
            bv = best_uv[hit, 1:2]
            bw = 1.0 - bu - bv
            sn = bw * self.v_normals[self.tris[ht, 0]] + bu * self.v_normals[self.tris[ht, 1]] + bv * self.v_normals[self.tris[ht, 2]]
            sn /= np.maximum(np.linalg.norm(sn, axis=1, keepdims=True), 1e-15)
            best_n[hit] = sn

        return hit, best_t, best_tri, best_n


def trace_deformed_optical_scene(
    cfg: dict[str, Any],
    K: np.ndarray,
    dist: np.ndarray,
    W: int,
    H: int,
    scene_npz: Path,
    frame_mode: str = "deformed",
) -> dict[str, Any]:
    """Run independent geometric Snell ray trace across all W*H distorted OpenCV camera pixels."""
    t0 = time.perf_counter()
    d = np.load(scene_npz)
    if frame_mode == "deformed":
        verts = d["verts_def"]
        ind_verts = d["indenter_verts_def"]
    else:
        verts = d["verts_rest"]
        ind_verts = d["indenter_verts_rest"]

    gel_top_tris = d["gel_top_tris"].astype(np.int32)
    film_tris = d["film_tris"].astype(np.int32)
    ind_tris = d["indenter_tris"].astype(np.int32)
    hole_nodes_bot = d["hole_nodes_bot"].astype(np.int32)
    hole_nodes_top = d["hole_nodes_top"].astype(np.int32)

    z_cam = float(cfg["camera"]["z_cam_m"]["value"])
    n_pmma = float(cfg["optical_stack"]["pmma_ior"]["value"])
    n_gel = float(cfg["optical_stack"]["gel_ior"]["value"])
    z_pmma_bot, z_gel_bot = [float(x) for x in cfg["optical_stack"]["pmma_z_range_m"]["value"]]
    z_gel_top = 0.0

    # 1. Camera rays in Sensor frame S
    n_rays = W * H
    dirs0 = undistorted_rays_in_sensor_frame(K, dist, W, H)  # (N, 3)
    orig0 = np.tile(np.array([[0.0, 0.0, z_cam]], dtype=np.float64), (n_rays, 1))

    # 2. Interface 1: Air (1.0) -> PMMA (n_pmma) at z = z_pmma_bot (-9 mm)
    t1 = (z_pmma_bot - orig0[:, 2]) / dirs0[:, 2]
    p1 = orig0 + t1[:, None] * dirs0
    n_down = np.tile(np.array([[0.0, 0.0, -1.0]], dtype=np.float64), (n_rays, 1))
    dirs1, tir1 = refract_vector(dirs0, n_down, 1.0 / n_pmma)

    # 3. Interface 2: PMMA (n_pmma) -> Silicone Gel (n_gel) at z = z_gel_bot (-7 mm)
    t2 = (z_gel_bot - p1[:, 2]) / np.where(dirs1[:, 2] > 1e-9, dirs1[:, 2], 1e-9)
    p2 = p1 + t2[:, None] * dirs1
    dirs2, tir2 = refract_vector(dirs1, n_down, n_pmma / n_gel)
    active = (~tir1) & (~tir2)

    # Reject rays outside the 40x40 mm silicone/housing block at either PMMA surface
    in_pad = (
        (np.abs(p1[:, 0]) <= 0.020) & (np.abs(p1[:, 1]) <= 0.020)
        & (np.abs(p2[:, 0]) <= 0.020) & (np.abs(p2[:, 1]) <= 0.020)
    )
    active_idx = np.where(active & in_pad)[0]

    # 4. Ray-trace perforated film mesh
    film_grid = UniformXYGridMesh(verts, film_tris, -0.0205, 0.0205, -0.0205, 0.0205, n_cells=64)
    hit_film, t_film, _, _ = film_grid.intersect_rays(p2, dirs2, active_idx)

    # Check wall exit between z=-7mm and z=0mm / aperture pass
    label = np.full(n_rays, 2, dtype=np.uint8)  # Default 2: opaque housing/film outside pad
    label[~in_pad] = 2
    ap_id = np.zeros(n_rays, dtype=np.int32)
    xyz = np.full((n_rays, 3), np.nan, dtype=np.float64)
    depth = np.full(n_rays, np.nan, dtype=np.float64)
    normal = np.full((n_rays, 3), np.nan, dtype=np.float64)

    pass_film_idx = active_idx[~hit_film]
    # Assign aperture_id (1..256) by nearest hole center at film mid-plane (~z = -2 mm)
    hole_bot_pts = verts[hole_nodes_bot]
    hole_top_pts = verts[hole_nodes_top]
    hole_mid_c = 0.5 * (hole_bot_pts.mean(axis=1) + hole_top_pts.mean(axis=1))  # (256, 3)

    t_mid = (hole_mid_c[:, 2].mean() - p2[pass_film_idx, 2]) / np.maximum(dirs2[pass_film_idx, 2], 1e-9)
    p_mid = p2[pass_film_idx] + t_mid[:, None] * dirs2[pass_film_idx]
    d2 = np.sum((p_mid[:, None, :2] - hole_mid_c[None, :, :2]) ** 2, axis=-1)
    best_h = np.argmin(d2, axis=1)
    # Second pass using each matched hole's local deflected z
    t_mid2 = (hole_mid_c[best_h, 2] - p2[pass_film_idx, 2]) / np.maximum(dirs2[pass_film_idx, 2], 1e-9)
    p_mid2 = p2[pass_film_idx] + t_mid2[:, None] * dirs2[pass_film_idx]
    d2 = np.sum((p_mid2[:, None, :2] - hole_mid_c[None, :, :2]) ** 2, axis=-1)
    best_h = np.argmin(d2, axis=1)
    best_r = np.sqrt(d2[np.arange(len(pass_film_idx)), best_h])
    ap_id[pass_film_idx[best_r <= 0.0010]] = best_h[best_r <= 0.0010] + 1

    # Check if ray hits outer 40x40 housing side walls before top surface
    top_grid = UniformXYGridMesh(verts, gel_top_tris, -0.0205, 0.0205, -0.0205, 0.0205, n_cells=48)
    hit_top, t_top, tri_top, _ = top_grid.intersect_rays(p2, dirs2, pass_film_idx)
    p_top = p2[pass_film_idx] + np.where(hit_top, t_top, 0.0)[:, None] * dirs2[pass_film_idx]
    valid_top_mask = hit_top & (np.abs(p_top[:, 0]) < 0.01999) & (np.abs(p_top[:, 1]) < 0.01999)

    top_ray_idx = pass_film_idx[valid_top_mask]
    n_top_surf = top_grid.normals[tri_top[valid_top_mask]]
    d_air_out, tir_top = refract_vector(dirs2[top_ray_idx], n_top_surf, n_gel / 1.0)
    label[top_ray_idx[tir_top]] = 3  # TIR at gel-air interface

    # 5. Refracted rays above top gel surface into air -> test external indenter mesh
    exit_idx = top_ray_idx[~tir_top]
    p_exit = p_top[valid_top_mask][~tir_top]
    d_exit = d_air_out[~tir_top]

    # Check direct intersection against indenter triangles
    ind_grid = UniformXYGridMesh(ind_verts, ind_tris, -0.025, 0.025, -0.025, 0.025, n_cells=40)
    orig_full = np.zeros((n_rays, 3), dtype=np.float64)
    dirs_full = np.zeros((n_rays, 3), dtype=np.float64)
    orig_full[exit_idx] = p_exit
    dirs_full[exit_idx] = d_exit
    hit_ind, t_ind, tri_ind, smooth_n_ind = ind_grid.intersect_rays(orig_full, dirs_full, exit_idx)

    obj_idx = exit_idx[hit_ind]
    bg_idx = exit_idx[~hit_ind]
    label[bg_idx] = 0
    label[obj_idx] = 1
    p_obj = p_exit[hit_ind] + t_ind[hit_ind, None] * d_exit[hit_ind]
    xyz[obj_idx] = p_obj
    depth[obj_idx] = p_obj[:, 2] - z_cam
    normal[obj_idx] = smooth_n_ind[hit_ind]

    # 6. Compute refracted vs pinhole projections of all 256 aperture boundaries & centers (cam_holes.json)
    hc_3d = hole_bot_pts.mean(axis=1)
    hb_3d = hole_bot_pts.reshape(-1, 3)
    pinhole_c = project_points_pinhole(hc_3d, z_cam, K, dist)
    refract_c = project_points_through_flat_slabs(hc_3d, z_cam, z_pmma_bot, z_gel_bot, z_gel_top, n_pmma, n_gel, K, dist)
    pinhole_b = project_points_pinhole(hb_3d, z_cam, K, dist).reshape(len(hc_3d), -1, 2)
    refract_b = project_points_through_flat_slabs(hb_3d, z_cam, z_pmma_bot, z_gel_bot, z_gel_top, n_pmma, n_gel, K, dist).reshape(len(hc_3d), -1, 2)
    oof_refract = int(np.sum((refract_c[:, 0] < 0) | (refract_c[:, 0] >= W) | (refract_c[:, 1] < 0) | (refract_c[:, 1] >= H)))

    return {
        "frame_mode": frame_mode,
        "wall_s": round(time.perf_counter() - t0, 3),
        "label": label.reshape(H, W),
        "aperture_id": ap_id.reshape(H, W),
        "object_xyz": xyz.reshape(H, W, 3),
        "cam_depth": depth.reshape(H, W),
        "normal": normal.reshape(H, W, 3),
        "tir_count": int(np.sum(label == 3)),
        "cam_holes": {
            "pinhole_centers_px": pinhole_c,
            "refracted_centers_px": refract_c,
            "pinhole_boundaries_px": pinhole_b,
            "refracted_boundaries_px": refract_b,
            "out_of_fov_count": oof_refract,
        },
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--scene-npz", required=True, type=Path)
    parser.add_argument("--out-npz", required=True, type=Path)
    parser.add_argument("--mode", default="deformed", choices=["rest", "deformed"])
    args = parser.parse_args()

    workspace = Path(__file__).resolve().parents[3]
    cfg, _, K, dist, W, H = load_m4_config_and_calib(args.config, workspace)
    res = trace_deformed_optical_scene(cfg, K, dist, W, H, args.scene_npz, frame_mode=args.mode)
    args.out_npz.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        args.out_npz,
        label=res["label"],
        aperture_id=res["aperture_id"],
        object_xyz=res["object_xyz"],
        cam_depth=res["cam_depth"],
        normal=res["normal"],
        pinhole_centers_px=res["cam_holes"]["pinhole_centers_px"],
        refracted_centers_px=res["cam_holes"]["refracted_centers_px"],
        pinhole_boundaries_px=res["cam_holes"]["pinhole_boundaries_px"],
        refracted_boundaries_px=res["cam_holes"]["refracted_boundaries_px"],
    )
    shift = np.linalg.norm(res["cam_holes"]["refracted_centers_px"] - res["cam_holes"]["pinhole_centers_px"], axis=1)
    print(json.dumps({
        "mode": args.mode,
        "wall_s": res["wall_s"],
        "tir_count": res["tir_count"],
        "oof_apertures": res["cam_holes"]["out_of_fov_count"],
        "mean_refract_shift_px": float(np.mean(shift)),
        "max_refract_shift_px": float(np.max(shift)),
        "label_counts": {int(k): int(np.sum(res["label"] == k)) for k in range(4)},
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
