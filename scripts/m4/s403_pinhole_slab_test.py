"""Stage s403: OpenCV pinhole+distortion and multi-layer flat-slab Snell refraction tests in Blender Cycles."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np

M4_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(M4_DIR))
from m4_common import (  # noqa: E402
    build_distortion_remap,
    compute_blender_camera_params,
    distort_image_rgb,
    load_m4_config_and_calib,
    project_points_pinhole,
    project_points_through_flat_slabs,
    read_exr_uncompressed_rgba,
)


def detect_grid_centroids(dist_img_gray: np.ndarray, expected_uv: np.ndarray, roi_radius: int = 10) -> tuple[np.ndarray, list[bool]]:
    """Measure sub-pixel intensity-weighted centroid inside local ROI around each projected target."""
    H, W = dist_img_gray.shape
    measured = np.full_like(expected_uv, np.nan, dtype=np.float64)
    ok_list = []
    for i, (ux, vy) in enumerate(expected_uv):
        cx0, cy0 = int(round(ux)), int(round(vy))
        x0, x1 = max(0, cx0 - roi_radius), min(W, cx0 + roi_radius + 1)
        y0, y1 = max(0, cy0 - roi_radius), min(H, cy0 + roi_radius + 1)
        patch = dist_img_gray[y0:y1, x0:x1]
        if patch.size == 0 or float(np.max(patch)) < 0.2:
            ok_list.append(False)
            continue
        # Subtract tiny floor & weight by intensity
        w = np.maximum(patch - 0.05 * float(np.max(patch)), 0.0)
        ys, xs = np.mgrid[y0:y1, x0:x1]
        s = float(np.sum(w))
        if s <= 1e-6:
            ok_list.append(False)
            continue
        measured[i, 0] = float(np.sum(xs * w) / s)
        measured[i, 1] = float(np.sum(ys * w) / s)
        ok_list.append(True)
    return measured, ok_list


def make_target_grid(x_vals: np.ndarray, y_vals: np.ndarray, z_vals: list[float]) -> np.ndarray:
    pts = []
    for z in z_vals:
        for y in y_vals:
            for x in x_vals:
                pts.append([float(x), float(y), float(z)])
    return np.asarray(pts, dtype=np.float64)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--work-dir", required=True, type=Path)
    parser.add_argument("--out-json", required=True, type=Path)
    args = parser.parse_args()

    twin_root = Path(__file__).resolve().parents[2]
    workspace = twin_root.parent
    cfg, _, K, dist, W, H = load_m4_config_and_calib(args.config, workspace)
    pad_px = int(cfg["camera"]["undistorted_pad_px"]["value"])
    z_cam = float(cfg["camera"]["z_cam_m"]["value"])
    z_pmma_bot, z_gel_bot = [float(x) for x in cfg["optical_stack"]["pmma_z_range_m"]["value"]]
    z_gel_top = 0.0
    n_pmma = float(cfg["optical_stack"]["pmma_ior"]["value"])
    n_gel = float(cfg["optical_stack"]["gel_ior"]["value"])
    cam_p = compute_blender_camera_params(K, W, H, pad_px)

    xs1 = np.linspace(-0.022, 0.022, 7)
    ys1 = np.linspace(-0.015, 0.015, 5)
    t1_z1 = make_target_grid(xs1, ys1, [-0.002])
    uv_t1_z1 = project_points_pinhole(t1_z1, z_cam, K, dist)
    k1a = (uv_t1_z1[:, 0] > 20) & (uv_t1_z1[:, 0] < W - 20) & (uv_t1_z1[:, 1] > 20) & (uv_t1_z1[:, 1] < H - 20)
    t1_z1, uv_t1_z1 = t1_z1[k1a], uv_t1_z1[k1a]

    t1_z2 = make_target_grid(xs1, ys1, [0.005])
    uv_t1_z2 = project_points_pinhole(t1_z2, z_cam, K, dist)
    k1b = (uv_t1_z2[:, 0] > 20) & (uv_t1_z2[:, 0] < W - 20) & (uv_t1_z2[:, 1] > 20) & (uv_t1_z2[:, 1] < H - 20)
    t1_z2, uv_t1_z2 = t1_z2[k1b], uv_t1_z2[k1b]

    t1_pts = np.vstack([t1_z1, t1_z2])
    uv_t1 = np.vstack([uv_t1_z1, uv_t1_z2])

    xs2 = np.linspace(-0.020, 0.020, 7)
    ys2 = np.linspace(-0.014, 0.014, 5)
    t2_pts = make_target_grid(xs2, ys2, [0.004])
    uv_t2_snell = project_points_through_flat_slabs(t2_pts, z_cam, z_pmma_bot, z_gel_bot, z_gel_top, n_pmma, n_gel, K, dist)
    uv_t2_pinhole = project_points_pinhole(t2_pts, z_cam, K, dist)
    keep2 = (uv_t2_snell[:, 0] > 20) & (uv_t2_snell[:, 0] < W - 20) & (uv_t2_snell[:, 1] > 20) & (uv_t2_snell[:, 1] < H - 20)
    t2_pts = t2_pts[keep2]
    uv_t2_snell = uv_t2_snell[keep2]
    uv_t2_pinhole = uv_t2_pinhole[keep2]

    args.work_dir.mkdir(parents=True, exist_ok=True)
    p1a_exr = args.work_dir / "cal_pinhole_z1_undist.exr"
    p1b_exr = args.work_dir / "cal_pinhole_z2_undist.exr"
    p2a_exr = args.work_dir / "cal_slab_none_undist.exr"
    p2b_exr = args.work_dir / "cal_slab_refract_undist.exr"
    spec_path = args.work_dir / "cal_spec.json"
    spec = {
        "seed": int(cfg["seed"]["value"]),
        "camera_params": {k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in cam_p.items()},
        "z_cam": z_cam,
        "z_pmma_bot": z_pmma_bot,
        "z_gel_bot": z_gel_bot,
        "z_gel_top": z_gel_top,
        "n_pmma": n_pmma,
        "n_gel": n_gel,
        "target_radius_m": 0.00045,
        "pinhole_targets_z1": t1_z1.tolist(),
        "pinhole_targets_z2": t1_z2.tolist(),
        "slab_targets": t2_pts.tolist(),
        "out_pinhole_z1_exr": str(p1a_exr),
        "out_pinhole_z2_exr": str(p1b_exr),
        "out_slab_no_refract_exr": str(p2a_exr),
        "out_slab_refract_exr": str(p2b_exr),
    }
    spec_path.write_text(json.dumps(spec, indent=2), encoding="utf-8")

    blender_exe = workspace / str(cfg["blender"]["exe_path"]["value"])
    cmd = [str(blender_exe), "-b", "--python-exit-code", "1", "--python", str(M4_DIR / "_blender_cal_render.py"), "--", str(spec_path)]
    proc = subprocess.run(cmd, cwd=str(workspace), capture_output=True, text=True, encoding="utf-8", errors="replace")
    if proc.returncode != 0:
        raise RuntimeError(f"Blender s403 failed ({proc.returncode}):\n{proc.stdout}\n{proc.stderr}")

    map_x, map_y, _ = build_distortion_remap(K, dist, W, H, pad_px)

    im1a = distort_image_rgb(read_exr_uncompressed_rgba(p1a_exr)[:, :, 0], map_x, map_y)
    im1b = distort_image_rgb(read_exr_uncompressed_rgba(p1b_exr)[:, :, 0], map_x, map_y)
    im2a = distort_image_rgb(read_exr_uncompressed_rgba(p2a_exr)[:, :, 0], map_x, map_y)
    im2b = distort_image_rgb(read_exr_uncompressed_rgba(p2b_exr)[:, :, 0], map_x, map_y)

    m1a, ok1a = detect_grid_centroids(im1a, uv_t1_z1, roi_radius=10)
    m1b, ok1b = detect_grid_centroids(im1b, uv_t1_z2, roi_radius=10)
    m1 = np.vstack([m1a, m1b])
    ok1 = ok1a + ok1b
    m2a, ok2a = detect_grid_centroids(im2a, uv_t2_pinhole, roi_radius=10)
    m2b, ok2b = detect_grid_centroids(im2b, uv_t2_snell, roi_radius=10)

    err1 = np.linalg.norm(m1[ok1] - uv_t1[ok1], axis=1)
    err2 = np.linalg.norm(m2b[ok2b] - uv_t2_snell[ok2b], axis=1)
    shift_meas = np.linalg.norm(m2b[ok2b] - m2a[ok2b], axis=1)
    shift_analytic = np.linalg.norm(uv_t2_snell - uv_t2_pinhole, axis=1)

    th = cfg["thresholds"]
    checks = [
        {"name": "Test 1 OpenCV pinhole+distortion max err (px)", "threshold": f"<= {th['pinhole_max_err_px']}", "actual": f"{float(np.max(err1)):.4f}", "passed": all(ok1) and float(np.max(err1)) <= float(th["pinhole_max_err_px"])},
        {"name": "Test 1 OpenCV pinhole+distortion median err (px)", "threshold": f"<= {th['pinhole_med_err_px']}", "actual": f"{float(np.median(err1)):.4f}", "passed": all(ok1) and float(np.median(err1)) <= float(th["pinhole_med_err_px"])},
        {"name": "Test 2 Flat-slab Snell refraction max err (px)", "threshold": f"<= {th['slab_snell_max_err_px']}", "actual": f"{float(np.max(err2)):.4f}", "passed": all(ok2b) and float(np.max(err2)) <= float(th["slab_snell_max_err_px"])},
        {"name": "Test 2 Flat-slab Snell refraction median err (px)", "threshold": f"<= {th['slab_snell_med_err_px']}", "actual": f"{float(np.median(err2)):.4f}", "passed": all(ok2b) and float(np.median(err2)) <= float(th["slab_snell_med_err_px"])},
        {"name": "Test 2 Non-zero refraction shift vs pinhole (max px)", "threshold": f">= {th['slab_refraction_shift_min_px']}", "actual": f"{float(np.max(shift_meas)):.2f}", "passed": float(np.max(shift_meas)) >= float(th["slab_refraction_shift_min_px"])},
    ]
    passed = all(c["passed"] for c in checks)
    payload = {
        "test1_pinhole": {
            "n_targets": int(len(t1_pts)),
            "n_detected": int(sum(ok1)),
            "expected_uv": uv_t1.tolist(),
            "measured_uv": m1.tolist(),
            "err_px": err1.tolist(),
            "max_err_px": float(np.max(err1)),
            "med_err_px": float(np.median(err1)),
        },
        "test2_flat_slab": {
            "n_targets": int(len(t2_pts)),
            "n_detected": int(sum(ok2b)),
            "pinhole_uv": uv_t2_pinhole.tolist(),
            "snell_expected_uv": uv_t2_snell.tolist(),
            "measured_no_slab_uv": m2a.tolist(),
            "measured_refract_uv": m2b.tolist(),
            "err_vs_snell_px": err2.tolist(),
            "refract_shift_px": shift_meas.tolist(),
            "analytic_shift_px": shift_analytic.tolist(),
            "max_err_px": float(np.max(err2)),
            "med_err_px": float(np.median(err2)),
            "max_shift_px": float(np.max(shift_meas)),
        },
        "checks": checks,
        "passed": passed,
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps({"passed": passed, "t1_max_px": float(np.max(err1)), "t2_max_px": float(np.max(err2)), "max_shift_px": float(np.max(shift_meas))}, indent=2))
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
