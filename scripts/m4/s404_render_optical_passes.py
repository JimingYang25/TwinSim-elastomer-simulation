"""Stage s404: Render realistic RGB & emission-coded optical GT passes, then apply calibrated Brown-Conrady distortion."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

import cv2  # type: ignore
import numpy as np

M4_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(M4_DIR))
from m4_common import (  # noqa: E402
    build_distortion_remap,
    compute_blender_camera_params,
    distort_image_rgb,
    distort_map_nearest,
    load_m4_config_and_calib,
    read_exr_uncompressed_rgba,
    write_exr_uncompressed_rgba,
)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--scene-npz", required=True, type=Path)
    parser.add_argument("--work-dir", required=True, type=Path)
    parser.add_argument("--out-json", required=True, type=Path)
    args = parser.parse_args()

    t0 = time.perf_counter()
    twin_root = Path(__file__).resolve().parents[2]
    workspace = twin_root.parent
    cfg, _, K, dist, W, H = load_m4_config_and_calib(args.config, workspace)
    pad_px = int(cfg["camera"]["undistorted_pad_px"]["value"])
    z_cam = float(cfg["camera"]["z_cam_m"]["value"])
    cam_p = compute_blender_camera_params(K, W, H, pad_px)

    raw_dir = args.work_dir / "undist_raw"
    raw_dir.mkdir(parents=True, exist_ok=True)
    out_dir = args.work_dir / "rendered"
    out_dir.mkdir(parents=True, exist_ok=True)

    spec_path = args.work_dir / "render_spec.json"
    meta_json = args.work_dir / "blender_meta.json"
    spec = {
        "cfg": cfg,
        "camera_params": {k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in cam_p.items()},
        "scene_npz": str(args.scene_npz),
        "out_rest_rgb_png": str(raw_dir / "rest_rgb.png"),
        "out_def_rgb_png": str(raw_dir / "def_rgb.png"),
        "out_def_label_1spp_exr": str(raw_dir / "def_label_1spp.exr"),
        "out_def_label_16spp_exr": str(raw_dir / "def_label_16spp.exr"),
        "out_def_xyz_exr": str(raw_dir / "def_xyz.exr"),
        "out_def_norm_exr": str(raw_dir / "def_norm.exr"),
        "out_def_apid_exr": str(raw_dir / "def_apid.exr"),
        "out_meta_json": str(meta_json),
    }
    spec_path.write_text(json.dumps(spec, indent=2), encoding="utf-8")

    blender_exe = workspace / str(cfg["blender"]["exe_path"]["value"])
    cmd = [str(blender_exe), "-b", "--python-exit-code", "1", "--python", str(M4_DIR / "_blender_scene_render.py"), "--", str(spec_path)]
    proc = subprocess.run(cmd, cwd=str(workspace), capture_output=True, text=True, encoding="utf-8", errors="replace")
    if proc.returncode != 0:
        raise RuntimeError(f"Blender s404 failed ({proc.returncode}):\n{proc.stdout}\n{proc.stderr}")

    meta = json.loads(meta_json.read_text(encoding="utf-8"))
    # Verify our Python uncompressed EXR reader matches Blender's own pixel reload at sample pixel
    raw_xyz_rgba = read_exr_uncompressed_rgba(raw_dir / "def_xyz.exr")
    mid_sample_py = raw_xyz_rgba[cam_p["H_pad"] // 2, cam_p["W_pad"] // 2, :3]
    mid_sample_bl = np.asarray(meta["blender_reload_sample_pixel"], dtype=np.float32)
    exr_reader_diff = float(np.max(np.abs(mid_sample_py - mid_sample_bl)))

    map_x, map_y, inb = build_distortion_remap(K, dist, W, H, pad_px)

    # Distort RGB images
    rest_rgb_u = cv2.imread(str(raw_dir / "rest_rgb.png"), cv2.IMREAD_COLOR)
    def_rgb_u = cv2.imread(str(raw_dir / "def_rgb.png"), cv2.IMREAD_COLOR)
    rest_rgb_d = distort_image_rgb(rest_rgb_u, map_x, map_y)
    def_rgb_d = distort_image_rgb(def_rgb_u, map_x, map_y)
    cv2.imwrite(str(out_dir / "ref_cam_rgb.png"), rest_rgb_d)
    cv2.imwrite(str(out_dir / "cam_rgb.png"), def_rgb_d)

    # Decode 1spp label pass on undistorted canvas then nearest-distort
    lbl_1_raw = read_exr_uncompressed_rgba(raw_dir / "def_label_1spp.exr")[:, :, :3]
    lbl_16_raw = read_exr_uncompressed_rgba(raw_dir / "def_label_16spp.exr")[:, :, :3]

    def _decode_label(rgb: np.ndarray) -> np.ndarray:
        out = np.full(rgb.shape[:2], 3, dtype=np.uint8)
        is_bg = (np.abs(rgb[:, :, 2] - 1.0) < 1e-3) & (rgb[:, :, 0] < 1e-3) & (rgb[:, :, 1] < 1e-3)
        is_obj = (np.abs(rgb[:, :, 1] - 1.0) < 1e-3) & (rgb[:, :, 0] < 1e-3) & (rgb[:, :, 2] < 1e-3)
        is_film = (np.abs(rgb[:, :, 0] - 1.0) < 1e-3) & (rgb[:, :, 1] < 1e-3) & (rgb[:, :, 2] < 1e-3)
        out[is_bg] = 0
        out[is_obj] = 1
        out[is_film] = 2
        return out

    lbl_undist = _decode_label(lbl_1_raw)
    mixed_undist = (np.max(np.abs(lbl_16_raw - lbl_1_raw), axis=2) > 1e-3) | (lbl_undist == 3)
    vis_valid_undist = (~mixed_undist).astype(np.uint8)

    lbl_dist = distort_map_nearest(lbl_undist, map_x, map_y, fill_val=3).astype(np.uint8)
    vis_valid_dist = distort_map_nearest(vis_valid_undist, map_x, map_y, fill_val=0).astype(np.uint8)
    vis_valid_dist[lbl_dist == 3] = 0
    obj_valid_dist = ((lbl_dist == 1) & (vis_valid_dist == 1)).astype(np.uint8)

    # Distort aperture_id pass
    ap_raw = read_exr_uncompressed_rgba(raw_dir / "def_apid.exr")[:, :, :3]
    ap_undist = np.where(ap_raw[:, :, 1] > 0.5, np.rint(ap_raw[:, :, 0] * 512.0), 0).astype(np.int32)
    ap_dist = distort_map_nearest(ap_undist, map_x, map_y, fill_val=0).astype(np.int32)

    # Distort XYZ & Normal float maps (mask non-object pixels to NaN)
    xyz_undist = raw_xyz_rgba[:, :, :3] - 1.0
    xyz_undist[lbl_undist != 1] = np.nan
    xyz_dist = distort_map_nearest(xyz_undist, map_x, map_y, fill_val=float("nan"))
    xyz_dist[lbl_dist != 1] = np.nan

    depth_dist = np.where(lbl_dist == 1, xyz_dist[:, :, 2] - z_cam, np.nan).astype(np.float32)

    norm_raw = read_exr_uncompressed_rgba(raw_dir / "def_norm.exr")[:, :, :3]
    norm_undist = norm_raw * 2.0 - 1.0
    n_len = np.linalg.norm(norm_undist, axis=2, keepdims=True)
    norm_undist = np.where((lbl_undist[:, :, None] == 1) & (n_len > 1e-6), norm_undist / np.maximum(n_len, 1e-8), np.nan)
    norm_dist = distort_map_nearest(norm_undist, map_x, map_y, fill_val=float("nan"))
    norm_dist[lbl_dist != 1] = np.nan

    # Save canonical distorted images + float EXR + fast NPZ bundle
    cv2.imwrite(str(out_dir / "cam_label.png"), lbl_dist)
    cv2.imwrite(str(out_dir / "cam_visibility_valid.png"), vis_valid_dist * 255)
    cv2.imwrite(str(out_dir / "cam_object_xyz_valid.png"), obj_valid_dist * 255)
    ap_png = np.stack([ap_dist & 255, (ap_dist >> 8) & 255, np.zeros_like(ap_dist)], axis=-1).astype(np.uint8)
    cv2.imwrite(str(out_dir / "cam_aperture_id.png"), ap_png)

    def _to_rgba(rgb3: np.ndarray) -> np.ndarray:
        out_r = np.zeros((H, W, 4), dtype=np.float32)
        out_r[:, :, :3] = rgb3.astype(np.float32)
        out_r[:, :, 3] = 1.0
        return out_r

    write_exr_uncompressed_rgba(out_dir / "cam_object_xyz.exr", _to_rgba(xyz_dist))
    write_exr_uncompressed_rgba(out_dir / "cam_depth.exr", _to_rgba(np.repeat(depth_dist[:, :, None], 3, axis=2)))
    write_exr_uncompressed_rgba(out_dir / "cam_normal.exr", _to_rgba(norm_dist))

    # EXR write -> read round-trip verification on finite object pixels
    xyz_rt = read_exr_uncompressed_rgba(out_dir / "cam_object_xyz.exr")[:, :, :3]
    finite_m = np.isfinite(xyz_dist)
    exr_rt_err = float(np.max(np.abs(xyz_rt[finite_m] - xyz_dist[finite_m]))) if np.any(finite_m) else 0.0

    np.savez(
        out_dir / "blender_passes.npz",
        label=lbl_dist,
        visibility_valid=vis_valid_dist,
        object_xyz_valid=obj_valid_dist,
        aperture_id=ap_dist,
        object_xyz=xyz_dist,
        cam_depth=depth_dist,
        normal=norm_dist,
    )

    rt_max_m = max(
        float(meta["roundtrip_gel_rest_m"]),
        float(meta["roundtrip_film_rest_m"]),
        float(meta["roundtrip_ind_rest_m"]),
        float(meta["roundtrip_gel_def_m"]),
        float(meta["roundtrip_ind_def_m"]),
    )
    th = cfg["thresholds"]
    checks = [
        {"name": "NPZ -> Blender vertex round-trip max err (m)", "threshold": f"<= {th['npz_blender_roundtrip_max_m']:.1e}", "actual": f"{rt_max_m:.3e}", "passed": rt_max_m <= float(th["npz_blender_roundtrip_max_m"])},
        {"name": "OpenEXR write/read round-trip max err", "threshold": f"<= {th['exr_roundtrip_max_abs']:.1e}", "actual": f"{max(exr_rt_err, exr_reader_diff):.3e}", "passed": max(exr_rt_err, exr_reader_diff) <= float(th["exr_roundtrip_max_abs"])},
    ]
    payload = {
        "wall_s": round(time.perf_counter() - t0, 2),
        "blender_meta": meta,
        "exr_reader_vs_blender_reload_diff": exr_reader_diff,
        "exr_write_read_roundtrip_max": exr_rt_err,
        "mixed_pixel_count": int(np.sum(vis_valid_dist == 0)),
        "mixed_pixel_fraction": float(np.mean(vis_valid_dist == 0)),
        "label_counts": {int(k): int(np.sum(lbl_dist == k)) for k in range(4)},
        "rendered_dir": str(out_dir),
        "checks": checks,
        "passed": all(c["passed"] for c in checks),
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps({"passed": payload["passed"], "wall_s": payload["wall_s"], "mixed_frac": payload["mixed_pixel_fraction"], "labels": payload["label_counts"]}, indent=2))
    return 0 if payload["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
