"""Shared M4 optical math: OpenCV<->Blender camera conversion, Brown-Conrady remap, multi-layer Snell tracing, EXR I/O."""

from __future__ import annotations

import json
import math
import struct
from pathlib import Path
from typing import Any

import cv2  # type: ignore
import numpy as np
import yaml


def load_m4_config_and_calib(cfg_path: Path, workspace: Path) -> tuple[dict[str, Any], dict[str, Any], np.ndarray, np.ndarray, int, int]:
    """Load M4 YAML configuration and OpenCV calibration JSON."""
    cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    cal_file = workspace / str(cfg["camera"]["calibration_file"]["value"])
    calib = json.loads(cal_file.read_text(encoding="utf-8"))
    K = np.asarray(calib["camera_matrix"], dtype=np.float64)
    dist = np.asarray(calib["distortion_coefficients"], dtype=np.float64)
    W, H = int(calib["image_size_px"][0]), int(calib["image_size_px"][1])
    return cfg, calib, K, dist, W, H


def compute_blender_camera_params(K: np.ndarray, W: int, H: int, pad_px: int, sensor_width_mm: float = 36.0) -> dict[str, Any]:
    """Exact OpenCV -> Blender Cycles pinhole parameters with +0.5 pixel-center offset and pixel aspect."""
    fx = float(K[0, 0])
    fy = float(K[1, 1])
    cx = float(K[0, 2])
    cy = float(K[1, 2])
    W_pad = int(W + 2 * pad_px)
    H_pad = int(H + 2 * pad_px)
    cx_bl = cx + pad_px + 0.5
    cy_bl = cy + pad_px + 0.5
    pixel_aspect_x = fy / fx
    pixel_aspect_y = 1.0
    lens_mm = fx * sensor_width_mm / float(W_pad)
    shift_x = (0.5 * W_pad - cx_bl) / float(W_pad)
    shift_y = (cy_bl - 0.5 * H_pad) * (fx / fy) / float(W_pad)
    return {
        "W": W,
        "H": H,
        "pad_px": int(pad_px),
        "W_pad": W_pad,
        "H_pad": H_pad,
        "sensor_width_mm": float(sensor_width_mm),
        "sensor_fit": "HORIZONTAL",
        "lens_mm": float(lens_mm),
        "pixel_aspect_x": float(pixel_aspect_x),
        "pixel_aspect_y": float(pixel_aspect_y),
        "shift_x": float(shift_x),
        "shift_y": float(shift_y),
        "K_pad": np.array([[fx, 0.0, cx + pad_px], [0.0, fy, cy + pad_px], [0.0, 0.0, 1.0]], dtype=np.float64),
    }


def build_distortion_remap(K: np.ndarray, dist: np.ndarray, W: int, H: int, pad_px: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build (map_x, map_y, valid_mask) mapping distorted (W, H) pixels onto undistorted (W_pad, H_pad) canvas."""
    uu, vv = np.meshgrid(np.arange(W, dtype=np.float64), np.arange(H, dtype=np.float64))
    pts = np.stack([uu.ravel(), vv.ravel()], axis=1).reshape(-1, 1, 2)
    und = cv2.undistortPoints(pts, K, dist, P=K).reshape(H, W, 2)
    map_x = (und[:, :, 0] + float(pad_px)).astype(np.float32)
    map_y = (und[:, :, 1] + float(pad_px)).astype(np.float32)
    W_pad, H_pad = W + 2 * pad_px, H + 2 * pad_px
    valid = (map_x >= 0.0) & (map_x <= float(W_pad - 1)) & (map_y >= 0.0) & (map_y <= float(H_pad - 1))
    return map_x, map_y, valid


def distort_image_rgb(undist_rgb: np.ndarray, map_x: np.ndarray, map_y: np.ndarray) -> np.ndarray:
    """Apply Brown-Conrady distortion to undistorted RGB uint8/float image using bicubic interpolation."""
    return cv2.remap(undist_rgb, map_x, map_y, interpolation=cv2.INTER_CUBIC, borderMode=cv2.BORDER_CONSTANT, borderValue=0)


def distort_map_nearest(undist_arr: np.ndarray, map_x: np.ndarray, map_y: np.ndarray, fill_val: float = float("nan")) -> np.ndarray:
    """Apply Brown-Conrady distortion to label or float EXR arrays via exact nearest-neighbor lookup."""
    W_pad_h, W_pad_w = undist_arr.shape[:2]
    ix = np.rint(map_x).astype(np.int32)
    iy = np.rint(map_y).astype(np.int32)
    inb = (ix >= 0) & (ix < W_pad_w) & (iy >= 0) & (iy < W_pad_h)
    ix_c = np.clip(ix, 0, W_pad_w - 1)
    iy_c = np.clip(iy, 0, W_pad_h - 1)
    out = undist_arr[iy_c, ix_c].copy()
    if np.any(~inb):
        out[~inb] = fill_val
    return out


def undistorted_rays_in_sensor_frame(K: np.ndarray, dist: np.ndarray, W: int, H: int) -> np.ndarray:
    """Return unit ray directions (H*W, 3) in Sensor frame S for distorted integer pixel centers (0..W-1, 0..H-1)."""
    uu, vv = np.meshgrid(np.arange(W, dtype=np.float64), np.arange(H, dtype=np.float64))
    pts = np.stack([uu.ravel(), vv.ravel()], axis=1).reshape(-1, 1, 2)
    norm_xy = cv2.undistortPoints(pts, K, dist).reshape(-1, 2)
    dirs = np.column_stack([norm_xy[:, 0], norm_xy[:, 1], np.ones(len(norm_xy), dtype=np.float64)])
    dirs /= np.linalg.norm(dirs, axis=1, keepdims=True)
    return dirs


def read_exr_uncompressed_rgba(path: Path) -> np.ndarray:
    """Read Blender 32-bit float uncompressed OpenEXR RGBA file into (H, W, 4) float32 top-down array."""
    with path.open("rb") as f:
        magic, version = struct.unpack("<II", f.read(8))
        if magic != 20000630:
            raise ValueError(f"Not an OpenEXR file: {path} (magic={magic})")
        if (version & 0xFF) != 2 or (version & 0x200) != 0:
            raise ValueError(f"Unsupported EXR flags in {path}: version=0x{version:x}")

        def _read_cstr() -> str:
            chars = []
            while True:
                b = f.read(1)
                if not b or b == b"\x00":
                    return b"".join(chars).decode("ascii")
                chars.append(b)

        channels: list[tuple[str, int]] = []
        data_win = None
        compression = None
        while True:
            name = _read_cstr()
            if name == "":
                break
            atype = _read_cstr()
            asize = struct.unpack("<i", f.read(4))[0]
            aval = f.read(asize)
            if name == "dataWindow" and atype == "box2i":
                data_win = struct.unpack("<4i", aval)
            elif name == "compression" and atype == "compression":
                compression = aval[0]
            elif name == "channels" and atype == "chlist":
                pos = 0
                while pos < len(aval) and aval[pos] != 0:
                    end = aval.index(0, pos)
                    cname = aval[pos:end].decode("ascii")
                    pos = end + 1
                    ptype = struct.unpack("<i", aval[pos : pos + 4])[0]
                    pos += 16
                    channels.append((cname, ptype))

        if compression != 0:
            raise ValueError(f"Expected NONE (0) EXR compression in {path}, got {compression}")
        assert data_win is not None
        xmin, ymin, xmax, ymax = data_win
        w = xmax - xmin + 1
        h = ymax - ymin + 1
        for cname, ptype in channels:
            if ptype != 2:
                raise ValueError(f"Expected FLOAT (2) channel {cname} in {path}, got {ptype}")

        offsets = struct.unpack(f"<{h}Q", f.read(h * 8))
        ch_names = [c[0] for c in channels]
        rgba = np.zeros((h, w, 4), dtype=np.float32)
        cmap = {"R": 0, "G": 1, "B": 2, "A": 3}
        n_ch = len(channels)
        for off in offsets:
            f.seek(off)
            y_coord, dsize = struct.unpack("<ii", f.read(8))
            raw = np.frombuffer(f.read(dsize), dtype="<f4").reshape(n_ch, w)
            row = y_coord - ymin
            for ci, cname in enumerate(ch_names):
                if cname in cmap:
                    rgba[row, :, cmap[cname]] = raw[ci]
        return rgba


def write_exr_uncompressed_rgba(path: Path, rgba: np.ndarray) -> None:
    """Write a (H, W, 4) float32 array as a standard uncompressed RGBA OpenEXR scanline file."""
    arr = np.asarray(rgba, dtype="<f4")
    if arr.ndim != 3 or arr.shape[2] != 4:
        raise ValueError(f"Expected (H, W, 4), got {arr.shape}")
    h, w, _ = arr.shape
    parts: list[bytes] = [struct.pack("<II", 20000630, 2)]

    def _attr(name: str, atype: str, val: bytes) -> bytes:
        return name.encode("ascii") + b"\x00" + atype.encode("ascii") + b"\x00" + struct.pack("<i", len(val)) + val

    ch_buf = bytearray()
    for cname in ("A", "B", "G", "R"):  # OpenEXR chlist must be sorted alphabetically
        ch_buf.extend(cname.encode("ascii") + b"\x00")
        ch_buf.extend(struct.pack("<iB3xii", 2, 0, 1, 1))
    ch_buf.append(0)
    parts.append(_attr("channels", "chlist", bytes(ch_buf)))
    parts.append(_attr("compression", "compression", b"\x00"))
    parts.append(_attr("dataWindow", "box2i", struct.pack("<4i", 0, 0, w - 1, h - 1)))
    parts.append(_attr("displayWindow", "box2i", struct.pack("<4i", 0, 0, w - 1, h - 1)))
    parts.append(_attr("lineOrder", "lineOrder", b"\x00"))
    parts.append(_attr("pixelAspectRatio", "float", struct.pack("<f", 1.0)))
    parts.append(_attr("screenWindowCenter", "v2f", struct.pack("<2f", 0.0, 0.0)))
    parts.append(_attr("screenWindowWidth", "float", struct.pack("<f", 1.0)))
    parts.append(b"\x00")

    header = b"".join(parts)
    table_off = len(header)
    row_bytes = 8 + w * 4 * 4
    data_start = table_off + h * 8
    offsets = struct.pack(f"<{h}Q", *[data_start + y * row_bytes for y in range(h)])

    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as f:
        f.write(header)
        f.write(offsets)
        # Reorder [R,G,B,A] -> [A,B,G,R] per row
        abgr = np.stack([arr[:, :, 3], arr[:, :, 2], arr[:, :, 1], arr[:, :, 0]], axis=1)  # (H, 4, W)
        for y in range(h):
            f.write(struct.pack("<ii", y, w * 4 * 4))
            f.write(abgr[y].tobytes())


def project_points_pinhole(pts_S: np.ndarray, z_cam: float, K: np.ndarray, dist: np.ndarray) -> np.ndarray:
    """Project Sensor-frame points (N, 3) into distorted OpenCV pixel coords (N, 2) via naive pinhole."""
    p_c = pts_S.astype(np.float64).copy()
    p_c[:, 2] = p_c[:, 2] - float(z_cam)
    uv, _ = cv2.projectPoints(p_c, np.zeros(3), np.zeros(3), K, dist)
    return uv.reshape(-1, 2)


def project_points_through_flat_slabs(
    pts_S: np.ndarray,
    z_cam: float,
    z_pmma_bot: float,
    z_gel_bot: float,
    z_gel_top: float,
    n_pmma: float,
    n_gel: float,
    K: np.ndarray,
    dist: np.ndarray,
) -> np.ndarray:
    """
    Exact meridional Snell solver projecting 3D points (N, 3) through horizontal stack:
      Air (n=1.0) -> [z_pmma_bot..z_gel_bot] PMMA (n_pmma) -> [z_gel_bot..z_gel_top] Gel (n_gel) -> Air (above z_gel_top).
    Works identically for points inside PMMA, inside silicone gel, or in air above gel.
    """
    pts = np.asarray(pts_S, dtype=np.float64)
    n_pts = len(pts)
    dx = pts[:, 0]
    dy = pts[:, 1]
    r_target = np.hypot(dx, dy)
    zp = pts[:, 2]

    dz_air1 = max(z_pmma_bot - z_cam, 0.0)
    dz_pmma = np.clip(zp - z_pmma_bot, 0.0, z_gel_bot - z_pmma_bot)
    dz_gel = np.clip(zp - z_gel_bot, 0.0, z_gel_top - z_gel_bot)
    dz_air2 = np.maximum(zp - z_gel_top, 0.0)

    lo = np.zeros(n_pts, dtype=np.float64)
    hi = np.full(n_pts, 0.999999, dtype=np.float64)

    def _eval_r(s: np.ndarray) -> np.ndarray:
        t_a = s / np.sqrt(np.maximum(1.0 - s * s, 1e-15))
        s_p = np.minimum(s / n_pmma, 0.999999)
        t_p = s_p / np.sqrt(np.maximum(1.0 - s_p * s_p, 1e-15))
        s_g = np.minimum(s / n_gel, 0.999999)
        t_g = s_g / np.sqrt(np.maximum(1.0 - s_g * s_g, 1e-15))
        return (dz_air1 + dz_air2) * t_a + dz_pmma * t_p + dz_gel * t_g

    for _ in range(48):
        mid = 0.5 * (lo + hi)
        r_mid = _eval_r(mid)
        less = r_mid < r_target
        lo = np.where(less, mid, lo)
        hi = np.where(less, hi, mid)

    s = 0.5 * (lo + hi)
    tan_a = s / np.sqrt(np.maximum(1.0 - s * s, 1e-15))
    cos_p = np.where(r_target > 1e-12, dx / np.maximum(r_target, 1e-12), 1.0)
    sin_p = np.where(r_target > 1e-12, dy / np.maximum(r_target, 1e-12), 0.0)
    # Direction vectors at z=z_cam normalized with z=1 so cv2.projectPoints at z=1 applies K and dist exactly!
    p_dir = np.column_stack([tan_a * cos_p, tan_a * sin_p, np.ones(n_pts, dtype=np.float64)])
    p_dir[r_target <= 1e-12, :2] = 0.0
    uv, _ = cv2.projectPoints(p_dir, np.zeros(3), np.zeros(3), K, dist)
    return uv.reshape(-1, 2)


def refract_vector(d_in: np.ndarray, n_face: np.ndarray, eta: float) -> tuple[np.ndarray, np.ndarray]:
    """
    Vectorized Snell refraction of unit rays d_in (N, 3) across normal n_face (N, 3) pointing INTO incident medium.
    eta = n1 / n2. Returns (d_out (N, 3), tir_mask (N,)).
    """
    nf = n_face.copy()
    cos_i = -np.sum(d_in * nf, axis=1)
    flip = cos_i < 0.0
    if np.any(flip):
        nf[flip] = -nf[flip]
        cos_i[flip] = -cos_i[flip]
    cos_i = np.clip(cos_i, 0.0, 1.0)
    sin2_t = (eta * eta) * np.maximum(0.0, 1.0 - cos_i * cos_i)
    tir = sin2_t > 1.0 - 1e-12
    cos_t = np.sqrt(np.maximum(0.0, 1.0 - sin2_t))
    d_out = eta * d_in + (eta * cos_i - cos_t)[:, None] * nf
    norms = np.linalg.norm(d_out, axis=1, keepdims=True)
    d_out = np.where(tir[:, None], 0.0, d_out / np.maximum(norms, 1e-15))
    return d_out, tir
