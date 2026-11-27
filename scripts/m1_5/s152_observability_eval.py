"""Stage s152: Compare 3D oracle vs ideal 2D pinhole observability (center-only vs center+shape) on held-out geometries."""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any

import numpy as np
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))
from m15_common import build_virtual_apertures, extract_aperture_features


def tps_interpolation_matrix(pts_src: np.ndarray, pts_dst: np.ndarray, reg: float = 1e-8) -> np.ndarray:
    """Compute exact (N_dst, N_src) 2D Thin-Plate Spline evaluation matrix."""
    n = pts_src.shape[0]
    diff_ss = pts_src[:, None, :] - pts_src[None, :, :]
    r_ss = np.linalg.norm(diff_ss, axis=2)
    K_ss = (r_ss ** 2) * np.log(r_ss + 1e-12) + reg * np.eye(n)
    P_s = np.column_stack([np.ones(n), pts_src])  # (n, 3)

    A = np.zeros((n + 3, n + 3), dtype=np.float64)
    A[:n, :n] = K_ss
    A[:n, n:] = P_s
    A[n:, :n] = P_s.T
    A_inv_top = np.linalg.inv(A)[:, :n]  # (n+3, n)

    diff_ds = pts_dst[:, None, :] - pts_src[None, :, :]
    r_ds = np.linalg.norm(diff_ds, axis=2)
    K_ds = (r_ds ** 2) * np.log(r_ds + 1e-12)
    P_d = np.column_stack([np.ones(pts_dst.shape[0]), pts_dst])
    M_d = np.hstack([K_ds, P_d])  # (N_dst, n+3)
    return M_d @ A_inv_top


def fit_global_ridge_dual(X_tr: np.ndarray, Y_tr: np.ndarray, alpha: float) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Dual (N x N) Ridge linear predictor from flattened hole features to full Eulerian grid."""
    x_mean = np.mean(X_tr, axis=0)
    x_std = np.std(X_tr, axis=0)
    x_std = np.where(x_std > 1e-9, x_std, 1.0)
    Xs = (X_tr - x_mean) / x_std
    y_mean = np.mean(Y_tr, axis=0)
    Yc = Y_tr - y_mean
    G = Xs @ Xs.T
    dual = np.linalg.solve(G + alpha * np.eye(len(Xs)), Yc)
    W = Xs.T @ dual
    return W, x_mean, x_std, y_mean


def predict_global_ridge(X: np.ndarray, W: np.ndarray, x_mean: np.ndarray, x_std: np.ndarray, y_mean: np.ndarray) -> np.ndarray:
    return ((X - x_mean) / x_std) @ W + y_mean


def select_alpha_global_ridge_cv(
    X_list: list[np.ndarray],
    Y_list: list[np.ndarray],
    alphas: list[float],
) -> tuple[float, dict[float, float]]:
    """Leave-one-trajectory-out CV on training trajectories only."""
    cv_scores: dict[float, float] = {}
    n_trajs = len(X_list)
    for alpha in alphas:
        sq_errs = []
        for k in range(n_trajs):
            X_tr = np.vstack([X_list[i] for i in range(n_trajs) if i != k])
            Y_tr = np.vstack([Y_list[i] for i in range(n_trajs) if i != k])
            W, xm, xs, ym = fit_global_ridge_dual(X_tr, Y_tr, alpha)
            pred = predict_global_ridge(X_list[k], W, xm, xs, ym)
            sq_errs.append(float(np.mean((pred - Y_list[k]) ** 2)))
        cv_scores[alpha] = float(np.mean(sq_errs))
    best_alpha = min(alphas, key=lambda a: cv_scores[a])
    return best_alpha, cv_scores


def build_local_patch_stencil(
    grid_xy_mm: np.ndarray,
    centers_rest_xy_mm: np.ndarray,
    patch_size: int = 5,
) -> dict[str, Any]:
    """Precompute nearest 5x5 aperture stencil and sub-cell polynomial coordinates for every grid point."""
    nx_ap, ny_ap = centers_rest_xy_mm.shape[:2]
    cx0 = float(centers_rest_xy_mm[0, 0, 0])
    cy0 = float(centers_rest_xy_mm[0, 0, 1])
    pitch = float(centers_rest_xy_mm[1, 0, 0] - cx0)

    g_flat = grid_xy_mm.reshape(-1, 2)
    n_grid = len(g_flat)
    half = patch_size // 2
    n_st = patch_size * patch_size

    stencil_idx = np.zeros((n_grid, n_st), dtype=np.int32)
    stencil_valid = np.zeros((n_grid, n_st), dtype=np.float64)
    subcell_poly = np.zeros((n_grid, 6), dtype=np.float64)

    inner_mask = np.zeros(n_st, dtype=bool)
    k = 0
    for dr in range(-half, half + 1):
        for dc in range(-half, half + 1):
            if abs(dr) <= 1 and abs(dc) <= 1:
                inner_mask[k] = True
            k += 1

    for g in range(n_grid):
        xg, yg = float(g_flat[g, 0]), float(g_flat[g, 1])
        r0 = int(np.clip(round((xg - cx0) / pitch), 0, nx_ap - 1))
        c0 = int(np.clip(round((yg - cy0) / pitch), 0, ny_ap - 1))
        dx = (xg - float(centers_rest_xy_mm[r0, c0, 0])) / pitch
        dy = (yg - float(centers_rest_xy_mm[r0, c0, 1])) / pitch
        subcell_poly[g] = [1.0, dx, dy, dx * dx, dx * dy, dy * dy]

        slot = 0
        for dr in range(-half, half + 1):
            for dc in range(-half, half + 1):
                rr, cc = r0 + dr, c0 + dc
                if 0 <= rr < nx_ap and 0 <= cc < ny_ap:
                    stencil_idx[g, slot] = rr * ny_ap + cc
                    stencil_valid[g, slot] = 1.0
                else:
                    stencil_idx[g, slot] = 0
                    stencil_valid[g, slot] = 0.0
                slot += 1

    return {
        "stencil_idx": stencil_idx,
        "stencil_valid": stencil_valid,
        "subcell_poly": subcell_poly,
        "inner_mask": inner_mask,
    }


def assemble_local_patch_design(
    feat_frames: np.ndarray,
    stencil: dict[str, Any],
    ray_slopes: np.ndarray | None = None,
) -> np.ndarray:
    """Assemble (N_frames * N_grid, D_local) design matrix using 5x5 aperture patch + inner 3x3 subcell terms."""
    if ray_slopes is not None:
        # Augment 2D pixel motion with static calibration ray-slope parallax terms: rx*du, ry*dv
        du = feat_frames[:, :, 0]
        dv = feat_frames[:, :, 1]
        rx = ray_slopes[None, :, 0]
        ry = ray_slopes[None, :, 1]
        aug = np.stack([rx * du, ry * dv], axis=2)
        feat_eff = np.concatenate([feat_frames, aug], axis=2)
    else:
        feat_eff = feat_frames

    n_f, _, f_dim = feat_eff.shape
    s_idx = stencil["stencil_idx"]  # (G, 25)
    s_val = stencil["stencil_valid"]  # (G, 25)
    sub = stencil["subcell_poly"]  # (G, 6)
    in_m = stencil["inner_mask"]  # (25,)

    gathered = feat_eff[:, s_idx, :] * s_val[None, :, :, None]  # (F, G, 25, f_dim)
    inner = gathered[:, :, in_m, :]  # (F, G, 9, f_dim)
    dx = sub[None, :, 1, None, None]
    dy = sub[None, :, 2, None, None]

    main_flat = gathered.reshape(n_f, len(s_idx), -1)
    dx_flat = (inner * dx).reshape(n_f, len(s_idx), -1)
    dy_flat = (inner * dy).reshape(n_f, len(s_idx), -1)
    poly_b = np.broadcast_to(sub[None, :, :], (n_f, len(s_idx), 6))
    val_b = np.broadcast_to(s_val[None, :, :], (n_f, len(s_idx), s_val.shape[1]))

    X_3d = np.concatenate([poly_b, val_b, main_flat, dx_flat, dy_flat], axis=2)
    return X_3d.reshape(n_f * len(s_idx), -1)


def fit_and_cv_local_patch(
    feat_list: list[np.ndarray],
    Y_list: list[np.ndarray],
    stencil: dict[str, Any],
    alphas: list[float],
    ray_slopes: np.ndarray | None = None,
) -> dict[str, Any]:
    """Exact algebraic leave-one-trajectory-out CV on normal equations without data leakage."""
    n_trajs = len(feat_list)
    X_trajs = [assemble_local_patch_design(f, stencil, ray_slopes) for f in feat_list]
    y_trajs = [y.reshape(-1) for y in Y_list]

    counts = [len(y) for y in y_trajs]
    sum_X = [np.sum(X, axis=0) for X in X_trajs]
    sum_y = [float(np.sum(y)) for y in y_trajs]
    XX_t = [X.T @ X for X in X_trajs]
    Xy_t = [X.T @ y for X, y in zip(X_trajs, y_trajs)]

    tot_N = sum(counts)
    tot_sumX = np.sum(sum_X, axis=0)
    tot_sumy = sum(sum_y)
    tot_XX = np.sum(XX_t, axis=0)
    tot_Xy = np.sum(Xy_t, axis=0)
    dim = tot_XX.shape[0]

    def solve_subset(n_sub: int, sX: np.ndarray, sy: float, XX: np.ndarray, Xy: np.ndarray, alpha: float) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
        xm = sX / n_sub
        ym = sy / n_sub
        # Centered covariance scaled by n_sub (for numerical stability & standard scaling)
        var = np.maximum(np.diag(XX) / n_sub - xm * xm, 1e-12)
        # Keep intercept column 0 unscaled -> use centered ridge on standardized features + ym offset
        xs = np.sqrt(var)
        xs[0] = 1.0
        C_XX = (XX - n_sub * np.outer(xm, xm)) / np.outer(xs, xs)
        C_Xy = (Xy - n_sub * ym * xm) / xs
        reg = alpha * np.eye(dim)
        reg[0, 0] = 0.0
        w_std = np.linalg.solve(C_XX + reg, C_Xy)
        return w_std, xm, xs, ym

    cv_scores: dict[float, float] = {}
    for alpha in alphas:
        sq_errs = []
        for k in range(n_trajs):
            n_sub = tot_N - counts[k]
            w_std, xm, xs, ym = solve_subset(
                n_sub,
                tot_sumX - sum_X[k],
                tot_sumy - sum_y[k],
                tot_XX - XX_t[k],
                tot_Xy - Xy_t[k],
                alpha,
            )
            pred = ((X_trajs[k] - xm) / xs) @ w_std + ym
            sq_errs.append(float(np.mean((pred - y_trajs[k]) ** 2)))
        cv_scores[alpha] = float(np.mean(sq_errs))

    best_alpha = min(alphas, key=lambda a: cv_scores[a])
    w_std, xm, xs, ym = solve_subset(tot_N, tot_sumX, tot_sumy, tot_XX, tot_Xy, best_alpha)
    return {
        "best_alpha": float(best_alpha),
        "cv_scores": {str(k): v for k, v in cv_scores.items()},
        "w_std": w_std,
        "x_mean": xm,
        "x_std": xs,
        "y_mean": ym,
    }


def predict_local_patch(
    feat_frames: np.ndarray,
    stencil: dict[str, Any],
    model: dict[str, Any],
    grid_shape: tuple[int, int],
    ray_slopes: np.ndarray | None = None,
) -> np.ndarray:
    X = assemble_local_patch_design(feat_frames, stencil, ray_slopes)
    pred = ((X - model["x_mean"]) / model["x_std"]) @ model["w_std"] + model["y_mean"]
    return pred.reshape(len(feat_frames), grid_shape[0], grid_shape[1])


def compute_frame_metrics(
    pred_mm: np.ndarray,
    gt_mm: np.ndarray,
    grid_xy_mm: np.ndarray,
    def_abs_mm: float,
    def_rel_peak: float,
) -> dict[str, float]:
    """Evaluate full-grid, deformed-region, and peak metrics for one frame."""
    peak_gt = float(np.max(gt_mm))
    err = pred_mm - gt_mm
    rmse_full = float(np.sqrt(np.mean(err * err)))
    mae_full = float(np.mean(np.abs(err)))
    nrmse_full = rmse_full / peak_gt

    mask_def = gt_mm >= max(def_abs_mm, def_rel_peak * peak_gt)
    if not np.any(mask_def):
        mask_def = gt_mm >= 0.5 * peak_gt
    err_d = err[mask_def]
    rmse_def = float(np.sqrt(np.mean(err_d * err_d)))
    mae_def = float(np.mean(np.abs(err_d)))
    nrmse_def = rmse_def / peak_gt

    peak_pred = float(np.max(pred_mm))
    idx_gt = np.unravel_index(int(np.argmax(gt_mm)), gt_mm.shape)
    idx_pr = np.unravel_index(int(np.argmax(pred_mm)), pred_mm.shape)
    loc_err = float(np.linalg.norm(grid_xy_mm[idx_pr] - grid_xy_mm[idx_gt]))
    return {
        "peak_gt_mm": peak_gt,
        "peak_pred_mm": peak_pred,
        "peak_amp_err_mm": abs(peak_pred - peak_gt),
        "peak_loc_err_mm": loc_err,
        "rmse_full_mm": rmse_full,
        "mae_full_mm": mae_full,
        "nrmse_full": nrmse_full,
        "rmse_def_mm": rmse_def,
        "mae_def_mm": mae_def,
        "nrmse_def": nrmse_def,
    }


def summarize_metrics(frame_metrics: list[dict[str, float]]) -> dict[str, float]:
    out: dict[str, float] = {"n_frames": len(frame_metrics)}
    keys = ["rmse_full_mm", "nrmse_full", "rmse_def_mm", "nrmse_def", "peak_amp_err_mm", "peak_loc_err_mm"]
    for k in keys:
        vals = np.asarray([m[k] for m in frame_metrics], dtype=np.float64)
        out[f"{k}_median"] = float(np.median(vals))
        out[f"{k}_p90"] = float(np.percentile(vals, 90))
        out[f"{k}_max"] = float(np.max(vals))
    return out


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--s151-json", required=True, type=Path)
    parser.add_argument("--runs-dir", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()

    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    s151 = json.loads(args.s151_json.read_text(encoding="utf-8"))

    cal_path = Path(__file__).resolve().parents[3] / cfg["camera_ideal_pinhole"]["calibration_file"]["value"]
    cal = json.loads(cal_path.read_text(encoding="utf-8"))
    K = np.asarray(cal["camera_matrix"], dtype=np.float64)
    img_sz = tuple(int(x) for x in cfg["camera_ideal_pinhole"]["image_size_px"]["value"])
    standoff_primary = float(cfg["camera_ideal_pinhole"]["cam_to_gel_bottom_m"]["value"])
    gel_h = float(cfg["gel_block"]["size_m"]["value"][2])

    va_cfg = cfg["virtual_apertures"]
    va = build_virtual_apertures(
        plane_z_m=float(va_cfg["plane_z_m"]["value"]),
        grid_count=tuple(int(x) for x in va_cfg["grid_count"]["value"]),
        pitch_m=float(va_cfg["pitch_m"]["value"]),
        aperture_diameter_m=float(va_cfg["aperture_diameter_m"]["value"]),
        boundary_samples=int(va_cfg["boundary_samples_per_aperture"]["value"]),
    )
    r_ap_m = va["r_ap_m"]
    centers_rest_xy_mm = va["centers_rest_xy"] * 1e3

    eg_cfg = cfg["evaluation_grid"]
    min_peak_m = float(eg_cfg["active_frame_min_peak_delta_m"]["value"])
    def_abs_mm = float(eg_cfg["deformed_region_abs_min_m"]["value"]) * 1e3
    def_rel_peak = float(eg_cfg["deformed_region_rel_peak"]["value"])
    alphas = [float(a) for a in cfg["baselines"]["ridge_alphas"]]
    patch_sz = int(cfg["baselines"]["local_patch_size"])

    # Load trajectories, verify disjoint geometry/trajectory split, and extract primary features
    train_ids = {t["id"] for t in cfg["trajectories"]["train"]}
    test_ids = {t["id"] for t in cfg["trajectories"]["test"]}
    assert train_ids.isdisjoint(test_ids), "Train and test trajectory IDs overlap!"

    def load_split(standoff_m: float, noise_px: float = 0.0, seed_offset: int = 0) -> tuple[dict[str, Any], int]:
        rng = np.random.default_rng(int(cfg["seed"]["value"]) + seed_offset)
        data: dict[str, list[dict[str, Any]]] = {"train": [], "test": []}
        max_oof = 0
        for tr in s151["trajectories"]:
            d = np.load(tr["npz_path"])
            mask = d["peak_delta_m"] >= min_peak_m
            idx_act = np.where(mask)[0]
            X0 = d["X_boundary_settled"]
            Xb_all = d["X_boundary"][idx_act]
            deltas_mm = d["delta_grid_gt"][idx_act] * 1e3
            f_sets: dict[str, list[np.ndarray]] = {
                "3D_center": [],
                "3D_center_plus_shape": [],
                "2D_center": [],
                "2D_center_plus_shape": [],
                "persp_dz_mm": [],
            }
            ray_slopes = None
            for fi in range(len(idx_act)):
                fe = extract_aperture_features(
                    X0=X0,
                    Xt=Xb_all[fi],
                    K=K,
                    image_size_px=img_sz,
                    cam_to_gel_bottom_m=standoff_m,
                    gel_thickness_m=gel_h,
                    r_ap_m=r_ap_m,
                    boundary_noise_px=noise_px,
                    rng=rng,
                )
                max_oof = max(max_oof, fe["out_of_fov_count"])
                ray_slopes = fe["ray_slopes"]
                for k in ["3D_center", "3D_center_plus_shape", "2D_center", "2D_center_plus_shape"]:
                    f_sets[k].append(fe[k])
                f_sets["persp_dz_mm"].append(fe["persp_dz_mm"])
            data[tr["split"]].append({
                "id": tr["id"],
                "shape": tr["shape"],
                "mode": tr["mode"],
                "steps": d["steps"][idx_act],
                "grid_xy_mm": d["grid_xy"] * 1e3,
                "Y_mm": deltas_mm,
                "ray_slopes": ray_slopes,
                "features": {k: np.asarray(v, dtype=np.float64) for k, v in f_sets.items()},
            })
        return data, max_oof

    primary_data, primary_oof = load_split(standoff_primary, noise_px=0.0)
    grid_xy_mm = primary_data["train"][0]["grid_xy_mm"]
    grid_shape = grid_xy_mm.shape[:2]
    ray_slopes_primary = primary_data["train"][0]["ray_slopes"]
    stencil = build_local_patch_stencil(grid_xy_mm, centers_rest_xy_mm, patch_size=patch_sz)

    # TPS matrix
    M_tps = tps_interpolation_matrix(centers_rest_xy_mm.reshape(-1, 2), grid_xy_mm.reshape(-1, 2), reg=1e-8)

    test_trajs = primary_data["test"]
    train_trajs = primary_data["train"]

    def eval_predictions_dict(preds_per_traj: list[np.ndarray]) -> dict[str, Any]:
        all_fm: list[dict[str, float]] = []
        per_traj: dict[str, Any] = {}
        flat_records: list[tuple[str, int, int, np.ndarray, np.ndarray, dict[str, float]]] = []
        for tr, pr in zip(test_trajs, preds_per_traj):
            tfms = []
            for fi in range(len(pr)):
                fm = compute_frame_metrics(pr[fi], tr["Y_mm"][fi], grid_xy_mm, def_abs_mm, def_rel_peak)
                tfms.append(fm)
                all_fm.append(fm)
                flat_records.append((tr["id"], int(tr["steps"][fi]), fi, tr["Y_mm"][fi], pr[fi], fm))
            per_traj[tr["id"]] = summarize_metrics(tfms)
        return {"overall": summarize_metrics(all_fm), "per_trajectory": per_traj, "records": flat_records}

    results_table: dict[str, Any] = {}
    stored_preds: dict[str, list[np.ndarray]] = {}

    # 1) Baseline A: TPS zero-shot
    tps_3d_preds = [
        ((-tr["features"]["3D_center"][:, :, 2]) @ M_tps.T).reshape(-1, *grid_shape) for tr in test_trajs
    ]
    tps_2d_preds = [
        (tr["features"]["persp_dz_mm"] @ M_tps.T).reshape(-1, *grid_shape) for tr in test_trajs
    ]
    results_table["TPS::3D_center_dz"] = {k: v for k, v in eval_predictions_dict(tps_3d_preds).items() if k != "records"}
    results_table["TPS::2D_area_perspective"] = {k: v for k, v in eval_predictions_dict(tps_2d_preds).items() if k != "records"}

    # 2) Baseline B: GlobalRidge & Baseline C: LocalPatchRidge across all 4 feature sets
    feat_names = ["3D_center", "3D_center_plus_shape", "2D_center", "2D_center_plus_shape"]
    for fn in feat_names:
        # GlobalRidge
        X_tr_list = [tr["features"][fn].reshape(len(tr["Y_mm"]), -1) for tr in train_trajs]
        Y_tr_list = [tr["Y_mm"].reshape(len(tr["Y_mm"]), -1) for tr in train_trajs]
        best_a_g, cv_g = select_alpha_global_ridge_cv(X_tr_list, Y_tr_list, alphas)
        W_g, xm_g, xs_g, ym_g = fit_global_ridge_dual(np.vstack(X_tr_list), np.vstack(Y_tr_list), best_a_g)
        gr_preds = [
            predict_global_ridge(tr["features"][fn].reshape(len(tr["Y_mm"]), -1), W_g, xm_g, xs_g, ym_g).reshape(-1, *grid_shape)
            for tr in test_trajs
        ]
        ev_g = eval_predictions_dict(gr_preds)
        results_table[f"GlobalRidge::{fn}"] = {
            "best_alpha": best_a_g,
            "overall": ev_g["overall"],
            "per_trajectory": ev_g["per_trajectory"],
        }

        # LocalPatchRidge
        rs = ray_slopes_primary if fn.startswith("2D_") else None
        lp_model = fit_and_cv_local_patch(
            [tr["features"][fn] for tr in train_trajs],
            [tr["Y_mm"] for tr in train_trajs],
            stencil,
            alphas,
            ray_slopes=rs,
        )
        lp_preds = [
            predict_local_patch(tr["features"][fn], stencil, lp_model, grid_shape, ray_slopes=rs)
            for tr in test_trajs
        ]
        stored_preds[fn] = lp_preds
        ev_lp = eval_predictions_dict(lp_preds)
        results_table[f"LocalPatchRidge::{fn}"] = {
            "best_alpha": lp_model["best_alpha"],
            "overall": ev_lp["overall"],
            "per_trajectory": ev_lp["per_trajectory"],
        }

    # Select at least 3 distinct failure cases ranked by LocalPatchRidge::2D_center_plus_shape nrmse_def
    ev_2d_cs = eval_predictions_dict(stored_preds["2D_center_plus_shape"])
    ev_3d_cs = eval_predictions_dict(stored_preds["3D_center_plus_shape"])
    best_per_traj: dict[str, dict[str, Any]] = {}
    for idx_rec, rec_2d in enumerate(ev_2d_cs["records"]):
        tid, step, fi, gt_map, pred_2d, fm_2d = rec_2d
        _, _, _, _, pred_3d, fm_3d = ev_3d_cs["records"][idx_rec]
        cand = {
            "traj_id": tid,
            "step": step,
            "frame_idx": fi,
            "traj_idx": next(i for i, t in enumerate(test_trajs) if t["id"] == tid),
            "nrmse_def_2d": fm_2d["nrmse_def"],
            "nrmse_full_2d": fm_2d["nrmse_full"],
            "peak_amp_err_2d_mm": fm_2d["peak_amp_err_mm"],
            "nrmse_def_3d": fm_3d["nrmse_def"],
            "nrmse_full_3d": fm_3d["nrmse_full"],
            "peak_gt_mm": fm_2d["peak_gt_mm"],
        }
        if tid not in best_per_traj or cand["nrmse_def_2d"] > best_per_traj[tid]["nrmse_def_2d"]:
            best_per_traj[tid] = cand
    failure_cases = sorted(best_per_traj.values(), key=lambda c: c["nrmse_def_2d"], reverse=True)[:3]

    # Save predictions npz for figure rendering (final active frames + failure cases + sample motion)
    save_dict: dict[str, Any] = {"grid_xy_mm": grid_xy_mm}
    for ti, tr in enumerate(test_trajs):
        save_dict[f"gt_{tr['id']}"] = tr["Y_mm"]
        save_dict[f"steps_{tr['id']}"] = tr["steps"]
        for fn in feat_names:
            save_dict[f"pred_{fn}_{tr['id']}"] = stored_preds[fn][ti]
    np.savez(args.runs_dir / "eval_predictions.npz", **save_dict)

    # Non-gating diagnostics: camera stand-off sensitivity (20, 30, 40 mm)
    standoff_diag: dict[str, Any] = {}
    for so_m in cfg["camera_ideal_pinhole"]["standoff_sensitivity_m"]["value"]:
        so_f = float(so_m)
        d_so, oof_so = load_split(so_f, noise_px=0.0)
        rs_so = d_so["train"][0]["ray_slopes"]
        so_res: dict[str, Any] = {"out_of_fov_count": oof_so}
        for fn in ["2D_center", "2D_center_plus_shape"]:
            m_so = fit_and_cv_local_patch(
                [tr["features"][fn] for tr in d_so["train"]],
                [tr["Y_mm"] for tr in d_so["train"]],
                stencil,
                alphas,
                ray_slopes=rs_so,
            )
            preds_so = [
                predict_local_patch(tr["features"][fn], stencil, m_so, grid_shape, ray_slopes=rs_so)
                for tr in d_so["test"]
            ]
            fms = []
            for tr, pr in zip(d_so["test"], preds_so):
                for fi in range(len(pr)):
                    fms.append(compute_frame_metrics(pr[fi], tr["Y_mm"][fi], grid_xy_mm, def_abs_mm, def_rel_peak))
            so_res[fn] = summarize_metrics(fms)
        standoff_diag[f"{int(round(so_f * 1e3))}mm"] = so_res

    # Non-gating diagnostics: test-time 2D boundary localization noise sensitivity (on primary 30 mm model)
    noise_diag: dict[str, Any] = {}
    lp_2d_cs_primary = fit_and_cv_local_patch(
        [tr["features"]["2D_center_plus_shape"] for tr in train_trajs],
        [tr["Y_mm"] for tr in train_trajs],
        stencil,
        alphas,
        ray_slopes=ray_slopes_primary,
    )
    for idx_n, sig in enumerate(cfg["baselines"]["noise_sensitivity_px"]):
        sig_f = float(sig)
        d_nz, _ = load_split(standoff_primary, noise_px=sig_f, seed_offset=100 + idx_n)
        fms = []
        for tr in d_nz["test"]:
            pr = predict_local_patch(
                tr["features"]["2D_center_plus_shape"],
                stencil,
                lp_2d_cs_primary,
                grid_shape,
                ray_slopes=ray_slopes_primary,
            )
            for fi in range(len(pr)):
                fms.append(compute_frame_metrics(pr[fi], tr["Y_mm"][fi], grid_xy_mm, def_abs_mm, def_rel_peak))
        noise_diag[f"{sig_f:.2f}px"] = summarize_metrics(fms)

    # Check pre-declared observability acceptance criteria
    th = cfg["thresholds"]
    m3d = results_table["LocalPatchRidge::3D_center_plus_shape"]["overall"]
    m2d = results_table["LocalPatchRidge::2D_center_plus_shape"]["overall"]
    checks = [
        {
            "name": "Zero out-of-FOV projected aperture samples (primary 30 mm)",
            "threshold": f"<= {int(th['out_of_fov_max'])}",
            "actual": f"{primary_oof}",
            "passed": primary_oof <= int(th["out_of_fov_max"]),
        },
        {
            "name": "3D Oracle (Center+Shape) Median Full-Grid NRMSE",
            "threshold": f"<= {th['oracle_3d_median_full_nrmse_max']}",
            "actual": f"{m3d['nrmse_full_median']:.4f}",
            "passed": m3d["nrmse_full_median"] <= float(th["oracle_3d_median_full_nrmse_max"]),
        },
        {
            "name": "3D Oracle (Center+Shape) Median Deformed-Region NRMSE",
            "threshold": f"<= {th['oracle_3d_median_def_nrmse_max']}",
            "actual": f"{m3d['nrmse_def_median']:.4f}",
            "passed": m3d["nrmse_def_median"] <= float(th["oracle_3d_median_def_nrmse_max"]),
        },
        {
            "name": "3D Oracle (Center+Shape) P90 Full-Grid NRMSE",
            "threshold": f"<= {th['oracle_3d_p90_full_nrmse_max']}",
            "actual": f"{m3d['nrmse_full_p90']:.4f}",
            "passed": m3d["nrmse_full_p90"] <= float(th["oracle_3d_p90_full_nrmse_max"]),
        },
        {
            "name": "Ideal 2D (Center+Shape) Median Full-Grid NRMSE",
            "threshold": f"<= {th['proj_2d_median_full_nrmse_max']}",
            "actual": f"{m2d['nrmse_full_median']:.4f}",
            "passed": m2d["nrmse_full_median"] <= float(th["proj_2d_median_full_nrmse_max"]),
        },
        {
            "name": "Ideal 2D (Center+Shape) Median Deformed-Region NRMSE",
            "threshold": f"<= {th['proj_2d_median_def_nrmse_max']}",
            "actual": f"{m2d['nrmse_def_median']:.4f}",
            "passed": m2d["nrmse_def_median"] <= float(th["proj_2d_median_def_nrmse_max"]),
        },
        {
            "name": "Ideal 2D (Center+Shape) P90 Full-Grid NRMSE",
            "threshold": f"<= {th['proj_2d_p90_full_nrmse_max']}",
            "actual": f"{m2d['nrmse_full_p90']:.4f}",
            "passed": m2d["nrmse_full_p90"] <= float(th["proj_2d_p90_full_nrmse_max"]),
        },
    ]
    passed = all(c["passed"] for c in checks)
    payload = {
        "conditional_scope": "homogeneous_gel_only_virtual_markers",
        "calibration_status": "uncalibrated",
        "train_active_frames": sum(len(tr["Y_mm"]) for tr in train_trajs),
        "test_active_frames": sum(len(tr["Y_mm"]) for tr in test_trajs),
        "primary_standoff_m": standoff_primary,
        "primary_out_of_fov_count": primary_oof,
        "models": results_table,
        "failure_cases": failure_cases,
        "standoff_sensitivity": standoff_diag,
        "boundary_noise_sensitivity": noise_diag,
        "predictions_npz": str(args.runs_dir / "eval_predictions.npz"),
        "checks": checks,
        "passed": passed,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(
        json.dumps(
            {
                "passed": passed,
                "3D_center_shape_med_full": m3d["nrmse_full_median"],
                "3D_center_shape_med_def": m3d["nrmse_def_median"],
                "2D_center_shape_med_full": m2d["nrmse_full_median"],
                "2D_center_shape_med_def": m2d["nrmse_def_median"],
            },
            indent=2,
        )
    )
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
