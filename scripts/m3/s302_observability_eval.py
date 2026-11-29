"""Stage s302: M3 Oracle geometric observability evaluation (delta & 3D surface displacement u) across press/slide/twist."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import yaml

M15_DIR = Path(__file__).resolve().parents[1] / "m1_5"
sys.path.insert(0, str(M15_DIR))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from m3_common import extract_aperture_features  # noqa: E402
from s152_observability_eval import (  # noqa: E402
    assemble_local_patch_design,
    build_local_patch_stencil,
    compute_frame_metrics,
    fit_and_cv_local_patch,
    fit_global_ridge_dual,
    predict_global_ridge,
    predict_local_patch,
    select_alpha_global_ridge_cv,
    summarize_metrics,
    tps_interpolation_matrix,
)


def fit_and_cv_local_patch_multi(
    feat_list: list[np.ndarray],
    Y_list: list[np.ndarray],
    stencil: dict[str, Any],
    alphas: list[float],
    ray_slopes: np.ndarray | None = None,
) -> dict[str, Any]:
    """Multi-output LocalPatchRidge (exact LOOCV across trajectories for 3D vector field (nx, ny, C))."""
    n_trajs = len(feat_list)
    n_out = Y_list[0].shape[-1]
    X_trajs = [assemble_local_patch_design(f, stencil, ray_slopes) for f in feat_list]
    y_trajs = [y.reshape(-1, n_out) for y in Y_list]

    counts = [len(y) for y in y_trajs]
    sum_X = [np.sum(X, axis=0) for X in X_trajs]
    sum_Y = [np.sum(Y, axis=0) for Y in y_trajs]
    XX_t = [X.T @ X for X in X_trajs]
    XY_t = [X.T @ Y for X, Y in zip(X_trajs, y_trajs)]

    tot_N = sum(counts)
    tot_sumX = np.sum(sum_X, axis=0)
    tot_sumY = np.sum(sum_Y, axis=0)
    tot_XX = np.sum(XX_t, axis=0)
    tot_XY = np.sum(XY_t, axis=0)
    dim = tot_XX.shape[0]

    def solve_subset(n_sub: int, sX: np.ndarray, sY: np.ndarray, XX: np.ndarray, XY: np.ndarray, alpha: float):
        xm = sX / n_sub
        ym = sY / n_sub
        var = np.maximum(np.diag(XX) / n_sub - xm * xm, 1e-12)
        xs = np.sqrt(var)
        xs[0] = 1.0
        C_XX = (XX - n_sub * np.outer(xm, xm)) / np.outer(xs, xs)
        C_XY = (XY - n_sub * np.outer(xm, ym)) / xs[:, None]
        reg = alpha * np.eye(dim)
        reg[0, 0] = 0.0
        W_std = np.linalg.solve(C_XX + reg, C_XY)
        return W_std, xm, xs, ym

    cv_scores: dict[float, float] = {}
    for alpha in alphas:
        sq_errs = []
        for k in range(n_trajs):
            n_sub = tot_N - counts[k]
            W_std, xm, xs, ym = solve_subset(
                n_sub,
                tot_sumX - sum_X[k],
                tot_sumY - sum_Y[k],
                tot_XX - XX_t[k],
                tot_XY - XY_t[k],
                alpha,
            )
            pred = ((X_trajs[k] - xm) / xs) @ W_std + ym[None, :]
            sq_errs.append(float(np.mean((pred - y_trajs[k]) ** 2)))
        cv_scores[alpha] = float(np.mean(sq_errs))

    best_alpha = min(alphas, key=lambda a: cv_scores[a])
    W_std, xm, xs, ym = solve_subset(tot_N, tot_sumX, tot_sumY, tot_XX, tot_XY, best_alpha)
    return {
        "best_alpha": float(best_alpha),
        "cv_scores": {str(k): v for k, v in cv_scores.items()},
        "W_std": W_std,
        "x_mean": xm,
        "x_std": xs,
        "y_mean": ym,
    }


def predict_local_patch_multi(
    feat_frames: np.ndarray,
    stencil: dict[str, Any],
    model: dict[str, Any],
    grid_shape: tuple[int, int],
    ray_slopes: np.ndarray | None = None,
) -> np.ndarray:
    n_out = len(model["y_mean"])
    X = assemble_local_patch_design(feat_frames, stencil, ray_slopes)
    pred = ((X - model["x_mean"]) / model["x_std"]) @ model["W_std"] + model["y_mean"][None, :]
    return pred.reshape(len(feat_frames), grid_shape[0], grid_shape[1], n_out)


def compute_disp_frame_metrics(
    pred_u_mm: np.ndarray,
    gt_u_mm: np.ndarray,
    delta_gt_mm: np.ndarray,
    def_abs_mm: float,
    def_rel_peak: float,
) -> dict[str, float]:
    peak_delta = float(np.max(delta_gt_mm))
    uxy_gt = np.hypot(gt_u_mm[:, :, 0], gt_u_mm[:, :, 1])
    peak_uxy = float(np.max(uxy_gt))

    err = pred_u_mm - gt_u_mm
    sq_vec = np.sum(err * err, axis=-1)
    sq_xy = err[:, :, 0] ** 2 + err[:, :, 1] ** 2
    sq_z = err[:, :, 2] ** 2

    mask_def = delta_gt_mm >= max(def_abs_mm, def_rel_peak * peak_delta)
    if not np.any(mask_def):
        mask_def = delta_gt_mm >= 0.5 * peak_delta

    rmse_vec_full = float(np.sqrt(np.mean(sq_vec)))
    rmse_vec_def = float(np.sqrt(np.mean(sq_vec[mask_def])))
    rmse_xy_full = float(np.sqrt(np.mean(sq_xy)))
    rmse_xy_def = float(np.sqrt(np.mean(sq_xy[mask_def])))
    rmse_z_def = float(np.sqrt(np.mean(sq_z[mask_def])))

    return {
        "peak_delta_mm": peak_delta,
        "peak_uxy_mm": peak_uxy,
        "vec_rmse_full_mm": rmse_vec_full,
        "vec_nrmse_full": rmse_vec_full / peak_delta,
        "vec_rmse_def_mm": rmse_vec_def,
        "vec_nrmse_def": rmse_vec_def / peak_delta,
        "uxy_rmse_full_mm": rmse_xy_full,
        "uxy_rmse_def_mm": rmse_xy_def,
        "uxy_nrmse_def_vs_delta": rmse_xy_def / peak_delta,
        "uxy_nrmse_def_vs_uxy": rmse_xy_def / max(peak_uxy, 1e-6),
        "uz_nrmse_def": rmse_z_def / peak_delta,
    }


def summarize_disp_metrics(fms: list[dict[str, float]]) -> dict[str, float]:
    out: dict[str, float] = {"n_frames": len(fms)}
    if not fms:
        return out
    keys = [
        "vec_rmse_full_mm",
        "vec_nrmse_full",
        "vec_rmse_def_mm",
        "vec_nrmse_def",
        "uxy_rmse_full_mm",
        "uxy_rmse_def_mm",
        "uxy_nrmse_def_vs_delta",
        "uxy_nrmse_def_vs_uxy",
        "uz_nrmse_def",
    ]
    for k in keys:
        vals = np.asarray([m[k] for m in fms], dtype=np.float64)
        out[f"{k}_median"] = float(np.median(vals))
        out[f"{k}_p90"] = float(np.percentile(vals, 90))
        out[f"{k}_max"] = float(np.max(vals))
    return out


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--s301-json", required=True, type=Path)
    parser.add_argument("--runs-dir", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()

    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    s301 = json.loads(args.s301_json.read_text(encoding="utf-8"))
    twin_root = Path(__file__).resolve().parents[2]

    cal_path = twin_root.parent / cfg["camera_ideal_pinhole"]["calibration_file"]["value"]
    cal = json.loads(cal_path.read_text(encoding="utf-8"))
    K = np.asarray(cal["camera_matrix"], dtype=np.float64)
    img_sz = tuple(int(x) for x in cfg["camera_ideal_pinhole"]["image_size_px"]["value"])
    standoff_primary = float(cfg["camera_ideal_pinhole"]["cam_to_gel_bottom_m"]["value"])
    gel_h = float(cfg["gel_block"]["size_m"]["value"][2])

    film_cfg = cfg["paper_film"]
    nx_h, ny_h = [int(x) for x in film_cfg["grid_count"]["value"]]
    pitch_m = float(film_cfg["pitch_m"]["value"])
    r_ap_m = 0.5 * float(film_cfg["aperture_diameter_m"]["value"])
    cx_vals = (np.arange(nx_h) - 0.5 * (nx_h - 1)) * pitch_m * 1e3
    cy_vals = (np.arange(ny_h) - 0.5 * (ny_h - 1)) * pitch_m * 1e3
    gx_h, gy_h = np.meshgrid(cx_vals, cy_vals, indexing="ij")
    centers_rest_xy_mm = np.stack([gx_h, gy_h], axis=-1)

    eg_cfg = cfg["evaluation_grid"]
    min_peak_m = float(eg_cfg["active_frame_min_peak_delta_m"]["value"])
    def_abs_mm = float(eg_cfg["deformed_region_abs_min_m"]["value"]) * 1e3
    def_rel_peak = float(eg_cfg["deformed_region_rel_peak"]["value"])
    alphas = [float(a) for a in cfg["baselines"]["ridge_alphas"]]
    patch_sz = int(cfg["baselines"]["local_patch_size"])

    train_ids = {t["id"] for t in cfg["trajectories"]["train"]}
    test_ids = {t["id"] for t in cfg["trajectories"]["test"]}
    assert train_ids.isdisjoint(test_ids)

    def load_split(standoff_m: float, noise_px: float = 0.0, seed_offset: int = 0) -> tuple[dict[str, list[dict[str, Any]]], int]:
        rng = np.random.default_rng(int(cfg["seed"]["value"]) + seed_offset)
        data: dict[str, list[dict[str, Any]]] = {"train": [], "test": []}
        max_oof = 0
        for tr in s301["trajectories"]:
            d = np.load(tr["npz_path"])
            mask = d["peak_delta_m"] >= min_peak_m
            idx_act = np.where(mask)[0]
            X0_b = d["X_boundary_settled"]
            Xb_all = d["X_boundary"][idx_act]
            X0_t = d["X_boundary_top_settled"]
            Xt_all = d["X_boundary_top"][idx_act]
            deltas_mm = d["delta_grid_gt"][idx_act] * 1e3
            u_mm = d["u_grid_gt"][idx_act] * 1e3

            f_sets: dict[str, list[np.ndarray]] = {
                "3D_center": [],
                "3D_center_plus_shape": [],
                "2D_center": [],
                "2D_center_plus_shape": [],
                "3D_dual_face": [],
                "persp_dz_mm": [],
            }
            ray_slopes = None
            for fi in range(len(idx_act)):
                fe = extract_aperture_features(
                    X0=X0_b,
                    Xt=Xb_all[fi],
                    K=K,
                    image_size_px=img_sz,
                    cam_to_gel_bottom_m=standoff_m,
                    gel_thickness_m=gel_h,
                    r_ap_m=r_ap_m,
                    boundary_noise_px=noise_px,
                    rng=rng,
                )
                fe_top = extract_aperture_features(
                    X0=X0_t,
                    Xt=Xt_all[fi],
                    K=K,
                    image_size_px=img_sz,
                    cam_to_gel_bottom_m=standoff_m,
                    gel_thickness_m=gel_h,
                    r_ap_m=r_ap_m,
                    boundary_noise_px=0.0,
                    rng=None,
                )
                max_oof = max(max_oof, fe["out_of_fov_count"])
                ray_slopes = fe["ray_slopes"]
                for k in ["3D_center", "3D_center_plus_shape", "2D_center", "2D_center_plus_shape"]:
                    f_sets[k].append(fe[k])
                f_sets["3D_dual_face"].append(np.hstack([fe["3D_center_plus_shape"], fe_top["3D_center"] - fe["3D_center"]]))
                f_sets["persp_dz_mm"].append(fe["persp_dz_mm"])

            motion_start = int(tr["settle_steps"]) + int(tr["press_steps"])
            data[tr["split"]].append({
                "id": tr["id"],
                "regime": tr["regime"],
                "shape": tr["shape"],
                "mode": tr["mode"],
                "steps": d["steps"][idx_act],
                "motion_phase_mask": d["steps"][idx_act] > motion_start,
                "grid_xy_mm": d["grid_xy"] * 1e3,
                "Y_delta_mm": deltas_mm,
                "Y_u_mm": u_mm,
                "ray_slopes": ray_slopes,
                "features": {k: np.asarray(v, dtype=np.float64) for k, v in f_sets.items()},
            })
        return data, max_oof

    primary_data, primary_oof = load_split(standoff_primary, noise_px=0.0)
    train_trajs = primary_data["train"]
    test_trajs = primary_data["test"]
    grid_xy_mm = train_trajs[0]["grid_xy_mm"]
    grid_shape = grid_xy_mm.shape[:2]
    ray_slopes_primary = train_trajs[0]["ray_slopes"]
    stencil = build_local_patch_stencil(grid_xy_mm, centers_rest_xy_mm, patch_size=patch_sz)
    M_tps = tps_interpolation_matrix(centers_rest_xy_mm.reshape(-1, 2), grid_xy_mm.reshape(-1, 2), reg=1e-8)

    def eval_delta_preds(preds_per_traj: list[np.ndarray]) -> dict[str, Any]:
        all_fm: list[dict[str, float]] = []
        by_regime: dict[str, list[dict[str, float]]] = {"press": [], "slide": [], "twist": [], "slide_motion": [], "twist_motion": []}
        per_traj: dict[str, Any] = {}
        records: list[tuple[str, str, int, int, np.ndarray, np.ndarray, dict[str, float]]] = []
        for tr, pr in zip(test_trajs, preds_per_traj):
            tfms = []
            for fi in range(len(pr)):
                fm = compute_frame_metrics(pr[fi], tr["Y_delta_mm"][fi], grid_xy_mm, def_abs_mm, def_rel_peak)
                tfms.append(fm)
                all_fm.append(fm)
                by_regime[tr["regime"]].append(fm)
                if tr["regime"] in ("slide", "twist") and bool(tr["motion_phase_mask"][fi]):
                    by_regime[f"{tr['regime']}_motion"].append(fm)
                records.append((tr["id"], tr["regime"], int(tr["steps"][fi]), fi, tr["Y_delta_mm"][fi], pr[fi], fm))
            per_traj[tr["id"]] = summarize_metrics(tfms)
        return {
            "overall": summarize_metrics(all_fm),
            "by_regime": {r: summarize_metrics(v) for r, v in by_regime.items() if v},
            "per_trajectory": per_traj,
            "records": records,
        }

    def eval_disp_preds(preds_per_traj: list[np.ndarray]) -> dict[str, Any]:
        all_fm: list[dict[str, float]] = []
        by_regime: dict[str, list[dict[str, float]]] = {"press": [], "slide": [], "twist": [], "slide_motion": [], "twist_motion": []}
        per_traj: dict[str, Any] = {}
        for tr, pr in zip(test_trajs, preds_per_traj):
            tfms = []
            for fi in range(len(pr)):
                fm = compute_disp_frame_metrics(pr[fi], tr["Y_u_mm"][fi], tr["Y_delta_mm"][fi], def_abs_mm, def_rel_peak)
                tfms.append(fm)
                all_fm.append(fm)
                by_regime[tr["regime"]].append(fm)
                if tr["regime"] in ("slide", "twist") and bool(tr["motion_phase_mask"][fi]):
                    by_regime[f"{tr['regime']}_motion"].append(fm)
            per_traj[tr["id"]] = summarize_disp_metrics(tfms)
        return {
            "overall": summarize_disp_metrics(all_fm),
            "by_regime": {r: summarize_disp_metrics(v) for r, v in by_regime.items() if v},
            "per_trajectory": per_traj,
        }

    delta_models_res: dict[str, Any] = {}
    disp_models_res: dict[str, Any] = {}
    stored_delta: dict[str, list[np.ndarray]] = {}
    stored_u: dict[str, list[np.ndarray]] = {}

    # 1) TPS zero-shot on delta
    tps_3d = [((-tr["features"]["3D_center"][:, :, 2]) @ M_tps.T).reshape(-1, *grid_shape) for tr in test_trajs]
    tps_2d = [(tr["features"]["persp_dz_mm"] @ M_tps.T).reshape(-1, *grid_shape) for tr in test_trajs]
    delta_models_res["TPS::3D_center_dz"] = {k: v for k, v in eval_delta_preds(tps_3d).items() if k != "records"}
    delta_models_res["TPS::2D_area_perspective"] = {k: v for k, v in eval_delta_preds(tps_2d).items() if k != "records"}

    # 2) GlobalRidge + LocalPatchRidge on delta & LocalPatchRidge on 3D displacement u
    feat_names = ["3D_center", "3D_center_plus_shape", "2D_center", "2D_center_plus_shape", "3D_dual_face"]
    lp_u_models: dict[str, dict[str, Any]] = {}
    lp_delta_models: dict[str, dict[str, Any]] = {}

    for fn in feat_names:
        rs = ray_slopes_primary if fn.startswith("2D_") else None
        if fn != "3D_dual_face":
            X_tr_g = [tr["features"][fn].reshape(len(tr["Y_delta_mm"]), -1) for tr in train_trajs]
            Y_tr_g = [tr["Y_delta_mm"].reshape(len(tr["Y_delta_mm"]), -1) for tr in train_trajs]
            best_ag, _ = select_alpha_global_ridge_cv(X_tr_g, Y_tr_g, alphas)
            W_g, xm_g, xs_g, ym_g = fit_global_ridge_dual(np.vstack(X_tr_g), np.vstack(Y_tr_g), best_ag)
            gr_preds = [predict_global_ridge(tr["features"][fn].reshape(len(tr["Y_delta_mm"]), -1), W_g, xm_g, xs_g, ym_g).reshape(-1, *grid_shape) for tr in test_trajs]
            ev_g = eval_delta_preds(gr_preds)
            delta_models_res[f"GlobalRidge::{fn}"] = {"best_alpha": best_ag, **{k: v for k, v in ev_g.items() if k != "records"}}

        # LocalPatchRidge for delta
        lp_d = fit_and_cv_local_patch([tr["features"][fn] for tr in train_trajs], [tr["Y_delta_mm"] for tr in train_trajs], stencil, alphas, ray_slopes=rs)
        lp_delta_models[fn] = lp_d
        lp_d_preds = [predict_local_patch(tr["features"][fn], stencil, lp_d, grid_shape, ray_slopes=rs) for tr in test_trajs]
        stored_delta[fn] = lp_d_preds
        ev_lp_d = eval_delta_preds(lp_d_preds)
        delta_models_res[f"LocalPatchRidge::{fn}"] = {"best_alpha": lp_d["best_alpha"], **{k: v for k, v in ev_lp_d.items() if k != "records"}}

        # LocalPatchRidge for 3D surface displacement u = (ux, uy, uz)
        lp_u = fit_and_cv_local_patch_multi([tr["features"][fn] for tr in train_trajs], [tr["Y_u_mm"] for tr in train_trajs], stencil, alphas, ray_slopes=rs)
        lp_u_models[fn] = lp_u
        lp_u_preds = [predict_local_patch_multi(tr["features"][fn], stencil, lp_u, grid_shape, ray_slopes=rs) for tr in test_trajs]
        stored_u[fn] = lp_u_preds
        disp_models_res[f"LocalPatchRidge::{fn}"] = {"best_alpha": lp_u["best_alpha"], **eval_disp_preds(lp_u_preds)}

    # Worst 3 distinct failure cases by LocalPatchRidge::2D_center_plus_shape delta nrmse_def
    ev_2d_cs = eval_delta_preds(stored_delta["2D_center_plus_shape"])
    ev_3d_cs = eval_delta_preds(stored_delta["3D_center_plus_shape"])
    best_per_traj: dict[str, dict[str, Any]] = {}
    for rec_i, rec_2d in enumerate(ev_2d_cs["records"]):
        tid, reg, step, fi, gt_map, pred_2d, fm_2d = rec_2d
        _, _, _, _, _, pred_3d, fm_3d = ev_3d_cs["records"][rec_i]
        cand = {
            "traj_id": tid,
            "regime": reg,
            "step": step,
            "frame_idx": fi,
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

    # Save predictions npz
    save_dict: dict[str, Any] = {"grid_xy_mm": grid_xy_mm}
    for ti, tr in enumerate(test_trajs):
        save_dict[f"gt_delta_{tr['id']}"] = tr["Y_delta_mm"]
        save_dict[f"gt_u_{tr['id']}"] = tr["Y_u_mm"]
        save_dict[f"steps_{tr['id']}"] = tr["steps"]
        for fn in ["3D_center", "3D_center_plus_shape", "2D_center", "2D_center_plus_shape"]:
            save_dict[f"pred_delta_{fn}_{tr['id']}"] = stored_delta[fn][ti]
            save_dict[f"pred_u_{fn}_{tr['id']}"] = stored_u[fn][ti]
    np.savez(args.runs_dir / "eval_predictions.npz", **save_dict)

    # Non-gating sensitivities: T_CS standoff (20, 30, 40 mm) & boundary noise sigma (0.00..0.25 px)
    standoff_diag: dict[str, Any] = {}
    for so_m in cfg["camera_ideal_pinhole"]["standoff_sensitivity_m"]["value"]:
        so_f = float(so_m)
        d_so, oof_so = load_split(so_f, noise_px=0.0)
        rs_so = d_so["train"][0]["ray_slopes"]
        so_res: dict[str, Any] = {"out_of_fov_count": oof_so}
        for fn in ["2D_center", "2D_center_plus_shape"]:
            md_so = fit_and_cv_local_patch([tr["features"][fn] for tr in d_so["train"]], [tr["Y_delta_mm"] for tr in d_so["train"]], stencil, alphas, ray_slopes=rs_so)
            mu_so = fit_and_cv_local_patch_multi([tr["features"][fn] for tr in d_so["train"]], [tr["Y_u_mm"] for tr in d_so["train"]], stencil, alphas, ray_slopes=rs_so)
            fms_d, fms_u = [], []
            for tr in d_so["test"]:
                pd = predict_local_patch(tr["features"][fn], stencil, md_so, grid_shape, ray_slopes=rs_so)
                pu = predict_local_patch_multi(tr["features"][fn], stencil, mu_so, grid_shape, ray_slopes=rs_so)
                for fi in range(len(pd)):
                    fms_d.append(compute_frame_metrics(pd[fi], tr["Y_delta_mm"][fi], grid_xy_mm, def_abs_mm, def_rel_peak))
                    fms_u.append(compute_disp_frame_metrics(pu[fi], tr["Y_u_mm"][fi], tr["Y_delta_mm"][fi], def_abs_mm, def_rel_peak))
            so_res[fn] = {"delta": summarize_metrics(fms_d), "disp_3d": summarize_disp_metrics(fms_u)}
        standoff_diag[f"{int(round(so_f * 1e3))}mm"] = so_res

    noise_diag: dict[str, Any] = {}
    for idx_n, sig in enumerate(cfg["baselines"]["noise_sensitivity_px"]):
        sig_f = float(sig)
        d_nz, _ = load_split(standoff_primary, noise_px=sig_f, seed_offset=100 + idx_n)
        fms_d, fms_u = [], []
        for tr in d_nz["test"]:
            pd = predict_local_patch(tr["features"]["2D_center_plus_shape"], stencil, lp_delta_models["2D_center_plus_shape"], grid_shape, ray_slopes=ray_slopes_primary)
            pu = predict_local_patch_multi(tr["features"]["2D_center_plus_shape"], stencil, lp_u_models["2D_center_plus_shape"], grid_shape, ray_slopes=ray_slopes_primary)
            for fi in range(len(pd)):
                fms_d.append(compute_frame_metrics(pd[fi], tr["Y_delta_mm"][fi], grid_xy_mm, def_abs_mm, def_rel_peak))
                fms_u.append(compute_disp_frame_metrics(pu[fi], tr["Y_u_mm"][fi], tr["Y_delta_mm"][fi], def_abs_mm, def_rel_peak))
        noise_diag[f"{sig_f:.2f}px"] = {"delta": summarize_metrics(fms_d), "disp_3d": summarize_disp_metrics(fms_u)}

    # Read-only M1.5 comparison
    m15_ref: dict[str, Any] = {}
    m15_base_p = twin_root / "reports" / "m1_5" / "s152_observability.json"
    m15_zd_p = twin_root / "reports" / "m1_5" / "s154_zero_dilation_ablation.json"
    if m15_base_p.exists():
        m15b = json.loads(m15_base_p.read_text(encoding="utf-8"))
        m15_ref["gel_only_3D_CS"] = m15b["models"]["LocalPatchRidge::3D_center_plus_shape"]["overall"]
        m15_ref["gel_only_2D_CS"] = m15b["models"]["LocalPatchRidge::2D_center_plus_shape"]["overall"]
    if m15_zd_p.exists():
        m15z = json.loads(m15_zd_p.read_text(encoding="utf-8"))
        m15_ref["rigid_A1_2D_CS"] = m15z["variants"]["A1_rigid_gel_center"]["2D_center_plus_shape"]["overall"]
        m15_ref["pure_persp_A2_2D_CS"] = m15z["variants"]["A2_rigid_pure_persp_tilt"]["2D_center_plus_shape"]["overall"]
        m15_ref["noise_0p05px"] = {k: m15z["noise_sweep"][k]["0.05px"] for k in ("gel_only", "A1_rigid_gel_center", "A2_rigid_pure_persp_tilt")}
    m3_stiff_p = twin_root / "reports" / "m3" / "s302_observability.json"
    if m3_stiff_p.exists() and m3_stiff_p.resolve() != args.out.resolve():
        m3s = json.loads(m3_stiff_p.read_text(encoding="utf-8"))
        m3_s301_p = twin_root / "reports" / "m3" / "s301_trajectories.json"
        max_dA_stiff_pct = 1.16
        if m3_s301_p.exists():
            m3_s301 = json.loads(m3_s301_p.read_text(encoding="utf-8"))
            max_dA_stiff_pct = max(r["max_abs_dA_all_steps"] for r in m3_s301["trajectories"]) * 100.0
        m15_ref["m3_stiff_2gpa"] = {
            "delta_2D_CS": m3s["delta_models"]["LocalPatchRidge::2D_center_plus_shape"]["overall"],
            "u3d_2D_CS": m3s["displacement_3d_models"]["LocalPatchRidge::2D_center_plus_shape"]["overall"],
            "slide_motion_u2d": m3s["displacement_3d_models"]["LocalPatchRidge::2D_center_plus_shape"]["by_regime"]["slide_motion"],
            "noise_0p05px_delta": m3s["boundary_noise_sensitivity"]["0.05px"]["delta"],
            "max_dA_pct": max_dA_stiff_pct,
        }
    m3_soft_z20_p = twin_root / "reports" / "m3_soft_film" / "s302_observability.json"
    if m3_soft_z20_p.exists() and m3_soft_z20_p.resolve() != args.out.resolve():
        m3z = json.loads(m3_soft_z20_p.read_text(encoding="utf-8"))
        m3_z20_s301_p = twin_root / "reports" / "m3_soft_film" / "s301_trajectories.json"
        max_dA_z20_pct = 0.0
        if m3_z20_s301_p.exists():
            m3_z20_s301 = json.loads(m3_z20_s301_p.read_text(encoding="utf-8"))
            max_dA_z20_pct = max(r["max_abs_dA_all_steps"] for r in m3_z20_s301["trajectories"]) * 100.0
        m15_ref["m3_soft_z20"] = {
            "delta_2D_CS": m3z["delta_models"]["LocalPatchRidge::2D_center_plus_shape"]["overall"],
            "u3d_2D_CS": m3z["displacement_3d_models"]["LocalPatchRidge::2D_center_plus_shape"]["overall"],
            "noise_0p05px_delta": m3z["boundary_noise_sensitivity"]["0.05px"]["delta"],
            "max_dA_pct": max_dA_z20_pct,
        }

    # Gating checks
    th = cfg["thresholds"]
    d3d = delta_models_res["LocalPatchRidge::3D_center_plus_shape"]
    d2d = delta_models_res["LocalPatchRidge::2D_center_plus_shape"]
    u3d = disp_models_res["LocalPatchRidge::3D_center_plus_shape"]["overall"]
    u2d = disp_models_res["LocalPatchRidge::2D_center_plus_shape"]["overall"]

    checks = [
        {"name": "Zero out-of-FOV projected aperture samples (primary 30 mm)", "threshold": f"<= {int(th['out_of_fov_max'])}", "actual": f"{primary_oof}", "passed": primary_oof <= int(th["out_of_fov_max"])},
        {"name": "Delta 3D C+S Median Full-Grid NRMSE", "threshold": f"<= {th['delta_3d_med_full_nrmse_max']}", "actual": f"{d3d['overall']['nrmse_full_median']:.4f}", "passed": d3d["overall"]["nrmse_full_median"] <= float(th["delta_3d_med_full_nrmse_max"])},
        {"name": "Delta 3D C+S Median Deformed-Region NRMSE", "threshold": f"<= {th['delta_3d_med_def_nrmse_max']}", "actual": f"{d3d['overall']['nrmse_def_median']:.4f}", "passed": d3d["overall"]["nrmse_def_median"] <= float(th["delta_3d_med_def_nrmse_max"])},
        {"name": "Delta 3D C+S P90 Full-Grid NRMSE", "threshold": f"<= {th['delta_3d_p90_full_nrmse_max']}", "actual": f"{d3d['overall']['nrmse_full_p90']:.4f}", "passed": d3d["overall"]["nrmse_full_p90"] <= float(th["delta_3d_p90_full_nrmse_max"])},
        {"name": "Delta 2D C+S Median Full-Grid NRMSE", "threshold": f"<= {th['delta_2d_med_full_nrmse_max']}", "actual": f"{d2d['overall']['nrmse_full_median']:.4f}", "passed": d2d["overall"]["nrmse_full_median"] <= float(th["delta_2d_med_full_nrmse_max"])},
        {"name": "Delta 2D C+S Median Deformed-Region NRMSE", "threshold": f"<= {th['delta_2d_med_def_nrmse_max']}", "actual": f"{d2d['overall']['nrmse_def_median']:.4f}", "passed": d2d["overall"]["nrmse_def_median"] <= float(th["delta_2d_med_def_nrmse_max"])},
        {"name": "Delta 2D C+S P90 Full-Grid NRMSE", "threshold": f"<= {th['delta_2d_p90_full_nrmse_max']}", "actual": f"{d2d['overall']['nrmse_full_p90']:.4f}", "passed": d2d["overall"]["nrmse_full_p90"] <= float(th["delta_2d_p90_full_nrmse_max"])},
        {"name": "3D Disp u (3D C+S) Median Full-Grid Vec NRMSE", "threshold": f"<= {th['u3d_3d_med_full_nrmse_max']}", "actual": f"{u3d['vec_nrmse_full_median']:.4f}", "passed": u3d["vec_nrmse_full_median"] <= float(th["u3d_3d_med_full_nrmse_max"])},
        {"name": "3D Disp u (3D C+S) Median Deformed-Region Vec NRMSE", "threshold": f"<= {th['u3d_3d_med_def_nrmse_max']}", "actual": f"{u3d['vec_nrmse_def_median']:.4f}", "passed": u3d["vec_nrmse_def_median"] <= float(th["u3d_3d_med_def_nrmse_max"])},
        {"name": "3D Disp u (2D C+S) Median Full-Grid Vec NRMSE", "threshold": f"<= {th['u3d_2d_med_full_nrmse_max']}", "actual": f"{u2d['vec_nrmse_full_median']:.4f}", "passed": u2d["vec_nrmse_full_median"] <= float(th["u3d_2d_med_full_nrmse_max"])},
        {"name": "3D Disp u (2D C+S) Median Deformed-Region Vec NRMSE", "threshold": f"<= {th['u3d_2d_med_def_nrmse_max']}", "actual": f"{u2d['vec_nrmse_def_median']:.4f}", "passed": u2d["vec_nrmse_def_median"] <= float(th["u3d_2d_med_def_nrmse_max"])},
    ]
    for reg in ("press", "slide", "twist"):
        val = d2d["by_regime"][reg]["nrmse_def_median"]
        checks.append({
            "name": f"Regime Delta 2D C+S Def Med NRMSE ({reg})",
            "threshold": f"<= {th['regime_delta_2d_med_def_nrmse_max']}",
            "actual": f"{val:.4f}",
            "passed": val <= float(th["regime_delta_2d_med_def_nrmse_max"]),
        })

    passed = all(c["passed"] for c in checks)
    payload = {
        "conditional_scope": cfg["conditional_scope"],
        "calibration_status": cfg["calibration_status"],
        "train_active_frames": sum(len(tr["Y_delta_mm"]) for tr in train_trajs),
        "test_active_frames": sum(len(tr["Y_delta_mm"]) for tr in test_trajs),
        "primary_standoff_m": standoff_primary,
        "primary_out_of_fov_count": primary_oof,
        "delta_models": delta_models_res,
        "displacement_3d_models": disp_models_res,
        "failure_cases": failure_cases,
        "standoff_sensitivity": standoff_diag,
        "boundary_noise_sensitivity": noise_diag,
        "m15_comparison": m15_ref,
        "predictions_npz": str(args.runs_dir / "eval_predictions.npz"),
        "checks": checks,
        "passed": passed,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps({"passed": passed, "delta_2d_def": d2d["overall"]["nrmse_def_median"], "u3d_2d_def": u2d["vec_nrmse_def_median"]}, indent=2))
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
