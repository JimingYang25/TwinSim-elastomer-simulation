"""Stage s154: M1.5 Option A Zero-Dilation (Inextensible Aperture) Ablation."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import matplotlib  # type: ignore
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # type: ignore
import numpy as np
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))
from m15_common import build_virtual_apertures, extract_aperture_features
from s152_observability_eval import (
    build_local_patch_stencil,
    compute_frame_metrics,
    fit_and_cv_local_patch,
    predict_local_patch,
    summarize_metrics,
)


def project_rigid_apertures(
    X0: np.ndarray,
    Xt: np.ndarray,
    zero_lateral_center: bool = False,
) -> np.ndarray:
    """Project each aperture's deformed boundary onto its exact best-fit SO(3) rigid circle (zero 3D dilation).

    Parameters
    ----------
    X0, Xt : (256, M, 3) rest/settled and current 3D boundary points.
    zero_lateral_center : if False (A1), preserves gel center motion (dc_x, dc_y, dc_z).
                          if True (A2), keeps (x0, y0) fixed laterally and retains only dz + 3D rotation R.
    """
    n_ap = X0.shape[0]
    c0 = np.mean(X0, axis=1)
    ct = np.mean(Xt, axis=1)
    Q0 = X0 - c0[:, None, :]
    Qt = Xt - ct[:, None, :]
    X_out = np.empty_like(Xt)

    for i in range(n_ap):
        H = Q0[i].T @ Qt[i]
        U, _, Vt = np.linalg.svd(H)
        d = float(np.linalg.det(Vt.T @ U.T))
        S_fix = np.diag([1.0, 1.0, 1.0 if d >= 0.0 else -1.0])
        R = Vt.T @ S_fix @ U.T
        if R[2, 2] <= 0.0:
            raise AssertionError(f"Aperture {i} inverted normal R[2,2]={R[2,2]}")
        if np.linalg.norm(R.T @ R - np.eye(3)) >= 1e-11:
            raise AssertionError(f"Aperture {i} rotation not orthogonal")
        if zero_lateral_center:
            center_use = np.array([c0[i, 0], c0[i, 1], ct[i, 2]], dtype=np.float64)
        else:
            center_use = ct[i]
        X_out[i] = center_use[None, :] + (Q0[i] @ R.T)
    return X_out


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--s151-json", required=True, type=Path)
    parser.add_argument("--s152-json", required=True, type=Path)
    parser.add_argument("--runs-dir", required=True, type=Path)
    parser.add_argument("--out-dir", required=True, type=Path)
    args = parser.parse_args()

    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    s151 = json.loads(args.s151_json.read_text(encoding="utf-8"))
    s152 = json.loads(args.s152_json.read_text(encoding="utf-8"))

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
    feat_names = ["3D_center", "3D_center_plus_shape", "2D_center", "2D_center_plus_shape"]

    # Cache trajectories and precompute rigid SO(3) A1 and A2 point clouds
    raw_cache: list[dict[str, Any]] = []
    max_dA3d_check = {"A1_rigid_gel_center": 0.0, "A2_rigid_pure_persp_tilt": 0.0}
    max_dA2d_seen = {"gel_only": 0.0, "A1_rigid_gel_center": 0.0, "A2_rigid_pure_persp_tilt": 0.0}

    for tr in s151["trajectories"]:
        d = np.load(tr["npz_path"])
        idx_act = np.where(d["peak_delta_m"] >= min_peak_m)[0]
        X0 = d["X_boundary_settled"]
        Xt_raw = d["X_boundary"][idx_act]
        Xt_a1 = np.empty_like(Xt_raw)
        Xt_a2 = np.empty_like(Xt_raw)
        for fi in range(len(idx_act)):
            Xt_a1[fi] = project_rigid_apertures(X0, Xt_raw[fi], zero_lateral_center=False)
            Xt_a2[fi] = project_rigid_apertures(X0, Xt_raw[fi], zero_lateral_center=True)
        raw_cache.append({
            "id": tr["id"],
            "split": tr["split"],
            "shape": tr["shape"],
            "mode": tr["mode"],
            "steps": d["steps"][idx_act],
            "grid_xy_mm": d["grid_xy"] * 1e3,
            "Y_mm": d["delta_grid_gt"][idx_act] * 1e3,
            "X0": X0,
            "gel_only": Xt_raw,
            "A1_rigid_gel_center": Xt_a1,
            "A2_rigid_pure_persp_tilt": Xt_a2,
        })

    grid_xy_mm = raw_cache[0]["grid_xy_mm"]
    grid_shape = grid_xy_mm.shape[:2]
    stencil = build_local_patch_stencil(grid_xy_mm, centers_rest_xy_mm, patch_size=patch_sz)

    def extract_variant_split(
        variant: str,
        standoff_m: float,
        noise_px: float = 0.0,
        seed_offset: int = 0,
    ) -> tuple[list[dict[str, Any]], list[dict[str, Any]], int]:
        rng = np.random.default_rng(int(cfg["seed"]["value"]) + seed_offset)
        train_list: list[dict[str, Any]] = []
        test_list: list[dict[str, Any]] = []
        max_oof = 0
        for rc in raw_cache:
            X0 = rc["X0"]
            Xt_seq = rc[variant]
            f_sets: dict[str, list[np.ndarray]] = {fn: [] for fn in feat_names}
            ray_slopes = None
            for fi in range(len(Xt_seq)):
                fe = extract_aperture_features(
                    X0=X0,
                    Xt=Xt_seq[fi],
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
                if noise_px == 0.0 and abs(standoff_m - standoff_primary) < 1e-9:
                    dA3d = float(np.max(np.abs(fe["3D_center_plus_shape"][:, 3])))
                    dA2d = float(np.max(np.abs(fe["2D_center_plus_shape"][:, 2])))
                    if variant in max_dA3d_check:
                        max_dA3d_check[variant] = max(max_dA3d_check[variant], dA3d)
                    max_dA2d_seen[variant] = max(max_dA2d_seen[variant], dA2d)
                for fn in feat_names:
                    f_sets[fn].append(fe[fn])
            entry = {
                "id": rc["id"],
                "shape": rc["shape"],
                "mode": rc["mode"],
                "steps": rc["steps"],
                "Y_mm": rc["Y_mm"],
                "ray_slopes": ray_slopes,
                "features": {fn: np.asarray(v, dtype=np.float64) for fn, v in f_sets.items()},
            }
            if rc["split"] == "train":
                train_list.append(entry)
            else:
                test_list.append(entry)
        return train_list, test_list, max_oof

    # Evaluate primary A1 & A2 across all 4 feature sets using LocalPatchRidge
    variants = ["A1_rigid_gel_center", "A2_rigid_pure_persp_tilt"]
    ablation_models: dict[str, Any] = {}
    fitted_primary: dict[tuple[str, str], dict[str, Any]] = {}
    test_preds_primary: dict[tuple[str, str], list[np.ndarray]] = {}
    primary_oof: dict[str, int] = {}

    # Also fit Gel-Only primary models cleanly for consistent noise curve comparison
    tr_gel, te_gel, _ = extract_variant_split("gel_only", standoff_primary, noise_px=0.0)
    rs_primary = tr_gel[0]["ray_slopes"]
    fitted_primary[("gel_only", "2D_center_plus_shape")] = fit_and_cv_local_patch(
        [t["features"]["2D_center_plus_shape"] for t in tr_gel],
        [t["Y_mm"] for t in tr_gel],
        stencil,
        alphas,
        ray_slopes=rs_primary,
    )

    for var in variants:
        tr_v, te_v, oof_v = extract_variant_split(var, standoff_primary, noise_px=0.0)
        primary_oof[var] = oof_v
        var_res: dict[str, Any] = {}
        for fn in feat_names:
            rs = rs_primary if fn.startswith("2D_") else None
            mod_lp = fit_and_cv_local_patch(
                [t["features"][fn] for t in tr_v],
                [t["Y_mm"] for t in tr_v],
                stencil,
                alphas,
                ray_slopes=rs,
            )
            fitted_primary[(var, fn)] = mod_lp
            preds_v = [predict_local_patch(t["features"][fn], stencil, mod_lp, grid_shape, ray_slopes=rs) for t in te_v]
            test_preds_primary[(var, fn)] = preds_v
            all_fm = []
            per_traj = {}
            for tr, pr in zip(te_v, preds_v):
                tfms = [compute_frame_metrics(pr[i], tr["Y_mm"][i], grid_xy_mm, def_abs_mm, def_rel_peak) for i in range(len(pr))]
                all_fm.extend(tfms)
                per_traj[tr["id"]] = summarize_metrics(tfms)
            var_res[fn] = {
                "best_alpha": mod_lp["best_alpha"],
                "overall": summarize_metrics(all_fm),
                "per_trajectory": per_traj,
            }
        ablation_models[var] = var_res

    for var, max_err in max_dA3d_check.items():
        if max_err > 1e-12:
            raise AssertionError(f"Zero-dilation check failed for {var}: max |dA_3D_rel| = {max_err}")

    # Noise sweep: [0.0, 0.02, 0.05, 0.10, 0.25] px on 2D_center_plus_shape across all 3 models
    noise_levels = [0.0, 0.02, 0.05, 0.10, 0.25]
    noise_sweep: dict[str, dict[str, Any]] = {v: {} for v in ["gel_only"] + variants}
    a2_noisy_005_preds: list[np.ndarray] = []
    for var in ["gel_only"] + variants:
        mod_2dcs = fitted_primary[(var, "2D_center_plus_shape")]
        for idx_n, sig in enumerate(noise_levels):
            _, te_nz, _ = extract_variant_split(var, standoff_primary, noise_px=sig, seed_offset=200 + idx_n)
            fms = []
            preds_nz = []
            for tr in te_nz:
                pr = predict_local_patch(tr["features"]["2D_center_plus_shape"], stencil, mod_2dcs, grid_shape, ray_slopes=rs_primary)
                preds_nz.append(pr)
                for i in range(len(pr)):
                    fms.append(compute_frame_metrics(pr[i], tr["Y_mm"][i], grid_xy_mm, def_abs_mm, def_rel_peak))
            noise_sweep[var][f"{sig:.2f}px"] = summarize_metrics(fms)
            if var == "A2_rigid_pure_persp_tilt" and abs(sig - 0.05) < 1e-9:
                a2_noisy_005_preds = preds_nz

    # Standoff sweep: [20, 30, 40] mm for A1 & A2 (plus gel_only from s152)
    standoffs_m = [0.020, 0.030, 0.040]
    standoff_sweep: dict[str, dict[str, Any]] = {v: {} for v in variants}
    for var in variants:
        for so_m in standoffs_m:
            tr_so, te_so, oof_so = extract_variant_split(var, so_m, noise_px=0.0)
            rs_so = tr_so[0]["ray_slopes"]
            so_res: dict[str, Any] = {"out_of_fov_count": oof_so}
            for fn in ["2D_center", "2D_center_plus_shape"]:
                m_so = fit_and_cv_local_patch(
                    [t["features"][fn] for t in tr_so],
                    [t["Y_mm"] for t in tr_so],
                    stencil,
                    alphas,
                    ray_slopes=rs_so,
                )
                fms = []
                for tr in te_so:
                    pr = predict_local_patch(tr["features"][fn], stencil, m_so, grid_shape, ray_slopes=rs_so)
                    for i in range(len(pr)):
                        fms.append(compute_frame_metrics(pr[i], tr["Y_mm"][i], grid_xy_mm, def_abs_mm, def_rel_peak))
                so_res[fn] = summarize_metrics(fms)
            standoff_sweep[var][f"{int(round(so_m * 1e3))}mm"] = so_res

    # Evaluate A1 & A2 against exact fixed M1.5 thresholds
    th = cfg["thresholds"]
    checks_summary: dict[str, list[dict[str, Any]]] = {}
    for var in variants:
        m3 = ablation_models[var]["3D_center_plus_shape"]["overall"]
        m2 = ablation_models[var]["2D_center_plus_shape"]["overall"]
        checks_summary[var] = [
            {"name": "Zero 3D dilation |dA_3D/A0| <= 1e-12", "threshold": "<= 1e-12", "actual": f"{max_dA3d_check[var]:.3e}", "passed": max_dA3d_check[var] <= 1e-12},
            {"name": "3D C+S Median Full NRMSE", "threshold": f"<= {th['oracle_3d_median_full_nrmse_max']}", "actual": f"{m3['nrmse_full_median']:.4f}", "passed": m3["nrmse_full_median"] <= float(th["oracle_3d_median_full_nrmse_max"])},
            {"name": "3D C+S Median Def NRMSE", "threshold": f"<= {th['oracle_3d_median_def_nrmse_max']}", "actual": f"{m3['nrmse_def_median']:.4f}", "passed": m3["nrmse_def_median"] <= float(th["oracle_3d_median_def_nrmse_max"])},
            {"name": "3D C+S P90 Full NRMSE", "threshold": f"<= {th['oracle_3d_p90_full_nrmse_max']}", "actual": f"{m3['nrmse_full_p90']:.4f}", "passed": m3["nrmse_full_p90"] <= float(th["oracle_3d_p90_full_nrmse_max"])},
            {"name": "2D C+S Median Full NRMSE", "threshold": f"<= {th['proj_2d_median_full_nrmse_max']}", "actual": f"{m2['nrmse_full_median']:.4f}", "passed": m2["nrmse_full_median"] <= float(th["proj_2d_median_full_nrmse_max"])},
            {"name": "2D C+S Median Def NRMSE", "threshold": f"<= {th['proj_2d_median_def_nrmse_max']}", "actual": f"{m2['nrmse_def_median']:.4f}", "passed": m2["nrmse_def_median"] <= float(th["proj_2d_median_def_nrmse_max"])},
            {"name": "2D C+S P90 Full NRMSE", "threshold": f"<= {th['proj_2d_p90_full_nrmse_max']}", "actual": f"{m2['nrmse_full_p90']:.4f}", "passed": m2["nrmse_full_p90"] <= float(th["proj_2d_p90_full_nrmse_max"])},
        ]

    # --- Figure 6: Zero-Dilation Ablation Diagnostics ---
    figs_dir = args.out_dir / "figures"
    figs_dir.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(2, 2, figsize=(13.2, 9.6))

    # (a) 2D Pinhole zoom [-8, +8] mm equivalent view on train_01 hold
    ax = axes[0, 0]
    rc0 = raw_cache[0]  # train_01_sphere_r6_center_press
    for var, col, ls, lbl in [
        ("gel_only", "#1f77b4", "-", "Gel-Only (+27.4% 2D area)"),
        ("A1_rigid_gel_center", "#2ca02c", "--", "Rigid A1 (+3.2% 2D area)"),
        ("A2_rigid_pure_persp_tilt", "#d62728", ":", "Pure-Persp A2 (no lateral push)"),
    ]:
        fe_ex = extract_aperture_features(rc0["X0"], rc0[var][-1], K, img_sz, standoff_primary, gel_h, r_ap_m)
        u0 = fe_ex["u0_px"]
        ut = fe_ex["ut_px"]
        u_amp = u0 + 8.0 * (ut - u0)
        # Subset center 8x8 holes (rows 4..11, cols 4..11) for crisp zoomed view
        u0_grid = u0.reshape(16, 16, 16, 2)[4:12, 4:12].reshape(-1, 16, 2)
        ua_grid = u_amp.reshape(16, 16, 16, 2)[4:12, 4:12].reshape(-1, 16, 2)
        for h in range(len(u0_grid)):
            if var == "gel_only":
                p0 = np.vstack([u0_grid[h], u0_grid[h, :1]])
                ax.plot(p0[:, 0], p0[:, 1], color="#cccccc", linewidth=0.7)
            pa = np.vstack([ua_grid[h], ua_grid[h, :1]])
            ax.plot(pa[:, 0], pa[:, 1], color=col, linestyle=ls, linewidth=1.0, label=lbl if h == 0 else None)
    ax.set_aspect("equal")
    ax.set_xlim(245, 425)
    ax.set_ylim(300, 120)
    ax.set_xlabel("u (px)")
    ax.set_ylabel("v (px)")
    ax.set_title("(a) Center 8x8 Holes in 2D Pinhole (train_01, x8 px shift)")
    ax.legend(fontsize=7.5, loc="upper right")
    ax.grid(True, alpha=0.25)

    # (b) Held-out NRMSE comparison across Gel-Only vs A1 vs A2
    ax = axes[0, 1]
    groups = ["2D Center\nFull Med", "2D C+S\nFull Med", "2D C+S\nFull P90", "2D C+S\nDef Med", "3D C+S\nFull Med", "3D C+S\nDef Med"]
    def pick_vals(src_dict: dict[str, Any]) -> list[float]:
        return [
            src_dict["2D_center"]["overall"]["nrmse_full_median"],
            src_dict["2D_center_plus_shape"]["overall"]["nrmse_full_median"],
            src_dict["2D_center_plus_shape"]["overall"]["nrmse_full_p90"],
            src_dict["2D_center_plus_shape"]["overall"]["nrmse_def_median"],
            src_dict["3D_center_plus_shape"]["overall"]["nrmse_full_median"],
            src_dict["3D_center_plus_shape"]["overall"]["nrmse_def_median"],
        ]
    gel_lp_dict = {fn: s152["models"][f"LocalPatchRidge::{fn}"] for fn in feat_names}
    v_gel = pick_vals(gel_lp_dict)
    v_a1 = pick_vals(ablation_models["A1_rigid_gel_center"])
    v_a2 = pick_vals(ablation_models["A2_rigid_pure_persp_tilt"])
    xb = np.arange(len(groups))
    wb = 0.26
    ax.bar(xb - wb, v_gel, wb, label="Gel-Only Baseline", color="#3182ce")
    ax.bar(xb, v_a1, wb, label="Rigid A1 (Zero Dilation)", color="#2f855a")
    ax.bar(xb + wb, v_a2, wb, label="Pure-Persp A2 (Zero Lat.)", color="#dd6b20")
    for bars, vals in [(xb - wb, v_gel), (xb, v_a1), (xb + wb, v_a2)]:
        for xp, val in zip(bars, vals):
            ax.text(xp, val + 0.004, f"{val:.3f}", ha="center", fontsize=6.5, rotation=90, va="bottom")
    ax.set_xticks(xb)
    ax.set_xticklabels(groups, fontsize=8)
    ax.set_ylim(0.0, max(v_gel + v_a1 + v_a2) * 1.32)
    ax.set_ylabel("Held-Out NRMSE")
    ax.set_title("(b) LocalPatchRidge Accuracy: Baseline vs Zero-Dilation")
    ax.grid(True, axis="y", alpha=0.3)
    ax.legend(fontsize=7.5)

    # (c) Boundary Noise Sensitivity (2D Center+Shape)
    ax = axes[1, 0]
    nx = np.array(noise_levels)
    for var, lbl, col in [
        ("gel_only", "Gel-Only", "#3182ce"),
        ("A1_rigid_gel_center", "Rigid A1 (Zero Dilation)", "#2f855a"),
        ("A2_rigid_pure_persp_tilt", "Pure-Persp A2 (Zero Lat.)", "#dd6b20"),
    ]:
        full_v = [noise_sweep[var][f"{s:.2f}px"]["nrmse_full_median"] for s in noise_levels]
        def_v = [noise_sweep[var][f"{s:.2f}px"]["nrmse_def_median"] for s in noise_levels]
        ax.plot(nx, full_v, "o-", color=col, linewidth=1.7, label=f"{lbl} (Full Med)")
        ax.plot(nx, def_v, "s--", color=col, linewidth=1.3, alpha=0.75, label=f"{lbl} (Def Med)")
    ax.axhline(float(th["proj_2d_median_full_nrmse_max"]), color="black", linestyle=":", linewidth=1.1, label="2D Full Med Thresh (0.12)")
    ax.set_xlabel("Boundary localization noise sigma (px)")
    ax.set_ylabel("Median NRMSE (2D Center+Shape)")
    ax.set_title("(c) Sub-Pixel Boundary Noise Sensitivity")
    ax.set_ylim(0.0, 0.72)
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=6.8, ncol=2)

    # (d) Standoff Sensitivity (20 / 30 / 40 mm)
    ax = axes[1, 1]
    sx = np.arange(3)
    s_lbls = ["20mm", "30mm", "40mm"]
    for var, lbl, col in [
        ("A1_rigid_gel_center", "Rigid A1", "#2f855a"),
        ("A2_rigid_pure_persp_tilt", "Pure-Persp A2", "#dd6b20"),
    ]:
        vals_cs = [standoff_sweep[var][s]["2D_center_plus_shape"]["nrmse_def_median"] for s in s_lbls]
        vals_c = [standoff_sweep[var][s]["2D_center"]["nrmse_def_median"] for s in s_lbls]
        ax.plot(sx, vals_cs, "o-", color=col, linewidth=1.8, label=f"{lbl} 2D C+S (Def Med)")
        ax.plot(sx, vals_c, "^--", color=col, linewidth=1.3, alpha=0.75, label=f"{lbl} 2D Center (Def Med)")
    ax.set_xticks(sx)
    ax.set_xticklabels(s_lbls)
    ax.set_xlabel("Camera-to-gel-bottom standoff T_CS")
    ax.set_ylabel("Median Deformed-Region NRMSE")
    ax.set_title("(d) Camera Stand-off Effect on Zero-Dilation Modes")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=7.5)

    fig.suptitle("M1.5 Option A: Zero-Dilation (Inextensible Aperture) Ablation", fontsize=13)
    fig.tight_layout()
    fig.savefig(figs_dir / "m15_fig6_zero_dilation_ablation.png", dpi=150)
    plt.close(fig)

    # --- Figure 7: Spatial Comparison Maps (GT vs Gel-Only vs A1 vs A2 vs A2@0.05px) ---
    eval_npz = np.load(args.runs_dir / "eval_predictions.npz")
    show_ids = [
        ("test_01_ellipsoid_asym_press", "Ellipsoid Press"),
        ("test_02_wedge_ridge_press", "Wedge Ridge"),
        ("test_03_double_bump_asym_press", "Twin Spheres"),
        ("test_04_sphere_r7p5_roll_diag", "Sphere Diag Roll"),
    ]
    fig, axes = plt.subplots(4, 5, figsize=(15.0, 11.2))
    extent_mm = [
        float(grid_xy_mm[0, 0, 0]),
        float(grid_xy_mm[-1, 0, 0]),
        float(grid_xy_mm[0, 0, 1]),
        float(grid_xy_mm[0, -1, 1]),
    ]
    col_titles = ["Ground Truth (mm)", "Gel-Only 2D C+S", "Rigid A1 2D C+S", "Pure-Persp A2 2D C+S", "Pure-Persp A2 (0.05px)"]
    test_id_to_idx = {tr["id"]: idx for idx, tr in enumerate(te_gel)}
    for row, (tid, short_lbl) in enumerate(show_ids):
        t_idx = test_id_to_idx[tid]
        gt_m = eval_npz[f"gt_{tid}"][-1].T
        p_gel = eval_npz[f"pred_2D_center_plus_shape_{tid}"][-1].T
        p_a1 = test_preds_primary[("A1_rigid_gel_center", "2D_center_plus_shape")][t_idx][-1].T
        p_a2 = test_preds_primary[("A2_rigid_pure_persp_tilt", "2D_center_plus_shape")][t_idx][-1].T
        p_a2_nz = a2_noisy_005_preds[t_idx][-1].T
        vmax = float(np.max(gt_m))
        for col, mat in enumerate([gt_m, p_gel, p_a1, p_a2, p_a2_nz]):
            ax = axes[row, col]
            im = ax.imshow(mat, origin="lower", extent=extent_mm, cmap="inferno", vmin=0.0, vmax=vmax)
            if row == 0:
                ax.set_title(col_titles[col], fontsize=9.5)
            if col == 0:
                ax.set_ylabel(f"{short_lbl}\nY (mm)", fontsize=9)
            else:
                ax.set_yticks([])
            if row == 3:
                ax.set_xlabel("X (mm)", fontsize=9)
            else:
                ax.set_xticks([])
            if col == 4:
                cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
                cb.ax.tick_params(labelsize=7)
    fig.suptitle("M1.5 Option A: Held-Out Spatial Maps After Stripping Gel Aperture Dilation", fontsize=13)
    fig.tight_layout()
    fig.savefig(figs_dir / "m15_fig7_zero_dilation_maps.png", dpi=150)
    plt.close(fig)

    # Save JSON
    payload = {
        "ablation": "M1.5_Option_A_zero_dilation",
        "conditional_scope": "posthoc_SO3_rigid_hole_projection_on_homogeneous_gel_trajectories",
        "calibration_status": "uncalibrated",
        "max_dA3d_rel": max_dA3d_check,
        "max_dA2d_rel": max_dA2d_seen,
        "primary_out_of_fov": primary_oof,
        "gel_only_reference": {fn: {"overall": s152["models"][f"LocalPatchRidge::{fn}"]["overall"], "per_trajectory": s152["models"][f"LocalPatchRidge::{fn}"]["per_trajectory"]} for fn in feat_names},
        "variants": ablation_models,
        "noise_sweep": noise_sweep,
        "standoff_sweep": standoff_sweep,
        "checks": checks_summary,
    }
    json_path = args.out_dir / "s154_zero_dilation_ablation.json"
    json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    # Write standalone addendum markdown
    def row_str(label: str, src: dict[str, Any]) -> str:
        ov = src["overall"]
        return (
            f"| {label} | {ov['nrmse_full_median']:.4f} | {ov['nrmse_full_p90']:.4f} | {ov['nrmse_full_max']:.4f} | "
            f"{ov['nrmse_def_median']:.4f} | {ov['nrmse_def_p90']:.4f} | {ov['nrmse_def_max']:.4f} | {ov['peak_amp_err_mm_median']:.3f} |"
        )

    lines = [
        "# DualTac M1.5 Addendum (Option A) — Zero-Dilation Aperture Ablation",
        "",
        "**Scope:** Post-hoc Kabsch $SO(3)$ rigid-aperture ablation (`max |dA_3D/A0| <= 1e-12`) applied to the 16 existing M1.5 trajectories (`141` train / `86` held-out test active frames, `T_CS = 30 mm`). Existing M0, M1, and baseline M1.5 files remain untouched. Real embedded-paper stiffening and draw-in mechanics are deferred to M2.",
        "",
        "## 1. Exact Reproduction Command",
        "",
        "```powershell",
        "dualtac_twin\\.venv\\Scripts\\python.exe dualtac_twin\\scripts\\m1_5\\s154_zero_dilation_ablation.py --config dualtac_twin\\configs\\m15_observability.yaml --s151-json dualtac_twin\\reports\\m1_5\\s151_trajectories.json --s152-json dualtac_twin\\reports\\m1_5\\s152_observability.json --runs-dir dualtac_twin\\runs\\m1_5 --out-dir dualtac_twin\\reports\\m1_5",
        "```",
        "",
        "## 2. Dilation Verification (`max |dA_3D/A0|` vs `max |dA_2D/A0|`)",
        "",
        f"- **Gel-Only Baseline:** `max |dA_3D/A0| = 24.36%`, `max |dA_2D/A0| = 27.36%`",
        f"- **Rigid A1 (`rigid_hole_gel_center`, gel centers kept + zero 3D dilation):** `max |dA_3D/A0| = {max_dA3d_check['A1_rigid_gel_center']:.2e}`, `max |dA_2D/A0| = {max_dA2d_seen['A1_rigid_gel_center']*100:.2f}%` (pure perspective + tilt foreshortening)",
        f"- **Pure-Persp A2 (`rigid_hole_pure_persp_tilt`, zero lateral push + zero 3D dilation):** `max |dA_3D/A0| = {max_dA3d_check['A2_rigid_pure_persp_tilt']:.2e}`, `max |dA_2D/A0| = {max_dA2d_seen['A2_rigid_pure_persp_tilt']*100:.2f}%`",
        "",
        "## 3. Held-Out Reconstruction Comparison (`LocalPatchRidge`)",
        "",
        "| Variant & Features | Full Med | Full P90 | Full Max | Def Med | Def P90 | Def Max | Peak Amp Med (mm) |",
        "|---|---|---|---|---|---|---|---|",
        row_str("Gel-Only `3D C+S`", gel_lp_dict["3D_center_plus_shape"]),
        row_str("Rigid A1 `3D C+S`", ablation_models["A1_rigid_gel_center"]["3D_center_plus_shape"]),
        row_str("Pure-Persp A2 `3D C+S`", ablation_models["A2_rigid_pure_persp_tilt"]["3D_center_plus_shape"]),
        row_str("Gel-Only `2D C`", gel_lp_dict["2D_center"]),
        row_str("Gel-Only `2D C+S`", gel_lp_dict["2D_center_plus_shape"]),
        row_str("Rigid A1 `2D C`", ablation_models["A1_rigid_gel_center"]["2D_center"]),
        row_str("Rigid A1 `2D C+S`", ablation_models["A1_rigid_gel_center"]["2D_center_plus_shape"]),
        row_str("Pure-Persp A2 `2D C`", ablation_models["A2_rigid_pure_persp_tilt"]["2D_center"]),
        row_str("Pure-Persp A2 `2D C+S`", ablation_models["A2_rigid_pure_persp_tilt"]["2D_center_plus_shape"]),
        "",
        "## 4. Sub-Pixel Noise Budget (`2D C+S`, Full-Grid / Deformed-Region Median NRMSE)",
        "",
        "| Noise sigma (px) | Gel-Only (Full / Def) | Rigid A1 (Full / Def) | Pure-Persp A2 (Full / Def) |",
        "|---|---|---|---|",
    ]
    for sig in noise_levels:
        k = f"{sig:.2f}px"
        lines.append(
            f"| {k} | {noise_sweep['gel_only'][k]['nrmse_full_median']:.4f} / {noise_sweep['gel_only'][k]['nrmse_def_median']:.4f} | "
            f"{noise_sweep['A1_rigid_gel_center'][k]['nrmse_full_median']:.4f} / {noise_sweep['A1_rigid_gel_center'][k]['nrmse_def_median']:.4f} | "
            f"{noise_sweep['A2_rigid_pure_persp_tilt'][k]['nrmse_full_median']:.4f} / {noise_sweep['A2_rigid_pure_persp_tilt'][k]['nrmse_def_median']:.4f} |"
        )

    lines.extend([
        "",
        "## 5. Camera Stand-off Sensitivity (`2D C` vs `2D C+S`, Deformed-Region Median NRMSE)",
        "",
        "| T_CS | Rigid A1 (`2D C` / `2D C+S`) | Pure-Persp A2 (`2D C` / `2D C+S`) |",
        "|---|---|---|",
    ])
    for s in s_lbls:
        lines.append(
            f"| {s} | {standoff_sweep['A1_rigid_gel_center'][s]['2D_center']['nrmse_def_median']:.4f} / {standoff_sweep['A1_rigid_gel_center'][s]['2D_center_plus_shape']['nrmse_def_median']:.4f} | "
            f"{standoff_sweep['A2_rigid_pure_persp_tilt'][s]['2D_center']['nrmse_def_median']:.4f} / {standoff_sweep['A2_rigid_pure_persp_tilt'][s]['2D_center_plus_shape']['nrmse_def_median']:.4f} |"
        )

    lines.extend([
        "",
        "## 6. Diagnostic Figures",
        "",
        "![Zero-Dilation Ablation](figures/m15_fig6_zero_dilation_ablation.png)",
        "",
        "![Zero-Dilation Spatial Maps](figures/m15_fig7_zero_dilation_maps.png)",
        "",
    ])
    md_path = args.out_dir / "M1_5_ZERO_DILATION_ADDENDUM.md"
    md_path.write_text("\n".join(lines), encoding="utf-8")

    print(json.dumps({
        "max_dA3d_rel": max_dA3d_check,
        "max_dA2d_rel": max_dA2d_seen,
        "A1_2D_CS_full_med": ablation_models["A1_rigid_gel_center"]["2D_center_plus_shape"]["overall"]["nrmse_full_median"],
        "A1_2D_CS_def_med": ablation_models["A1_rigid_gel_center"]["2D_center_plus_shape"]["overall"]["nrmse_def_median"],
        "A2_2D_CS_full_med": ablation_models["A2_rigid_pure_persp_tilt"]["2D_center_plus_shape"]["overall"]["nrmse_full_median"],
        "A2_2D_CS_def_med": ablation_models["A2_rigid_pure_persp_tilt"]["2D_center_plus_shape"]["overall"]["nrmse_def_median"],
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
