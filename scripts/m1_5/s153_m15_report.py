"""Stage s153: Generate M1.5 observability figures, qc_m15.json, and M1_5_REPORT.md."""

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
from m15_common import extract_aperture_features


def _root_cause_note(tid: str, peak_gt: float, nrmse_2d: float, nrmse_3d: float) -> str:
    if "double_bump" in tid:
        return "Bimodal indentation saddle attenuated across 2 mm gel depth & 2.1 mm aperture pitch"
    if "wedge" in tid:
        return "Sharp 1.2 mm ridge curvature high-frequency smoothing by 2 mm depth + coarse 2.1 mm spacing"
    if "edge" in tid:
        return "Boundary truncation of 5x5 aperture stencil near +12.5,+10.5 mm array margin"
    if "tilted_cube" in tid:
        return "Sharp tilted corner gradient + lateral shear during oblique slide"
    if "ellipsoid" in tid:
        return "Anisotropic oblique contact aspect ratio differing from isotropic sphere training shapes"
    return f"2D perspective/shape ambiguity (2D def NRMSE={nrmse_2d:.3f} vs 3D={nrmse_3d:.3f}, peak={peak_gt:.2f} mm)"


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--out-dir", required=True, type=Path)
    parser.add_argument("--runs-dir", required=True, type=Path)
    args = parser.parse_args()

    out = args.out_dir
    figs = out / "figures"
    figs.mkdir(parents=True, exist_ok=True)
    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))

    s150 = json.loads((out / "s150_constitutive_regression.json").read_text(encoding="utf-8"))
    s151 = json.loads((out / "s151_trajectories.json").read_text(encoding="utf-8"))
    s152 = json.loads((out / "s152_observability.json").read_text(encoding="utf-8"))
    stage_status = json.loads((out / "stage_status.json").read_text(encoding="utf-8"))

    cal_path = Path(__file__).resolve().parents[3] / cfg["camera_ideal_pinhole"]["calibration_file"]["value"]
    cal = json.loads(cal_path.read_text(encoding="utf-8"))
    K = np.asarray(cal["camera_matrix"], dtype=np.float64)
    img_sz = tuple(int(x) for x in cfg["camera_ideal_pinhole"]["image_size_px"]["value"])
    standoff_m = float(cfg["camera_ideal_pinhole"]["cam_to_gel_bottom_m"]["value"])
    gel_h = float(cfg["gel_block"]["size_m"]["value"][2])
    r_ap_m = 0.5 * float(cfg["virtual_apertures"]["aperture_diameter_m"]["value"])

    preds = np.load(args.runs_dir / "eval_predictions.npz")
    grid_xy_mm = preds["grid_xy_mm"]
    extent_mm = [
        float(grid_xy_mm[0, 0, 0]),
        float(grid_xy_mm[-1, 0, 0]),
        float(grid_xy_mm[0, 0, 1]),
        float(grid_xy_mm[0, -1, 1]),
    ]

    # --- Figure 1: Buried Virtual Aperture Boundary Motion (3D XY vs 2D Pinhole UV) ---
    fig, axes = plt.subplots(2, 3, figsize=(13.5, 8.2))
    sample_specs = [
        ("train_01_sphere_r6_center_press", "Normal Press (Sphere R=6 mm)"),
        ("train_05_sphere_r6_slide_x", "Press + Lateral Slide (+X)"),
        ("test_04_sphere_r7p5_roll_diag", "Press + Diagonal Roll"),
    ]
    for col, (tid, title) in enumerate(sample_specs):
        td = np.load(args.runs_dir / tid / "trajectory.npz")
        X0 = td["X_boundary_settled"]
        Xt = td["X_boundary"][-1]
        fe = extract_aperture_features(X0, Xt, K, img_sz, standoff_m, gel_h, r_ap_m)

        # Row 0: 3D buried plane (XY, amplified x8)
        ax = axes[0, col]
        X0_mm = X0[:, :, :2] * 1e3
        Xt_mm = Xt[:, :, :2] * 1e3
        dX_amp = X0_mm + 8.0 * (Xt_mm - X0_mm)
        for h in range(len(X0_mm)):
            p0 = np.vstack([X0_mm[h], X0_mm[h, :1]])
            pt = np.vstack([dX_amp[h], dX_amp[h, :1]])
            ax.plot(p0[:, 0], p0[:, 1], color="#bbbbbb", linewidth=0.6)
            ax.plot(pt[:, 0], pt[:, 1], color="#1f77b4", linewidth=0.8)
        c0_mm = fe["c0_m"][:, :2] * 1e3
        dc_mm = fe["3D_center"]
        sc = ax.scatter(c0_mm[:, 0], c0_mm[:, 1], c=-dc_mm[:, 2], cmap="viridis", s=10, vmin=0.0, vmax=max(float(-dc_mm[:, 2].min()), 0.5))
        ax.set_aspect("equal")
        ax.set_xlim(-17.5, 17.5)
        ax.set_ylim(-17.5, 17.5)
        ax.set_title(f"{title}\n3D z=-2mm plane (x8 lateral disp)")
        ax.set_xlabel("X (mm)")
        if col == 0:
            ax.set_ylabel("Y (mm)")

        # Row 1: 2D Pinhole camera image (px, amplified x8 around u0)
        ax = axes[1, col]
        u0 = fe["u0_px"]
        ut = fe["ut_px"]
        u_amp = u0 + 8.0 * (ut - u0)
        for h in range(len(u0)):
            p0 = np.vstack([u0[h], u0[h, :1]])
            pt = np.vstack([u_amp[h], u_amp[h, :1]])
            ax.plot(p0[:, 0], p0[:, 1], color="#bbbbbb", linewidth=0.6)
            ax.plot(pt[:, 0], pt[:, 1], color="#d62728", linewidth=0.8)
        ax.scatter(fe["uc0_px"][:, 0], fe["uc0_px"][:, 1], c=fe["persp_dz_mm"], cmap="plasma", s=10, vmin=0.0, vmax=max(float(fe["persp_dz_mm"].max()), 0.5))
        ax.set_aspect("equal")
        ax.set_xlim(140, 530)
        ax.set_ylim(395, 25)
        ax.set_title("2D Pinhole Projection (T_CS=30 mm, x8 px shift)")
        ax.set_xlabel("u (px)")
        if col == 0:
            ax.set_ylabel("v (px)")

    fig.suptitle("M1.5 Virtual Aperture Boundary Deformation (z = -2 mm Buried Plane, Gel-Only Approximation)", fontsize=13)
    fig.tight_layout()
    fig.savefig(figs / "m15_fig1_virtual_markers_motion.png", dpi=150)
    plt.close(fig)

    # --- Figure 2: GT vs Reconstructed Indentation Maps on Unseen Test Shapes ---
    fig, axes = plt.subplots(4, 5, figsize=(15.0, 11.2))
    show_ids = [
        ("test_01_ellipsoid_asym_press", "Ellipsoid Press"),
        ("test_02_wedge_ridge_press", "Wedge Ridge"),
        ("test_03_double_bump_asym_press", "Twin Spheres"),
        ("test_04_sphere_r7p5_roll_diag", "Sphere Diag Roll"),
    ]
    col_titles = ["Ground Truth (mm)", "3D Center+Shape", "2D Center+Shape", "2D Center-Only", "|2D C+S Error| (mm)"]
    for row, (tid, short_lbl) in enumerate(show_ids):
        gt_m = preds[f"gt_{tid}"][-1].T
        p3d = preds[f"pred_3D_center_plus_shape_{tid}"][-1].T
        p2d_cs = preds[f"pred_2D_center_plus_shape_{tid}"][-1].T
        p2d_c = preds[f"pred_2D_center_{tid}"][-1].T
        err = np.abs(p2d_cs - gt_m)
        vmax = float(np.max(gt_m))
        panels = [gt_m, p3d, p2d_cs, p2d_c, err]
        for col, mat in enumerate(panels):
            ax = axes[row, col]
            cmap = "inferno" if col < 4 else "magma"
            im = ax.imshow(
                mat,
                origin="lower",
                extent=extent_mm,
                cmap=cmap,
                vmin=0.0,
                vmax=vmax if col < 4 else max(vmax * 0.35, 0.15),
            )
            if row == 0:
                ax.set_title(col_titles[col], fontsize=10)
            if col == 0:
                ax.set_ylabel(f"{short_lbl}\nY (mm)", fontsize=9)
            else:
                ax.set_yticks([])
            if row == 3:
                ax.set_xlabel("X (mm)", fontsize=9)
            else:
                ax.set_xticks([])
            if col in (0, 4):
                cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
                cb.ax.tick_params(labelsize=7)
    fig.suptitle("M1.5 Held-Out Test Reconstructions (LocalPatchRidge, Last Active Frame)", fontsize=13)
    fig.tight_layout()
    fig.savefig(figs / "m15_fig2_gt_vs_recon_maps.png", dpi=150)
    plt.close(fig)

    # --- Figure 3: Quantitative Observability Comparison ---
    fig, axes = plt.subplots(2, 2, figsize=(12.8, 9.2))
    model_keys = [
        ("TPS::3D_center_dz", "TPS\n3D dz"),
        ("TPS::2D_area_perspective", "TPS\n2D dA"),
        ("GlobalRidge::3D_center", "Glob\n3D C"),
        ("GlobalRidge::3D_center_plus_shape", "Glob\n3D C+S"),
        ("GlobalRidge::2D_center", "Glob\n2D C"),
        ("GlobalRidge::2D_center_plus_shape", "Glob\n2D C+S"),
        ("LocalPatchRidge::3D_center", "Local\n3D C"),
        ("LocalPatchRidge::3D_center_plus_shape", "Local\n3D C+S"),
        ("LocalPatchRidge::2D_center", "Local\n2D C"),
        ("LocalPatchRidge::2D_center_plus_shape", "Local\n2D C+S"),
    ]
    labels = [lbl for _, lbl in model_keys]
    x = np.arange(len(labels))
    w = 0.27

    for ax, metric_prefix, title, th_med, th_p90 in [
        (axes[0, 0], "nrmse_full", "(a) Full-Grid NRMSE across Baselines", 0.12, 0.20),
        (axes[0, 1], "nrmse_def", "(b) Deformed-Region NRMSE across Baselines", 0.22, None),
    ]:
        meds = [s152["models"][k]["overall"][f"{metric_prefix}_median"] for k, _ in model_keys]
        p90s = [s152["models"][k]["overall"][f"{metric_prefix}_p90"] for k, _ in model_keys]
        maxs = [s152["models"][k]["overall"][f"{metric_prefix}_max"] for k, _ in model_keys]
        ax.bar(x - w, meds, w, label="Median", color="#2b6cb0")
        ax.bar(x, p90s, w, label="P90", color="#dd6b20")
        ax.bar(x + w, maxs, w, label="Worst-Case", color="#c53030")
        ax.axhline(th_med, color="#2b6cb0", linestyle="--", linewidth=1.1, label=f"2D Med Thresh ({th_med})")
        if th_p90 is not None:
            ax.axhline(th_p90, color="#dd6b20", linestyle=":", linewidth=1.1, label=f"2D P90 Thresh ({th_p90})")
        ax.set_xticks(x)
        ax.set_xticklabels(labels, fontsize=7.5)
        ax.set_ylabel("NRMSE (RMSE / peak GT)")
        ax.set_ylim(0.0, min(max(maxs) * 1.15, 0.85))
        ax.set_title(title)
        ax.grid(True, axis="y", alpha=0.3)
        ax.legend(fontsize=7.5)

    # Panel (c): Center-only vs Center+Shape in LocalPatchRidge
    ax = axes[1, 0]
    cats = ["3D Full\nMed", "3D Def\nMed", "3D Full\nP90", "2D Full\nMed", "2D Def\nMed", "2D Full\nP90"]
    c_only = [
        s152["models"]["LocalPatchRidge::3D_center"]["overall"]["nrmse_full_median"],
        s152["models"]["LocalPatchRidge::3D_center"]["overall"]["nrmse_def_median"],
        s152["models"]["LocalPatchRidge::3D_center"]["overall"]["nrmse_full_p90"],
        s152["models"]["LocalPatchRidge::2D_center"]["overall"]["nrmse_full_median"],
        s152["models"]["LocalPatchRidge::2D_center"]["overall"]["nrmse_def_median"],
        s152["models"]["LocalPatchRidge::2D_center"]["overall"]["nrmse_full_p90"],
    ]
    c_shape = [
        s152["models"]["LocalPatchRidge::3D_center_plus_shape"]["overall"]["nrmse_full_median"],
        s152["models"]["LocalPatchRidge::3D_center_plus_shape"]["overall"]["nrmse_def_median"],
        s152["models"]["LocalPatchRidge::3D_center_plus_shape"]["overall"]["nrmse_full_p90"],
        s152["models"]["LocalPatchRidge::2D_center_plus_shape"]["overall"]["nrmse_full_median"],
        s152["models"]["LocalPatchRidge::2D_center_plus_shape"]["overall"]["nrmse_def_median"],
        s152["models"]["LocalPatchRidge::2D_center_plus_shape"]["overall"]["nrmse_full_p90"],
    ]
    xc = np.arange(len(cats))
    b1 = ax.bar(xc - 0.18, c_only, 0.36, label="Center-Only", color="#718096")
    b2 = ax.bar(xc + 0.18, c_shape, 0.36, label="Center + Aperture Shape", color="#2f855a")
    for b, v in list(zip(b1, c_only)) + list(zip(b2, c_shape)):
        ax.text(b.get_x() + b.get_width() / 2.0, v + 0.004, f"{v:.3f}", ha="center", fontsize=7)
    ax.set_xticks(xc)
    ax.set_xticklabels(cats, fontsize=8)
    ax.set_ylim(0.0, max(c_only + c_shape) * 1.25)
    ax.set_ylabel("NRMSE")
    ax.set_title("(c) Center-Only vs Center+Shape (LocalPatchRidge)")
    ax.grid(True, axis="y", alpha=0.3)
    ax.legend(fontsize=8)

    # Panel (d): Per-test-trajectory Deformed NRMSE (median)
    ax = axes[1, 1]
    tids = [t["id"] for t in cfg["trajectories"]["test"]]
    short_map = {
        "test_01_ellipsoid_asym_press": "T1\nellipsoid",
        "test_02_wedge_ridge_press": "T2\nwedge",
        "test_03_double_bump_asym_press": "T3\ntwin sph",
        "test_04_sphere_r7p5_roll_diag": "T4\ndiag roll",
        "test_05_tilted_cube_corner_slide": "T5\ncube slide",
        "test_06_sphere_r3_edge_press": "T6\nedge sph",
    }
    short_tids = [short_map.get(t, t) for t in tids]
    xt = np.arange(len(tids))
    v3c = [s152["models"]["LocalPatchRidge::3D_center"]["per_trajectory"][tid]["nrmse_def_median"] for tid in tids]
    v3cs = [s152["models"]["LocalPatchRidge::3D_center_plus_shape"]["per_trajectory"][tid]["nrmse_def_median"] for tid in tids]
    v2c = [s152["models"]["LocalPatchRidge::2D_center"]["per_trajectory"][tid]["nrmse_def_median"] for tid in tids]
    v2cs = [s152["models"]["LocalPatchRidge::2D_center_plus_shape"]["per_trajectory"][tid]["nrmse_def_median"] for tid in tids]
    wt = 0.20
    ax.bar(xt - 1.5 * wt, v3c, wt, label="3D C", color="#63b3ed")
    ax.bar(xt - 0.5 * wt, v3cs, wt, label="3D C+S", color="#2b6cb0")
    ax.bar(xt + 0.5 * wt, v2c, wt, label="2D C", color="#f6ad55")
    ax.bar(xt + 1.5 * wt, v2cs, wt, label="2D C+S", color="#c05621")
    ax.set_xticks(xt)
    ax.set_xticklabels(short_tids, fontsize=7)
    ax.set_ylim(0.0, max(v3c + v3cs + v2c + v2cs) * 1.22)
    ax.set_ylabel("Median Deformed-Region NRMSE")
    ax.set_title("(d) Per-Test-Trajectory Deformed NRMSE")
    ax.grid(True, axis="y", alpha=0.3)
    ax.legend(fontsize=7.5, ncol=2)

    fig.suptitle("M1.5 Sparse Virtual-Aperture Reconstruction Performance (Held-Out Geometries)", fontsize=13)
    fig.tight_layout()
    fig.savefig(figs / "m15_fig3_observability_comparison.png", dpi=150)
    plt.close(fig)

    # --- Figure 4: Top 3 Distinct Failure Cases ---
    fig, axes = plt.subplots(3, 4, figsize=(13.5, 9.6))
    for r_i, fc in enumerate(s152["failure_cases"]):
        tid = fc["traj_id"]
        fi = int(fc["frame_idx"])
        gt_m = preds[f"gt_{tid}"][fi].T
        p3d = preds[f"pred_3D_center_plus_shape_{tid}"][fi].T
        p2d = preds[f"pred_2D_center_plus_shape_{tid}"][fi].T
        vmax = float(np.max(gt_m))
        for c_i, (mat, lbl) in enumerate([(gt_m, "GT"), (p3d, "3D C+S"), (p2d, "2D C+S")]):
            ax = axes[r_i, c_i]
            im = ax.imshow(mat, origin="lower", extent=extent_mm, cmap="inferno", vmin=0.0, vmax=vmax)
            ax.set_title(f"{tid} (step {fc['step']})\n{lbl} (def NRMSE={fc['nrmse_def_3d' if c_i==1 else 'nrmse_def_2d']:.3f})" if c_i > 0 else f"{tid} (step {fc['step']})\nGT peak={vmax:.2f} mm", fontsize=8.5)
            if r_i == 2:
                ax.set_xlabel("X (mm)")
            if c_i == 0:
                ax.set_ylabel("Y (mm)")
            if c_i == 2:
                cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
                cb.ax.tick_params(labelsize=7)

        # Cross-section along row of GT peak
        ax = axes[r_i, 3]
        py_idx = int(np.unravel_index(int(np.argmax(gt_m)), gt_m.shape)[0])
        x_vals = grid_xy_mm[:, 0, 0]
        ax.plot(x_vals, gt_m[py_idx, :], "k-", linewidth=1.8, label="GT")
        ax.plot(x_vals, p3d[py_idx, :], "--", color="#2b6cb0", linewidth=1.5, label="3D C+S")
        ax.plot(x_vals, p2d[py_idx, :], "-.", color="#c05621", linewidth=1.5, label="2D C+S")
        ax.set_title(f"Slice at Y={grid_xy_mm[0, py_idx, 1]:.1f} mm", fontsize=8.5)
        ax.set_ylabel("delta (mm)")
        if r_i == 2:
            ax.set_xlabel("X (mm)")
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=7)

    fig.suptitle("M1.5 Worst Held-Out Failure Cases (LocalPatchRidge)", fontsize=13)
    fig.tight_layout()
    fig.savefig(figs / "m15_fig4_failure_cases.png", dpi=150)
    plt.close(fig)

    # --- Figure 5: Camera Standoff, Boundary Noise & Depth Sensitivity ---
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.3))
    ax = axes[0]
    sos = ["20mm", "30mm", "40mm"]
    so_x = np.arange(len(sos))
    for fn, lbl, col in [("2D_center", "2D Center", "#718096"), ("2D_center_plus_shape", "2D Center+Shape", "#2f855a")]:
        vals = [s152["standoff_sensitivity"][s][fn]["nrmse_full_median"] for s in sos]
        ax.plot(so_x, vals, "o-", linewidth=1.8, color=col, label=f"{lbl} (Full Med)")
    ax.set_xticks(so_x)
    ax.set_xticklabels(sos)
    ax.set_xlabel("Camera-to-gel-bottom T_CS")
    ax.set_ylabel("Median Full-Grid NRMSE")
    ax.set_title("(a) T_CS Standoff Sensitivity")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8)

    ax = axes[1]
    nz_keys = list(s152["boundary_noise_sensitivity"].keys())
    nz_x = [float(k.replace("px", "")) for k in nz_keys]
    ax.plot(nz_x, [s152["boundary_noise_sensitivity"][k]["nrmse_full_median"] for k in nz_keys], "o-", linewidth=1.8, label="Full Med NRMSE")
    ax.plot(nz_x, [s152["boundary_noise_sensitivity"][k]["nrmse_def_median"] for k in nz_keys], "s--", linewidth=1.8, label="Def Med NRMSE")
    ax.set_xlabel("Per-point 2D boundary noise sigma (px)")
    ax.set_ylabel("Median NRMSE (2D Center+Shape)")
    ax.set_title("(b) Boundary Localization Noise")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8)

    ax = axes[2]
    # Frame-wise NRMSE vs GT peak indentation on held-out test set
    peaks, e3, e2 = [], [], []
    for tid in tids:
        gt_all = preds[f"gt_{tid}"]
        p3_all = preds[f"pred_3D_center_plus_shape_{tid}"]
        p2_all = preds[f"pred_2D_center_plus_shape_{tid}"]
        for i in range(len(gt_all)):
            pk = float(np.max(gt_all[i]))
            peaks.append(pk)
            e3.append(float(np.sqrt(np.mean((p3_all[i] - gt_all[i]) ** 2)) / pk))
            e2.append(float(np.sqrt(np.mean((p2_all[i] - gt_all[i]) ** 2)) / pk))
    ax.scatter(peaks, e3, s=16, alpha=0.7, color="#2b6cb0", label="3D Center+Shape")
    ax.scatter(peaks, e2, s=16, alpha=0.7, color="#c05621", label="2D Center+Shape")
    ax.set_xlabel("GT Peak Indentation (mm)")
    ax.set_ylabel("Full-Grid NRMSE")
    ax.set_title("(c) Error vs Indentation Depth (Test Frames)")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8)

    fig.suptitle("M1.5 Sensitivity Diagnostics (Non-Gating)", fontsize=13)
    fig.tight_layout()
    fig.savefig(figs / "m15_fig5_camera_standoff_and_noise.png", dpi=150)
    plt.close(fig)

    # --- Write qc_m15.json ---
    all_checks = s150["checks"] + s151["checks"] + s152["checks"]
    overall_pass = bool(s150["passed"] and s151["passed"] and s152["passed"])
    qc_m15 = {
        "milestone": "M1.5",
        "calibration_status": "uncalibrated",
        "conditional_scope": "homogeneous_gel_only_virtual_markers",
        "pyuipc_version": s150["pyuipc_version"],
        "overall_passed": overall_pass,
        "stage_passed": {
            "s150_constitutive": s150["passed"],
            "s151_trajectories": s151["passed"],
            "s152_observability": s152["passed"],
        },
        "checks": all_checks,
        "stage_status": stage_status,
    }
    (out / "qc_m15.json").write_text(json.dumps(qc_m15, indent=2), encoding="utf-8")

    # --- Write M1_5_REPORT.md ---
    lp3c = s152["models"]["LocalPatchRidge::3D_center"]["overall"]
    lp3cs = s152["models"]["LocalPatchRidge::3D_center_plus_shape"]["overall"]
    lp2c = s152["models"]["LocalPatchRidge::2D_center"]["overall"]
    lp2cs = s152["models"]["LocalPatchRidge::2D_center_plus_shape"]["overall"]

    lines = [
        "# DualTac Digital Twin — M1.5 Early Virtual-Marker Observability Report",
        "",
        f"**Overall Status:** {'PASS' if overall_pass else 'FAIL'}  ",
        "**Conditional Scope:** `homogeneous_gel_only_virtual_markers` (virtual points embedded at `z = -2.0 mm` inside homogeneous `40×40×7 mm` silicone gel without embedded paper stiffness; does **not** replace M2/M3 physical gel–paper validation)  ",
        "**Calibration Status:** `uncalibrated`  ",
        "",
        "## 1. Exact Reproduction Commands",
        "",
        "**PowerShell (Windows native, tested):**",
        "```powershell",
        "dualtac_twin\\.venv\\Scripts\\python.exe dualtac_twin\\scripts\\m1_5\\run_m15.py --out dualtac_twin\\reports\\m1_5 --runs dualtac_twin\\runs\\m1_5",
        "```",
        "",
        "**Bash / WSL2 (portable script interface):**",
        "```bash",
        "./dualtac_twin/.venv/bin/python dualtac_twin/scripts/m1_5/run_m15.py --out dualtac_twin/reports/m1_5 --runs dualtac_twin/runs/m1_5",
        "```",
        "",
        "## 2. Version Lock & `pyuipc 0.0.29` Constitutive Compatibility Note",
        "",
        f"- **Installed binary & lock:** `pyuipc {s150['pyuipc_version']}` (released Oct 18, 2026). Official libuipc documentation recorded a Stable Neo-Hookean parameter-conversion fix on Oct 19, 2026; therefore `snh_moduli_for_target_versioned` explicitly asserts `pyuipc == '0.0.29'` and aborts on newer wheels so the inverse mapping $(\\mu_{{\\mathrm{{in}}}} = 0.75\\mu_t, \\lambda_{{\\mathrm{{in}}}} = \\lambda_t + 0.375\\mu_t)$ is never applied blindly.",
        f"- **1-tet regression (`s150`):** `E_eff = {s150['E_measured_pa']:.2f} Pa` (`rel_err = {s150['E_rel_err']:.3e}`), `nu_eff = {s150['nu_measured']:.6f}` (`abs_err = {s150['nu_abs_err']:.3e}`), `pk1_rel_err = {s150['pk1_equilibrium_rel_err']:.3e}`.",
        "- **Virtual pattern assumption (`status: assumed_provisional`):** `16×16` circular holes (`1.5 mm` diameter) placed at `z = -2.0 mm` with provisional `2.10 mm` pitch (`3.50 mm` border margin inside `40 mm` gel); hole centers are never sampled directly—all center and shape descriptors are derived from 16 boundary points per aperture (`4,096` total material points).",
        "",
        "## 3. Pre-Declared Acceptance Criteria & Physics Health",
        "",
        "| Check | Threshold | Actual | Result |",
        "|---|---|---|---|",
    ]
    for c in all_checks:
        lines.append(f"| {c['name']} | {c['threshold']} | `{c['actual']}` | **{'PASS' if c['passed'] else 'FAIL'}** |")

    lines.extend([
        "",
        f"Evaluated on `{s152['train_active_frames']}` training active frames (`10` trajectories: sphere press/slide, cylinder press/roll, rounded box press) and `{s152['test_active_frames']}` strictly held-out unseen-geometry test frames (`6` trajectories: oblique ellipsoid, sharp rounded wedge, asymmetric bimodal twin spheres, diagonal rolling sphere, tilted sliding corner cube, and edge sphere).",
        "",
        "## 4. Core Observability Comparisons (Held-Out Geometries)",
        "",
        "| Model & Observation Set | Full Med NRMSE | Full P90 NRMSE | Full Max NRMSE | Def Med NRMSE | Def P90 NRMSE | Def Max NRMSE | Peak Amp Med (mm) | Peak Loc Med (mm) |",
        "|---|---|---|---|---|---|---|---|---|",
    ])
    for key in [
        "TPS::3D_center_dz",
        "TPS::2D_area_perspective",
        "GlobalRidge::3D_center",
        "GlobalRidge::3D_center_plus_shape",
        "GlobalRidge::2D_center",
        "GlobalRidge::2D_center_plus_shape",
        "LocalPatchRidge::3D_center",
        "LocalPatchRidge::3D_center_plus_shape",
        "LocalPatchRidge::2D_center",
        "LocalPatchRidge::2D_center_plus_shape",
    ]:
        ov = s152["models"][key]["overall"]
        lines.append(
            f"| `{key}` | {ov['nrmse_full_median']:.4f} | {ov['nrmse_full_p90']:.4f} | {ov['nrmse_full_max']:.4f} | "
            f"{ov['nrmse_def_median']:.4f} | {ov['nrmse_def_p90']:.4f} | {ov['nrmse_def_max']:.4f} | "
            f"{ov['peak_amp_err_mm_median']:.3f} | {ov['peak_loc_err_mm_median']:.2f} |"
        )

    lines.extend([
        "",
        "**Scientific Takeaways (Gel-Only Screening):**",
        f"- **3D Oracle vs 2D Monocular Projection (`LocalPatchRidge` Center+Shape):** Full-grid median NRMSE `{lp3cs['nrmse_full_median']:.4f}` (3D) vs `{lp2cs['nrmse_full_median']:.4f}` (2D pinhole at `T_CS = 30 mm`); deformed-region median `{lp3cs['nrmse_def_median']:.4f}` (3D) vs `{lp2cs['nrmse_def_median']:.4f}` (2D).",
        f"- **Center-Only vs Center+Shape:** Adding hole area, perimeter/normal & covariance shape cues changes Full-Grid median NRMSE from `{lp3c['nrmse_full_median']:.4f}` -> `{lp3cs['nrmse_full_median']:.4f}` (3D) and from `{lp2c['nrmse_full_median']:.4f}` -> `{lp2cs['nrmse_full_median']:.4f}` (2D), and Deformed-Region median NRMSE from `{lp2c['nrmse_def_median']:.4f}` -> `{lp2cs['nrmse_def_median']:.4f}` (2D).",
        "- **Per-Trajectory Held-Out Breakdown (`LocalPatchRidge` Deformed Median NRMSE):**",
        "",
        "| Test Trajectory | Shape / Mode | 3D Center | 3D C+S | 2D Center | 2D C+S | Peak GT Max (mm) |",
        "|---|---|---|---|---|---|---|",
    ])
    for tr in cfg["trajectories"]["test"]:
        tid = tr["id"]
        pk = max(r["max_peak_delta_m"] for r in s151["trajectories"] if r["id"] == tid) * 1e3
        lines.append(
            f"| `{tid}` | {tr['shape']} ({tr['mode']}) | "
            f"{s152['models']['LocalPatchRidge::3D_center']['per_trajectory'][tid]['nrmse_def_median']:.4f} | "
            f"{s152['models']['LocalPatchRidge::3D_center_plus_shape']['per_trajectory'][tid]['nrmse_def_median']:.4f} | "
            f"{s152['models']['LocalPatchRidge::2D_center']['per_trajectory'][tid]['nrmse_def_median']:.4f} | "
            f"{s152['models']['LocalPatchRidge::2D_center_plus_shape']['per_trajectory'][tid]['nrmse_def_median']:.4f} | "
            f"{pk:.3f} |"
        )

    lines.extend([
        "",
        "## 5. Held-Out Failure Cases (At Least 3 Distinct Regimes)",
        "",
        "| Rank | Trajectory (Step) | GT Peak (mm) | 2D C+S Def NRMSE | 3D C+S Def NRMSE | Peak Amp Err 2D (mm) | Physical Diagnosis |",
        "|---|---|---|---|---|---|---|",
    ])
    for idx, fc in enumerate(s152["failure_cases"], start=1):
        lines.append(
            f"| {idx} | `{fc['traj_id']}` (step {fc['step']}) | {fc['peak_gt_mm']:.3f} | {fc['nrmse_def_2d']:.4f} | "
            f"{fc['nrmse_def_3d']:.4f} | {fc['peak_amp_err_2d_mm']:.3f} | "
            f"{_root_cause_note(fc['traj_id'], fc['peak_gt_mm'], fc['nrmse_def_2d'], fc['nrmse_def_3d'])} |"
        )

    lines.extend([
        "",
        "## 6. Sensitivity Diagnostics (Non-Gating)",
        "",
        "- **Camera stand-off (`T_CS = 20 / 30 / 40 mm`):** Full-grid median NRMSE for `2D_center_plus_shape` is "
        f"`20 mm: {s152['standoff_sensitivity']['20mm']['2D_center_plus_shape']['nrmse_full_median']:.4f}` (out_of_fov={s152['standoff_sensitivity']['20mm']['out_of_fov_count']} boundary samples clipped at sensor edge), "
        f"`30 mm: {s152['standoff_sensitivity']['30mm']['2D_center_plus_shape']['nrmse_full_median']:.4f}` (out_of_fov={s152['standoff_sensitivity']['30mm']['out_of_fov_count']}), "
        f"`40 mm: {s152['standoff_sensitivity']['40mm']['2D_center_plus_shape']['nrmse_full_median']:.4f}` (out_of_fov={s152['standoff_sensitivity']['40mm']['out_of_fov_count']}).",
        "- **Boundary localization noise (`2D_center_plus_shape` full median NRMSE):** "
        + ", ".join(f"`{k}: {v['nrmse_full_median']:.4f}`" for k, v in s152["boundary_noise_sensitivity"].items()) + ".",
        "",
        "## 7. Diagnostic Figures",
        "",
        "![Virtual Marker Motion](figures/m15_fig1_virtual_markers_motion.png)",
        "",
        "![GT vs Reconstructed Maps](figures/m15_fig2_gt_vs_recon_maps.png)",
        "",
        "![Observability Comparison](figures/m15_fig3_observability_comparison.png)",
        "",
        "![Failure Cases](figures/m15_fig4_failure_cases.png)",
        "",
        "![Sensitivity Diagnostics](figures/m15_fig5_camera_standoff_and_noise.png)",
        "",
        "## 8. Limitations & Next Milestone (M2)",
        "",
        "- **Strict scope caveat:** M1.5 evaluates virtual apertures inside a homogeneous `0.1 MPa` gel-only layer under ideal pinhole projection. It omits in-plane inextensibility of embedded `< 0.1 mm` perforated paper (which converts vertical indentation into lateral aperture contraction/expansion differently than unconstrained gel — critical to model physically in M2/M3!), acrylic window refraction, radial lens distortion, lighting shadows, and partial external-object visibility.",
        "- **Next milestone (requires explicit approval):** **M2 — Actual Gel–Mesh Structure** (coupled perforated paper + silicone FEM, 5:1 serial tensile sanity check, CAD-verified pitch/margin/housing placement).",
        "",
    ])
    (out / "M1_5_REPORT.md").write_text("\n".join(lines), encoding="utf-8")
    print(f"Wrote {out / 'M1_5_REPORT.md'} and {out / 'qc_m15.json'} (overall_passed={overall_pass})")
    return 0 if overall_pass else 1


if __name__ == "__main__":
    raise SystemExit(main())
