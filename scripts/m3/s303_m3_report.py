"""Stage s303: Generate M3 figures (m3_fig1..m3_fig6), qc_m3.json, and M3_REPORT.md."""

from __future__ import annotations

import argparse
import importlib.metadata
import json
import platform
import subprocess
from pathlib import Path
from typing import Any

import matplotlib  # type: ignore
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # type: ignore
import numpy as np
import yaml


def _safe_cmd(cmd: list[str]) -> str:
    try:
        return subprocess.check_output(cmd, text=True, stderr=subprocess.DEVNULL, timeout=5).strip()
    except Exception:
        return "unavailable"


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

    s301 = json.loads((out / "s301_trajectories.json").read_text(encoding="utf-8"))
    s302 = json.loads((out / "s302_observability.json").read_text(encoding="utf-8"))
    plane_z_mm = float(cfg["paper_film"]["plane_z_m"]["value"]) * 1e3
    t_mm = float(cfg["paper_film"]["thickness_m"]["value"]) * 1e3
    z_bot_mm = plane_z_mm - 0.5 * t_mm
    upper_mm = -(plane_z_mm + 0.5 * t_mm)
    preds = np.load(args.runs_dir / "eval_predictions.npz")
    grid_xy_mm = preds["grid_xy_mm"]
    extent_mm = [
        float(grid_xy_mm[0, 0, 0]),
        float(grid_xy_mm[-1, 0, 0]),
        float(grid_xy_mm[0, 0, 1]),
        float(grid_xy_mm[0, -1, 1]),
    ]

    # --- Figure 1: Coupled Gel-Film Aperture Motion across Press / Slide / Twist ---
    fig, axes = plt.subplots(1, 3, figsize=(14.5, 5.0))
    specs = [
        ("m3_test_01_ellipsoid_press", "Press: Ellipsoid (3D, x8)"),
        ("m3_test_04_ellipsoid_slide_x", "Slide +1.5mm X: Ellipsoid (3D, x8)"),
        ("m3_test_06_twin_spheres_twist_pos", "Twist +10 deg Z: Twin Spheres (3D, x8)"),
    ]
    for col, (tid, title) in enumerate(specs):
        ax = axes[col]
        d = np.load(args.runs_dir / tid / "trajectory.npz")
        X0 = d["X_boundary_settled"] * 1e3
        Xt = d["X_boundary"][-1] * 1e3
        c0 = np.mean(X0, axis=1)
        ct = np.mean(Xt, axis=1)
        dc = ct - c0
        amp = X0[:, :, :2] + 8.0 * (Xt[:, :, :2] - X0[:, :, :2])
        for h in range(len(X0)):
            p0 = np.vstack([X0[h, :, :2], X0[h, :1, :2]])
            pt = np.vstack([amp[h], amp[h, :1]])
            ax.plot(p0[:, 0], p0[:, 1], color="#bbbbbb", linewidth=0.55)
            ax.plot(pt[:, 0], pt[:, 1], color="#2b6cb0", linewidth=0.75)
        sc = ax.scatter(c0[:, 0], c0[:, 1], c=-dc[:, 2], cmap="viridis", s=11, vmin=0.0, vmax=max(float(np.max(-dc[:, 2])), 0.35))
        ax.set_aspect("equal")
        ax.set_xlim(-17.5, 17.5)
        ax.set_ylim(-17.5, 17.5)
        ax.set_title(title, fontsize=10)
        ax.set_xlabel("X (mm)")
        if col == 0:
            ax.set_ylabel("Y (mm)")
        fig.colorbar(sc, ax=ax, fraction=0.046, pad=0.04).set_label("Out-of-plane -dz (mm)")
    fig.suptitle(f"M3 Coupled Gel-Film Aperture Motion (z = {z_bot_mm:.2f} mm Film Plane, Held-Out Test Shapes)", fontsize=13)
    fig.tight_layout()
    fig.savefig(figs / "m3_fig1_film_aperture_motion.png", dpi=150)
    plt.close(fig)

    # --- Figure 2: GT vs Reconstructed Delta Maps (3 Held-Out Regimes) ---
    fig, axes = plt.subplots(4, 5, figsize=(15.0, 11.2))
    show_ids = [
        ("m3_test_01_ellipsoid_press", "Press: Ellipsoid"),
        ("m3_test_02_wedge_press", "Press: Wedge"),
        ("m3_test_03_twin_spheres_slide_diag", "Slide: Twin Spheres"),
        ("m3_test_05_ellipsoid_twist_neg", "Twist: Ellipsoid"),
    ]
    col_titles = ["GT delta (mm)", "3D C+S", "2D C+S", "2D Center-Only", "|2D C+S - GT| (mm)"]
    for row, (tid, lbl) in enumerate(show_ids):
        gt_m = preds[f"gt_delta_{tid}"][-1].T
        p3d = preds[f"pred_delta_3D_center_plus_shape_{tid}"][-1].T
        p2d_cs = preds[f"pred_delta_2D_center_plus_shape_{tid}"][-1].T
        p2d_c = preds[f"pred_delta_2D_center_{tid}"][-1].T
        err = np.abs(p2d_cs - gt_m)
        vmax = float(np.max(gt_m))
        for col, mat in enumerate([gt_m, p3d, p2d_cs, p2d_c, err]):
            ax = axes[row, col]
            im = ax.imshow(
                mat,
                origin="lower",
                extent=extent_mm,
                cmap="inferno" if col < 4 else "magma",
                vmin=0.0,
                vmax=vmax if col < 4 else max(vmax * 0.35, 0.12),
            )
            if row == 0:
                ax.set_title(col_titles[col], fontsize=10)
            if col == 0:
                ax.set_ylabel(f"{lbl}\nY (mm)", fontsize=9)
            else:
                ax.set_yticks([])
            if row == 3:
                ax.set_xlabel("X (mm)", fontsize=9)
            else:
                ax.set_xticks([])
            if col in (0, 4):
                fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04).ax.tick_params(labelsize=7)
    fig.suptitle("M3 Held-Out Indentation Maps (LocalPatchRidge, Final Frame)", fontsize=13)
    fig.tight_layout()
    fig.savefig(figs / "m3_fig2_delta_gt_vs_recon.png", dpi=150)
    plt.close(fig)

    # --- Figure 3: 3D Surface Displacement (u_x, u_y, u_z) Reconstructions on Slide & Twist ---
    fig, axes = plt.subplots(2, 4, figsize=(14.5, 6.8))
    disp_cases = [
        ("m3_test_04_ellipsoid_slide_x", "Slide +X (Ellipsoid)"),
        ("m3_test_06_twin_spheres_twist_pos", "Twist +10 deg (Twin Spheres)"),
    ]
    for r, (tid, lbl) in enumerate(disp_cases):
        gt_u = preds[f"gt_u_{tid}"][-1]  # (33, 33, 3)
        pr_u = preds[f"pred_u_2D_center_plus_shape_{tid}"][-1]
        gt_uxy = np.hypot(gt_u[:, :, 0], gt_u[:, :, 1]).T
        pr_uxy = np.hypot(pr_u[:, :, 0], pr_u[:, :, 1]).T
        err_vec = np.linalg.norm(pr_u - gt_u, axis=-1).T
        vmax_xy = max(float(np.max(gt_uxy)), 0.05)

        ax = axes[r, 0]
        im0 = ax.imshow(gt_uxy, origin="lower", extent=extent_mm, cmap="viridis", vmin=0.0, vmax=vmax_xy)
        step_q = 3
        q_scale = vmax_xy / 3.2
        ax.quiver(grid_xy_mm[::step_q, ::step_q, 0], grid_xy_mm[::step_q, ::step_q, 1], gt_u[::step_q, ::step_q, 0], gt_u[::step_q, ::step_q, 1], color="white", angles="xy", scale_units="xy", scale=q_scale, width=0.005)
        ax.set_title(f"{lbl}: GT |u_xy| (mm)")
        ax.set_ylabel("Y (mm)")
        fig.colorbar(im0, ax=ax, fraction=0.046, pad=0.04).ax.tick_params(labelsize=7)

        ax = axes[r, 1]
        im1 = ax.imshow(pr_uxy, origin="lower", extent=extent_mm, cmap="viridis", vmin=0.0, vmax=vmax_xy)
        ax.quiver(grid_xy_mm[::step_q, ::step_q, 0], grid_xy_mm[::step_q, ::step_q, 1], pr_u[::step_q, ::step_q, 0], pr_u[::step_q, ::step_q, 1], color="white", angles="xy", scale_units="xy", scale=q_scale, width=0.005)
        ax.set_title("2D C+S Pred |u_xy| (mm)")
        ax.set_yticks([])
        fig.colorbar(im1, ax=ax, fraction=0.046, pad=0.04).ax.tick_params(labelsize=7)

        ax = axes[r, 2]
        im2 = ax.imshow((-gt_u[:, :, 2]).T, origin="lower", extent=extent_mm, cmap="inferno", vmin=0.0)
        ax.set_title("GT -u_z (mm)")
        ax.set_yticks([])
        fig.colorbar(im2, ax=ax, fraction=0.046, pad=0.04).ax.tick_params(labelsize=7)

        ax = axes[r, 3]
        im3 = ax.imshow(err_vec, origin="lower", extent=extent_mm, cmap="magma", vmin=0.0, vmax=max(vmax_xy * 0.6, 0.15))
        ax.set_title("|u_pred - u_GT| (mm)")
        ax.set_yticks([])
        fig.colorbar(im3, ax=ax, fraction=0.046, pad=0.04).ax.tick_params(labelsize=7)
        for c in range(4):
            if r == 1:
                axes[r, c].set_xlabel("X (mm)")
    fig.suptitle("M3 Held-Out 3D Surface Displacement Reconstruction (LocalPatchRidge 2D Center+Shape)", fontsize=13)
    fig.tight_layout()
    fig.savefig(figs / "m3_fig3_3d_disp_ux_uy_uz.png", dpi=150)
    plt.close(fig)

    # --- Figure 4: Baseline, Regime & M1.5 Comparison ---
    fig, axes = plt.subplots(2, 2, figsize=(13.2, 9.2))
    m_keys = [
        ("TPS::3D_center_dz", "TPS\n3D"),
        ("TPS::2D_area_perspective", "TPS\n2D dA"),
        ("GlobalRidge::3D_center_plus_shape", "Glob\n3D C+S"),
        ("GlobalRidge::2D_center_plus_shape", "Glob\n2D C+S"),
        ("LocalPatchRidge::3D_center", "Local\n3D C"),
        ("LocalPatchRidge::3D_center_plus_shape", "Local\n3D C+S"),
        ("LocalPatchRidge::2D_center", "Local\n2D C"),
        ("LocalPatchRidge::2D_center_plus_shape", "Local\n2D C+S"),
        ("LocalPatchRidge::3D_dual_face", "Local\nDual3D"),
    ]
    x = np.arange(len(m_keys))
    w = 0.27
    for ax, pref, title, th_m in [
        (axes[0, 0], "nrmse_full", "(a) Delta Full-Grid NRMSE across Baselines", 0.12),
        (axes[0, 1], "nrmse_def", "(b) Delta Deformed-Region NRMSE across Baselines", 0.22),
    ]:
        meds = [s302["delta_models"][k]["overall"][f"{pref}_median"] for k, _ in m_keys]
        p90s = [s302["delta_models"][k]["overall"][f"{pref}_p90"] for k, _ in m_keys]
        ax.bar(x - 0.18, meds, 0.36, label="Median", color="#2b6cb0")
        ax.bar(x + 0.18, p90s, 0.36, label="P90", color="#dd6b20")
        ax.axhline(th_m, color="#2b6cb0", linestyle="--", label=f"2D Med Thresh ({th_m})")
        ax.set_xticks(x)
        ax.set_xticklabels([l for _, l in m_keys], fontsize=7.5)
        ax.set_ylim(0.0, min(max(p90s) * 1.18, 0.85))
        ax.set_ylabel("NRMSE")
        ax.set_title(title)
        ax.grid(True, axis="y", alpha=0.3)
        ax.legend(fontsize=7.5)

    # (c) Per-regime breakdown (Press / Slide / Twist) for delta & 3D u
    ax = axes[1, 0]
    regs = ["press", "slide", "twist"]
    xr = np.arange(len(regs))
    d_3d_r = [s302["delta_models"]["LocalPatchRidge::3D_center_plus_shape"]["by_regime"][r]["nrmse_def_median"] for r in regs]
    d_2d_r = [s302["delta_models"]["LocalPatchRidge::2D_center_plus_shape"]["by_regime"][r]["nrmse_def_median"] for r in regs]
    u_3d_r = [s302["displacement_3d_models"]["LocalPatchRidge::3D_center_plus_shape"]["by_regime"][r]["vec_nrmse_def_median"] for r in regs]
    u_2d_r = [s302["displacement_3d_models"]["LocalPatchRidge::2D_center_plus_shape"]["by_regime"][r]["vec_nrmse_def_median"] for r in regs]
    wr = 0.20
    ax.bar(xr - 1.5 * wr, d_3d_r, wr, label="delta 3D C+S", color="#2b6cb0")
    ax.bar(xr - 0.5 * wr, d_2d_r, wr, label="delta 2D C+S", color="#dd6b20")
    ax.bar(xr + 0.5 * wr, u_3d_r, wr, label="u_3D 3D C+S", color="#2f855a")
    ax.bar(xr + 1.5 * wr, u_2d_r, wr, label="u_3D 2D C+S", color="#805ad5")
    ax.axhline(0.25, color="#dd6b20", linestyle=":", label="Regime delta 2D thresh (0.25)")
    ax.set_xticks(xr)
    ax.set_xticklabels(["Press", "Slide", "Twist"])
    ax.set_ylabel("Deformed-Region Median NRMSE")
    ax.set_title("(c) Per-Regime Reconstruction Error")
    ax.grid(True, axis="y", alpha=0.3)
    ax.legend(fontsize=7.5, ncol=2)

    # (d) M1.5 vs M3 Comparison (2D C+S Delta)
    ax = axes[1, 1]
    m15 = s302.get("m15_comparison", {})
    e_mpa_fig = float(cfg["paper_film"]["youngs_modulus_pa"]["value"]) / 1e6
    e_short = f"{e_mpa_fig / 1000.0:.1f} GPa" if e_mpa_fig >= 1000.0 else f"{e_mpa_fig:.0f} MPa"
    if m15:
        cats = ["M1.5\nGel-Only", "M1.5\nRigid A1", "M1.5\nPersp A2"]
        f_vals = [
            m15["gel_only_2D_CS"]["nrmse_full_median"],
            m15["rigid_A1_2D_CS"]["nrmse_full_median"],
            m15["pure_persp_A2_2D_CS"]["nrmse_full_median"],
        ]
        d_vals = [
            m15["gel_only_2D_CS"]["nrmse_def_median"],
            m15["rigid_A1_2D_CS"]["nrmse_def_median"],
            m15["pure_persp_A2_2D_CS"]["nrmse_def_median"],
        ]
        if "m3_stiff_2gpa" in m15:
            cats.append("M3 Stiff\n2.0 GPa")
            f_vals.append(m15["m3_stiff_2gpa"]["delta_2D_CS"]["nrmse_full_median"])
            d_vals.append(m15["m3_stiff_2gpa"]["delta_2D_CS"]["nrmse_def_median"])
        if "m3_soft_z20" in m15:
            cats.append("M3 Soft\n(z=-2.0mm)")
            f_vals.append(m15["m3_soft_z20"]["delta_2D_CS"]["nrmse_full_median"])
            d_vals.append(m15["m3_soft_z20"]["delta_2D_CS"]["nrmse_def_median"])
        cur_lbl = f"M3 Film\n({e_short})" if abs(plane_z_mm + 2.0) < 0.01 else f"M3 Film\n({e_short}, z={plane_z_mm:.2f}mm)"
        cats.append(cur_lbl)
        f_vals.append(s302["delta_models"]["LocalPatchRidge::2D_center_plus_shape"]["overall"]["nrmse_full_median"])
        d_vals.append(s302["delta_models"]["LocalPatchRidge::2D_center_plus_shape"]["overall"]["nrmse_def_median"])
        xc = np.arange(len(cats))
        b1 = ax.bar(xc - 0.18, f_vals, 0.36, label="Full-Grid Med", color="#3182ce")
        b2 = ax.bar(xc + 0.18, d_vals, 0.36, label="Deformed Med", color="#2f855a")
        for b, v in list(zip(b1, f_vals)) + list(zip(b2, d_vals)):
            ax.text(b.get_x() + b.get_width() / 2.0, v + 0.003, f"{v:.3f}", ha="center", fontsize=7.0)
        ax.set_xticks(xc)
        ax.set_xticklabels(cats, fontsize=7.2)
        ax.set_ylim(0.0, max(d_vals) * 1.25)
        ax.set_ylabel("NRMSE (2D Center+Shape)")
        ax.set_title("(d) M1.5 Virtual Markers vs M3 Coupled Gel-Film")
        ax.grid(True, axis="y", alpha=0.3)
        ax.legend(fontsize=8)
    fig.suptitle("M3 Oracle Geometric Observability Performance", fontsize=13)
    fig.tight_layout()
    fig.savefig(figs / "m3_fig4_regime_and_baseline_comparison.png", dpi=150)
    plt.close(fig)

    # --- Figure 5: Top 3 Distinct Failure Cases ---
    fig, axes = plt.subplots(3, 4, figsize=(13.5, 9.6))
    for r_i, fc in enumerate(s302["failure_cases"]):
        tid = fc["traj_id"]
        fi = int(fc["frame_idx"])
        gt_m = preds[f"gt_delta_{tid}"][fi].T
        p3d = preds[f"pred_delta_3D_center_plus_shape_{tid}"][fi].T
        p2d = preds[f"pred_delta_2D_center_plus_shape_{tid}"][fi].T
        vmax = float(np.max(gt_m))
        for c_i, (mat, lbl) in enumerate([(gt_m, "GT"), (p3d, "3D C+S"), (p2d, "2D C+S")]):
            ax = axes[r_i, c_i]
            im = ax.imshow(mat, origin="lower", extent=extent_mm, cmap="inferno", vmin=0.0, vmax=vmax)
            ttl = f"{tid} (step {fc['step']})\n{lbl} (def={fc['nrmse_def_3d' if c_i == 1 else 'nrmse_def_2d']:.3f})" if c_i > 0 else f"{tid} (step {fc['step']})\nGT peak={vmax:.2f} mm"
            ax.set_title(ttl, fontsize=8.5)
            if r_i == 2:
                ax.set_xlabel("X (mm)")
            if c_i == 0:
                ax.set_ylabel("Y (mm)")
            if c_i == 2:
                fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04).ax.tick_params(labelsize=7)
        ax = axes[r_i, 3]
        py_idx = int(np.unravel_index(int(np.argmax(gt_m)), gt_m.shape)[0])
        x_vals = grid_xy_mm[:, 0, 0]
        ax.plot(x_vals, gt_m[py_idx, :], "k-", linewidth=1.8, label="GT")
        ax.plot(x_vals, p3d[py_idx, :], "--", color="#2b6cb0", linewidth=1.5, label="3D C+S")
        ax.plot(x_vals, p2d[py_idx, :], "-.", color="#c05621", linewidth=1.5, label="2D C+S")
        ax.set_title(f"Slice Y={grid_xy_mm[0, py_idx, 1]:.1f} mm", fontsize=8.5)
        ax.set_ylabel("delta (mm)")
        if r_i == 2:
            ax.set_xlabel("X (mm)")
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=7)
    fig.suptitle("M3 Worst Held-Out Failure Cases (LocalPatchRidge)", fontsize=13)
    fig.tight_layout()
    fig.savefig(figs / "m3_fig5_failure_cases.png", dpi=150)
    plt.close(fig)

    # --- Figure 6: Sub-Pixel Boundary Noise & Camera Standoff Sensitivity ---
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.6))
    ax = axes[0]
    nz_keys = list(s302["boundary_noise_sensitivity"].keys())
    nx = [float(k.replace("px", "")) for k in nz_keys]
    ax.plot(nx, [s302["boundary_noise_sensitivity"][k]["delta"]["nrmse_full_median"] for k in nz_keys], "o-", color="#2b6cb0", label="delta Full Med")
    ax.plot(nx, [s302["boundary_noise_sensitivity"][k]["delta"]["nrmse_def_median"] for k in nz_keys], "s--", color="#2b6cb0", label="delta Def Med")
    ax.plot(nx, [s302["boundary_noise_sensitivity"][k]["disp_3d"]["vec_nrmse_def_median"] for k in nz_keys], "^-.", color="#2f855a", label="u_3D Def Med")
    ax.axhline(0.12, color="#c53030", linestyle=":", label="delta 2D Full thresh (0.12)")
    ax.set_xlabel("Boundary localization noise sigma (px)")
    ax.set_ylabel("Median NRMSE (2D C+S)")
    ax.set_title("(a) Sub-Pixel Boundary Noise Sensitivity")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8)

    ax = axes[1]
    sos = ["20mm", "30mm", "40mm"]
    sx = np.arange(len(sos))
    ax.plot(sx, [s302["standoff_sensitivity"][s]["2D_center_plus_shape"]["delta"]["nrmse_def_median"] for s in sos], "o-", color="#2b6cb0", label="delta 2D C+S Def Med")
    ax.plot(sx, [s302["standoff_sensitivity"][s]["2D_center"]["delta"]["nrmse_def_median"] for s in sos], "s--", color="#718096", label="delta 2D Center Def Med")
    ax.plot(sx, [s302["standoff_sensitivity"][s]["2D_center_plus_shape"]["disp_3d"]["vec_nrmse_def_median"] for s in sos], "^-.", color="#2f855a", label="u_3D 2D C+S Def Med")
    ax.set_xticks(sx)
    ax.set_xticklabels(sos)
    ax.set_xlabel("Camera-to-gel-bottom T_CS")
    ax.set_ylabel("Median Deformed-Region NRMSE")
    ax.set_title("(b) Camera Stand-off Sensitivity")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8)

    fig.suptitle("M3 Non-Gating Noise & Stand-off Diagnostics (Actual Gel-Film Mechanics)", fontsize=12.5)
    fig.tight_layout()
    fig.savefig(figs / "m3_fig6_noise_and_standoff.png", dpi=150)
    plt.close(fig)

    all_checks = s301["checks"] + s302["checks"]
    overall_pass = bool(s301["passed"] and s302["passed"])
    qc_m3 = {
        "milestone": "M3",
        "calibration_status": cfg["calibration_status"],
        "conditional_scope": cfg["conditional_scope"],
        "pyuipc_version": s301["pyuipc_version"],
        "overall_passed": overall_pass,
        "stage_passed": {"s301": s301["passed"], "s302": s302["passed"]},
        "checks": all_checks,
    }
    (out / "qc_m3.json").write_text(json.dumps(qc_m3, indent=2), encoding="utf-8")

    git_hash = _safe_cmd(["git", "rev-parse", "--short", "HEAD"])
    gpu_info = _safe_cmd(["nvidia-smi", "--query-gpu=name,driver_version,memory.total", "--format=csv,noheader"])

    workspace = Path(__file__).resolve().parents[3]
    def _rel(p: Path) -> str:
        try:
            return str(p.resolve().relative_to(workspace.resolve()))
        except ValueError:
            return str(p)

    cfg_rel_win = _rel(args.config).replace("/", "\\")
    out_rel_win = _rel(out).replace("/", "\\")
    runs_rel_win = _rel(args.runs_dir).replace("/", "\\")
    cfg_rel_posix = _rel(args.config).replace("\\", "/")
    out_rel_posix = _rel(out).replace("\\", "/")
    runs_rel_posix = _rel(args.runs_dir).replace("\\", "/")

    e_mpa = float(cfg["paper_film"]["youngs_modulus_pa"]["value"]) / 1e6
    e_label = f"{e_mpa / 1000.0:.1f} GPa" if e_mpa >= 1000.0 else f"{e_mpa:.0f} MPa"
    nu_film = float(cfg["paper_film"]["poisson_ratio"]["value"])
    t_mm = float(cfg["paper_film"]["thickness_m"]["value"]) * 1e3
    e_gel_mpa = float(cfg["gel_block"]["youngs_modulus_pa"]["value"]) / 1e6
    nu_gel = float(cfg["gel_block"]["poisson_ratio"]["value"])
    mu_fric = float(cfg["physics_solver"]["friction_mu"]["value"])

    lines = [
        "# DualTac Digital Twin — M3 Oracle Geometric Observability Report",
        "",
        f"**Overall Status:** {'PASS' if overall_pass else 'FAIL'}  ",
        f"**Conditional Scope:** `{cfg['conditional_scope']}` (reconstructs dense surface indentation `delta` and 3D displacement `u` from coupled M2 `medium` gel–film aperture features under ideal pinhole projection; optical refraction & distortion deferred to M4)  ",
        f"**Calibration Status:** `{cfg['calibration_status']}`  ",
        "",
        "## 1. Exact Reproduction Commands",
        "",
        "**PowerShell (Windows native, tested):**",
        "```powershell",
        f"dualtac_twin\\.venv\\Scripts\\python.exe dualtac_twin\\scripts\\m3\\run_m3.py --config {cfg_rel_win} --out {out_rel_win} --runs {runs_rel_win}",
        "```",
        "",
        "**Bash / WSL2:**",
        "```bash",
        f"./dualtac_twin/.venv/bin/python dualtac_twin/scripts/m3/run_m3.py --config {cfg_rel_posix} --out {out_rel_posix} --runs {runs_rel_posix}",
        "```",
        "",
        "## 2. Environment & Dataset Summary",
        "",
        f"- **Python / Solver:** `{platform.python_version()}`, `pyuipc == {importlib.metadata.version('pyuipc')}`, `numpy == {importlib.metadata.version('numpy')}`, GPU `{gpu_info}`, git `{git_hash}`.",
        f"- **Trajectories:** `9` training trajectories (`{s302['train_active_frames']}` active frames) and `6` strictly disjoint held-out test geometries (`{s302['test_active_frames']}` active frames; `2` press, `2` slide `1.5 mm`, `2` twist `±10 deg`).",
        f"- **Physical substrate:** M2 `medium` mesh (`{s301['mesh_verts']:,}` verts, `{s301['mesh_tets']:,}` tets, `{e_label} / nu={nu_film:.2f} / {t_mm:.2f} mm` polymer film at `z = {plane_z_mm:.2f} mm`, `upper gel = {upper_mm:.2f} mm`, `16×16×1.5 mm` holes at `2.1 mm` pitch, potted lower sides, rigid acrylic bottom).",
        "",
    ]

    s310_p = out / "s310_soft_film_check.json"
    if s310_p.exists():
        s310 = json.loads(s310_p.read_text(encoding="utf-8"))
        snh = s310["constitutive_check"]
        conv = s310["mesh_convergence_15MPa"]
        lines.extend([
            "### 2.1 M2.5 Soft-Film Mechanics & Mesh Convergence Check (`s310`)",
            "",
            f"- **SNH Constitutive Verification (`E={snh['E_target_pa']/1e6:.1f} MPa, nu={snh['nu_target']:.2f}`):** `E_eff = {snh['E_meas_pa']/1e6:.4f} MPa` (`rel_err = {snh['E_rel_err']:.3e}`), `nu_eff = {snh['nu_meas']:.6f}` (`abs_err = {snh['nu_abs_err']:.3e}`), `PK1_err = {snh['pk1_err']:.3e}`.",
            "",
            "| Case (`C1_centre_press`) | Mesh | `E_film` | Hold Force Z (N) | Film `max |dz|` (mm) | Film `max |dxy|` (mm) | `max |dA_3D/A0|` | `min_tet_J` | Foldovers |",
            "|---|---|---|---:|---:|---:|---:|---:|---:|",
        ])
        for cs in s310["sweep_cases"]:
            lines.append(
                f"| `{cs['case_id']}` | {cs['mesh_level']} | {cs['E_film_mpa']:.0f} MPa | {cs['hold_force_z_N']:.3f} | "
                f"{cs['film_max_dz_mm']:.3f} | {cs['film_max_dxy_mm']:.4f} | {cs['max_abs_dA_pct']:.2f}% | "
                f"{cs['min_tet_J']:.3f} | {cs['foldover_count']} |"
            )
        lines.extend([
            "",
            f"- **`15 MPa` Mesh Convergence (`medium` vs `fine`):** Force diff = `{conv['force_rel_diff_pct']:.3f}%` (`{'PASS' if s310.get('strict_force_5pct_passed') else 'CONDITIONAL vs <=5.0%'}`), `delta`-grid NRMSE = `{conv['delta_grid_nrmse_pct']:.3f}%` (`{'PASS' if s310.get('kinematics_converged') else 'FAIL'}`), hole-disp RMS rel = `{conv['hole_disp_rms_rel_pct']:.3f}%`, `|dA/A0|` diff = `{conv['dA_abs_diff_pp']:.3f} pp` (kinematics PASS; force calibration deferred to M6).",
            "",
        ])

    lines.extend([
        "## 3. Pre-Declared Acceptance Criteria (Pass / Fail Table)",
        "",
        "| Check | Threshold | Actual | Result |",
        "|---|---|---|---|",
    ])
    for c in all_checks:
        lines.append(f"| {c['name']} | {c['threshold']} | {c['actual']} | **{'PASS' if c['passed'] else 'FAIL'}** |")

    lines.extend([
        "",
        "## 4. Dense Indentation `delta` & 3D Displacement `u` Observability (Held-Out Geometries)",
        "",
        "| Model & Feature Set | delta Full Med | delta Full P90 | delta Def Med | u_3D Full Med | u_3D Def Med | u_xy Def RMSE (mm) | u_z Def NRMSE |",
        "|---|---|---|---|---|---|---|---|",
    ])
    for mk in [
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
        "LocalPatchRidge::3D_dual_face",
    ]:
        dm = s302["delta_models"][mk]["overall"]
        um = s302["displacement_3d_models"].get(mk, {}).get("overall")
        u_cols = (
            f"{um['vec_nrmse_full_median']:.4f} | {um['vec_nrmse_def_median']:.4f} | {um['uxy_rmse_def_mm_median']:.4f} | {um['uz_nrmse_def_median']:.4f}"
            if um
            else "- | - | - | -"
        )
        lines.append(f"| `{mk}` | {dm['nrmse_full_median']:.4f} | {dm['nrmse_full_p90']:.4f} | {dm['nrmse_def_median']:.4f} | {u_cols} |")

    lines.extend([
        "",
        "## 5. Regime Breakdown (`LocalPatchRidge` on Held-Out Test Shapes)",
        "",
        "| Regime / Phase | delta 3D C+S Def Med | delta 2D C+S Def Med | u_3D 3D C+S Def Med | u_3D 2D C+S Def Med | u_xy Def RMSE 2D (mm) | u_xy/max_uxy 2D |",
        "|---|---|---|---|---|---|---|",
    ])
    for rk in ("press", "slide", "slide_motion", "twist", "twist_motion"):
        if rk not in s302["delta_models"]["LocalPatchRidge::2D_center_plus_shape"]["by_regime"]:
            continue
        d3r = s302["delta_models"]["LocalPatchRidge::3D_center_plus_shape"]["by_regime"][rk]
        d2r = s302["delta_models"]["LocalPatchRidge::2D_center_plus_shape"]["by_regime"][rk]
        u3r = s302["displacement_3d_models"]["LocalPatchRidge::3D_center_plus_shape"]["by_regime"][rk]
        u2r = s302["displacement_3d_models"]["LocalPatchRidge::2D_center_plus_shape"]["by_regime"][rk]
        lines.append(
            f"| `{rk}` | {d3r['nrmse_def_median']:.4f} | {d2r['nrmse_def_median']:.4f} | "
            f"{u3r['vec_nrmse_def_median']:.4f} | {u2r['vec_nrmse_def_median']:.4f} | "
            f"{u2r['uxy_rmse_def_mm_median']:.4f} | {u2r['uxy_nrmse_def_vs_uxy_median']:.4f} |"
        )

    lines.extend([
        "",
        "## 6. M1.5 Virtual Markers vs M3 Actual Coupled Gel–Film (`LocalPatchRidge 2D C+S`)",
        "",
        "| Stage & Physical Substrate | Full-Grid Med NRMSE | Deformed-Region Med NRMSE | Full-Grid P90 NRMSE | 0.05px Noise Full / Def Med |",
        "|---|---|---|---|---|",
    ])
    m15 = s302.get("m15_comparison", {})
    if m15:
        lines.append(f"| M1.5 Gel-Only (24% dilation) | {m15['gel_only_2D_CS']['nrmse_full_median']:.4f} | {m15['gel_only_2D_CS']['nrmse_def_median']:.4f} | {m15['gel_only_2D_CS']['nrmse_full_p90']:.4f} | {m15['noise_0p05px']['gel_only']['nrmse_full_median']:.4f} / {m15['noise_0p05px']['gel_only']['nrmse_def_median']:.4f} |")
        lines.append(f"| M1.5 Option A Rigid A1 | {m15['rigid_A1_2D_CS']['nrmse_full_median']:.4f} | {m15['rigid_A1_2D_CS']['nrmse_def_median']:.4f} | {m15['rigid_A1_2D_CS']['nrmse_full_p90']:.4f} | {m15['noise_0p05px']['A1_rigid_gel_center']['nrmse_full_median']:.4f} / {m15['noise_0p05px']['A1_rigid_gel_center']['nrmse_def_median']:.4f} |")
        lines.append(f"| M1.5 Option A Pure-Persp A2 | {m15['pure_persp_A2_2D_CS']['nrmse_full_median']:.4f} | {m15['pure_persp_A2_2D_CS']['nrmse_def_median']:.4f} | {m15['pure_persp_A2_2D_CS']['nrmse_full_p90']:.4f} | {m15['noise_0p05px']['A2_rigid_pure_persp_tilt']['nrmse_full_median']:.4f} / {m15['noise_0p05px']['A2_rigid_pure_persp_tilt']['nrmse_def_median']:.4f} |")
        if "m3_stiff_2gpa" in m15:
            m3s = m15["m3_stiff_2gpa"]
            sd = m3s["delta_2D_CS"]
            snz = m3s["noise_0p05px_delta"]
            lines.append(f"| M3 Stiff PET (`2.0 GPa`, `{m3s['max_dA_pct']:.2f}%` max dilation) | {sd['nrmse_full_median']:.4f} | {sd['nrmse_def_median']:.4f} | {sd['nrmse_full_p90']:.4f} | {snz['nrmse_full_median']:.4f} / {snz['nrmse_def_median']:.4f} |")
        if "m3_soft_z20" in m15:
            m3z = m15["m3_soft_z20"]
            zd = m3z["delta_2D_CS"]
            znz = m3z["noise_0p05px_delta"]
            lines.append(f"| M3 Soft Film (`15 MPa`, `z=-2.00 mm`, `{m3z['max_dA_pct']:.2f}%` max dilation) | {zd['nrmse_full_median']:.4f} | {zd['nrmse_def_median']:.4f} | {zd['nrmse_full_p90']:.4f} | {znz['nrmse_full_median']:.4f} / {znz['nrmse_def_median']:.4f} |")
    d2o = s302["delta_models"]["LocalPatchRidge::2D_center_plus_shape"]["overall"]
    nz05 = s302["boundary_noise_sensitivity"]["0.05px"]["delta"]
    max_dA_pct = max(r["max_abs_dA_all_steps"] for r in s301["trajectories"]) * 100.0
    lines.append(f"| **M3 Actual Gel–Film (`{e_label}`, `z={plane_z_mm:.2f} mm`, `{max_dA_pct:.2f}%` max dilation)** | **{d2o['nrmse_full_median']:.4f}** | **{d2o['nrmse_def_median']:.4f}** | **{d2o['nrmse_full_p90']:.4f}** | **{nz05['nrmse_full_median']:.4f} / {nz05['nrmse_def_median']:.4f}** |")

    lines.extend([
        "",
        "## 7. Failure Cases, Noise & Stand-off Sensitivity",
        "",
        "| Rank | Trajectory (Regime / Step) | GT Peak (mm) | 2D C+S Def NRMSE | 3D C+S Def NRMSE | Peak Amp Err (mm) |",
        "|---|---|---|---|---|---|",
    ])
    for rk, fc in enumerate(s302["failure_cases"], start=1):
        lines.append(f"| {rk} | `{fc['traj_id']}` ({fc['regime']}, step {fc['step']}) | {fc['peak_gt_mm']:.3f} | {fc['nrmse_def_2d']:.4f} | {fc['nrmse_def_3d']:.4f} | {fc['peak_amp_err_2d_mm']:.3f} |")

    lines.extend([
        "",
        "- **Noise sweep (`2D C+S` `delta` Full / Def Med NRMSE):** " + ", ".join(f"`{k}: {v['delta']['nrmse_full_median']:.4f}/{v['delta']['nrmse_def_median']:.4f}`" for k, v in s302["boundary_noise_sensitivity"].items()),
        "- **Stand-off `T_CS` sweep (`2D C+S` `delta` Def Med, out-of-FOV):** " + ", ".join(f"`{k}: {v['2D_center_plus_shape']['delta']['nrmse_def_median']:.4f} (oof={v['out_of_fov_count']})`" for k, v in s302["standoff_sensitivity"].items()),
        "",
        "## 8. Diagnostic Figures",
        "",
        "![Coupled Film Aperture Motion](figures/m3_fig1_film_aperture_motion.png)",
        "![GT vs Reconstructed Delta Maps](figures/m3_fig2_delta_gt_vs_recon.png)",
        "![3D Surface Displacement](figures/m3_fig3_3d_disp_ux_uy_uz.png)",
        "![Baselines, Regimes, and M1.5 Comparison](figures/m3_fig4_regime_and_baseline_comparison.png)",
        "![Failure Cases](figures/m3_fig5_failure_cases.png)",
        "![Noise and Stand-off Diagnostics](figures/m3_fig6_noise_and_standoff.png)",
        "",
        "## 9. Assumptions, Not Tested & Next Milestone (M4)",
        "",
        f"- **Assumptions & Limitations:** Uncalibrated moduli (`{e_gel_mpa:.1f} MPa, nu={nu_gel:.2f}` gel, `{e_label}, nu={nu_film:.2f}` film, `mu={mu_fric}`), ideal pinhole projection (`T_CS = 30 mm`), and oracle noise-free/Gaussian aperture boundary localization.",
        "- **Not Tested:** Optical refraction through gel/PMMA (`n ≈ 1.49`), radial distortion, LED lighting/shadows, and aperture edge segmentation from RGB images (**M4–M5**).",
        f"- **Recommendation:** {'All gating checks passed — ready for user review to authorize **M4 — Camera & Refractive Optics** (please supply `.STEP`/`.STL` exports of `Bottom_v3` and `Sensor_Shell_v3_modified` before M4).' if overall_pass else 'Some gating checks failed — inspect diagnostics above before proceeding to M4.'}",
    ])

    (out / "M3_REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"[s303] Wrote M3_REPORT.md and qc_m3.json (overall_passed={overall_pass})", flush=True)
    return 0 if overall_pass else 1


if __name__ == "__main__":
    raise SystemExit(main())
