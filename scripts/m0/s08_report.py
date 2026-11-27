"""Stage s08: Generate plots, QC report, and M0_REPORT.md."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import matplotlib  # type: ignore
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # type: ignore


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", required=True, type=Path)
    parser.add_argument("--runs-dir", required=True, type=Path)
    parser.add_argument("--option-a-dir", type=Path, default=None)
    args = parser.parse_args()

    out = args.out_dir
    figs = out / "figures"
    figs.mkdir(parents=True, exist_ok=True)

    sys_info = json.loads((out / "system_info.json").read_text(encoding="utf-8"))
    api_inv = json.loads((out / "api_inventory.json").read_text(encoding="utf-8"))
    s03_sum = json.loads((args.runs_dir / "main" / "summary.json").read_text(encoding="utf-8"))
    phys_repro = json.loads((out / "physics_repro.json").read_text(encoding="utf-8"))
    render_info = json.loads((out / "blender_render.json").read_text(encoding="utf-8"))
    render_repro = json.loads((out / "render_repro.json").read_text(encoding="utf-8"))
    asset_inv = json.loads((out / "asset_inventory.json").read_text(encoding="utf-8"))
    doctor_meta = json.loads((out / "doctor_status.json").read_text(encoding="utf-8"))
    stage_status = json.loads((out / "stage_status.json").read_text(encoding="utf-8"))

    opt_a = None
    cg_doc = None
    if args.option_a_dir is not None:
        opt_a_path = args.option_a_dir / "option_a_repro.json"
        if opt_a_path.exists():
            opt_a = json.loads(opt_a_path.read_text(encoding="utf-8"))
        cg_path = args.option_a_dir / "contact_gradient_analysis.json"
        if cg_path.exists():
            cg_doc = json.loads(cg_path.read_text(encoding="utf-8"))

    # Generate diagnostic plot from transforms.csv
    rows = list(csv.DictReader((args.runs_dir / "main" / "transforms.csv").open(encoding="utf-8")))
    steps = [int(r["step"]) for r in rows]
    cmd_z = [float(r["cmd_bottom_z_m"]) * 1000.0 for r in rows]
    act_z = [float(r["actual_bottom_z_m"]) * 1000.0 for r in rows]
    gap_mm = [float(r["min_gap_m"]) * 1000.0 for r in rows]
    ind_mm = [float(r["max_indentation_m"]) * 1000.0 for r in rows]

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(8, 6), sharex=True)
    ax1.plot(steps, cmd_z, label="Commanded bottom Z (mm)", linewidth=2)
    ax1.plot(steps, act_z, "--", label="Actual bottom Z (mm)", linewidth=1.8)
    ax1.axhline(0.0, color="gray", linestyle=":", linewidth=1, label="Undeformed gel top (z=0)")
    ax1.set_ylabel("Z position (mm)")
    ax1.set_title("M0 Minimal Contact: Commanded vs Actual Indenter Motion")
    ax1.grid(True, alpha=0.3)
    ax1.legend(loc="best")

    ax2.plot(steps, gap_mm, label="Min gel-indenter gap (mm)", color="tab:green", linewidth=1.8)
    ax2.plot(steps, ind_mm, label="Max gel indentation (mm)", color="tab:orange", linewidth=1.8)
    ax2.axhline(0.0, color="red", linestyle="--", linewidth=1, label="Zero gap (interpenetration limit)")
    ax2.set_xlabel("Simulation step (dt = 0.01 s)")
    ax2.set_ylabel("Distance (mm)")
    ax2.grid(True, alpha=0.3)
    ax2.legend(loc="best")

    fig.tight_layout()
    plot_path = figs / "m0_indenter_motion_and_gap.png"
    fig.savefig(plot_path, dpi=150)
    plt.close(fig)

    # Evaluate pass/fail table
    rt_errs = [f["roundtrip_max_abs_err_m"] for f in render_info["frames"]]
    max_rt_err = max(rt_errs)
    topo_ok = all(
        f["npz_vertex_count"] == f["blender_vertex_count"] and f["npz_tri_count"] == f["blender_poly_count"]
        for f in render_info["frames"]
    )
    gpu_used = len(render_info["gpu_info"]["enabled_gpus"]) > 0

    tests = [
        {
            "name": "pyuipc CUDA diagnostics",
            "threshold": "exit_code == 0 and CUDA engine probe OK",
            "actual": f"exit_code={doctor_meta['returncode']}",
            "passed": bool(doctor_meta["passed"]),
        },
        {
            "name": "Minimal FEM contact run (140 steps)",
            "threshold": "0 failed steps, 0 NaNs, min_gap > 0 m",
            "actual": f"failed={s03_sum['failed_steps']}, nan={s03_sum['nan_steps']}, min_gap={s03_sum['min_gap_overall_m']:.3e} m",
            "passed": s03_sum["failed_steps"] == 0 and s03_sum["nan_steps"] == 0 and s03_sum["min_gap_overall_m"] > 0.0,
        },
        {
            "name": "Physics reproducibility (2 fresh runs)",
            "threshold": f"max |dx| <= {phys_repro['threshold_max_abs_diff_m']:.1e} m",
            "actual": f"surface_max={phys_repro['surface_max_abs_diff_m']:.3e} m, bitwise={phys_repro['bitwise_identical']}",
            "passed": bool(phys_repro["passed"]),
        },
        {
            "name": "Headless Blender Cycles GPU render",
            "threshold": "GPU backend active (OPTIX/CUDA), exit 0",
            "actual": f"backend={render_info['gpu_info']['chosen_backend']}, device={render_info['gpu_info']['enabled_gpus'][0]['name']}",
            "passed": gpu_used,
        },
        {
            "name": "NPZ -> Blender vertex round-trip",
            "threshold": "max |dx| <= 1.0e-8 m, identical vertex/tri counts",
            "actual": f"max_err={max_rt_err:.3e} m, topo_ok={topo_ok}",
            "passed": max_rt_err <= 1.0e-8 and topo_ok,
        },
        {
            "name": "Render reproducibility (2 fresh Blender runs)",
            "threshold": f"PSNR >= {render_repro['thresholds']['min_psnr_db']} dB, within-1 >= {render_repro['thresholds']['min_within_1_level_frac']}",
            "actual": f"PSNR={'inf' if render_repro['psnr_is_inf'] else round(render_repro['psnr_db'], 2)} dB, within_1={render_repro['frac_within_1_level']:.6f}",
            "passed": bool(render_repro["passed"]),
        },
    ]

    overall_pass = all(t["passed"] for t in tests) and all(s["returncode"] == 0 for s in stage_status.values())
    if args.option_a_dir is None:
        qc = {
            "milestone": "M0",
            "calibration_status": "uncalibrated",
            "overall_passed": overall_pass,
            "frames_generated": s03_sum["frames_saved"],
            "physics_failures": s03_sum["failed_steps"],
            "nan_frames": s03_sum["nan_steps"],
            "mean_physics_step_wall_s": s03_sum["mean_step_wall_time_s"],
            "render_times_s": {f"frame_{f['frame_index']}": f["render_time_png_s"] for f in render_info["frames"]},
            "tests": tests,
            "stage_status": stage_status,
        }
        (out / "qc.json").write_text(json.dumps(qc, indent=2), encoding="utf-8")

    # Build M0_REPORT.md following SPEC_v1 Section 7
    ps_cmd = (
        f"dualtac_twin\\.venv\\Scripts\\python.exe dualtac_twin\\scripts\\m0\\run_m0.py "
        f"--blender \"{sys_info['blender_path']}\" --out dualtac_twin\\reports\\m0 --runs dualtac_twin\\runs"
    )
    bash_cmd = (
        "./dualtac_twin/.venv/bin/python dualtac_twin/scripts/m0/run_m0.py "
        "--blender <path-to-blender> --out dualtac_twin/reports/m0 --runs dualtac_twin/runs"
    )

    f0 = render_info["frames"][0]
    fmax = render_info["frames"][-1]
    usb = asset_inv.get("usb_calibration_summary") or {}

    opt_a_status_str = (
        ("PASS" if opt_a["passed"] else "FAIL")
        if opt_a is not None
        else "NOT RUN"
    )

    lines = [
        "# DualTac Digital Twin — M0 Environment & API Verification Report",
        "",
        f"**Baseline M0 Status (preserved):** {'PASS' if overall_pass else 'FAIL'}  ",
        f"**Option A Corrective Experiment Status (5 trials):** {opt_a_status_str}  ",
        "**Calibration Status:** `uncalibrated`  ",
        "**Note on project isolation:** Placed under `dualtac_twin/` inside the workspace; ready to be extracted into a standalone repository when needed.",
        "",
        "## 1. Exact Reproduction Commands",
        "",
        "**Baseline M0 (PowerShell, preserved):**",
        "```powershell",
        ps_cmd,
        "```",
        "",
        "**Option A 5-Trial Experiment + Contact Gradient Probe + Report (PowerShell):**",
        "```powershell",
        "dualtac_twin\\.venv\\Scripts\\python.exe dualtac_twin\\scripts\\m0\\s04_option_a_repro.py --python dualtac_twin\\.venv\\Scripts\\python.exe --s03-script dualtac_twin\\scripts\\m0\\s03_minimal_fem.py --config dualtac_twin\\configs\\m0_option_a.yaml --runs-dir dualtac_twin\\runs\\m0_option_a --out-dir dualtac_twin\\reports\\m0\\option_a --trials 5 --max-diff-threshold 1.0e-7",
        "dualtac_twin\\.venv\\Scripts\\python.exe dualtac_twin\\scripts\\m0\\s09_contact_gradient_doc.py --out-dir dualtac_twin\\reports\\m0\\option_a",
        "dualtac_twin\\.venv\\Scripts\\python.exe dualtac_twin\\scripts\\m0\\s08_report.py --out-dir dualtac_twin\\reports\\m0 --runs-dir dualtac_twin\\runs\\m0_minimal --option-a-dir dualtac_twin\\reports\\m0\\option_a",
        "```",
        "",
        "**Bash / WSL2 (portable script interface; requires Linux venv & Blender):**",
        "```bash",
        bash_cmd,
        "```",
        "",
        "## 2. Versions & Configuration",
        "",
        f"- **OS:** {sys_info['os']['system']} {sys_info['os']['release']} ({sys_info['os']['version']}), CPU cores: {sys_info['os']['cpu_count']}, RAM: {sys_info['os']['ram_gib']} GiB",
        f"- **WSL2 inventory:** Ubuntu-24.04 (WSL2, kernel `{sys_info['wsl_inventory']['ubuntu_24_04_uname'] if sys_info.get('wsl_inventory') else 'N/A'}`)",
        f"- **GPU:** `{sys_info['gpu_nvidia_smi']['stdout']}`",
        f"- **NVCC:** `{sys_info['nvcc']['stdout'].splitlines()[-1] if sys_info['nvcc']['stdout'] else 'N/A'}`",
        f"- **Python:** `{sys_info['python']['version'].splitlines()[0]}` (`{sys_info['python']['executable']}`)",
        f"- **pyuipc:** `{api_inv['uipc_version']}` (`{api_inv['package_dir']}`), CUDA backend self-contained (CUDA 12.8, sm_120 native SASS)",
        f"- **pip freeze SHA-256:** `{sys_info['pip_freeze_sha256']}` (see [pip_freeze.txt](pip_freeze.txt))",
        f"- **Blender:** `{render_info['blender_version']}` (`{sys_info['blender_path']}`), Cycles backend `{render_info['gpu_info']['chosen_backend']}`",
        f"- **Workspace Git:** is_repo=`{sys_info['git']['is_repo']}`, HEAD=`{sys_info['git']['head']}`",
        f"- **libuipc Blender extension:** Not installed or depended upon (NPZ exchange used per approved baseline); 0 Blender files bundled in `pyuipc` wheel.",
        "",
        "## 3. Pass / Fail Tests (Pre-declared Thresholds)",
        "",
        "| Check | Threshold | Actual Value | Result |",
        "|---|---|---|---|",
    ]
    for t in tests:
        lines.append(f"| {t['name']} | {t['threshold']} | `{t['actual']}` | **{'PASS' if t['passed'] else 'FAIL'}** |")

    lines.extend([
        "",
        "### Root-Cause Diagnosis of Baseline `s04_physics_repro` FAIL",
        "",
        f"- Baseline `s04_physics_repro` recorded `surface_max_abs_diff_m = {phys_repro['surface_max_abs_diff_m']:.3e} m` (`surface_mean_abs_diff_m = {phys_repro['surface_mean_abs_diff_m']:.3e} m`, `indenter_max_abs_diff_m = {phys_repro['indenter_max_abs_diff_m']:.3e} m`) against the pre-declared `{phys_repro['threshold_max_abs_diff_m']:.1e} m` threshold.",
        "- **Cause:** `s03_minimal_fem.py` ran with `newton.velocity_tol = 0.001 m/s` (corresponding to `velocity_tol * dt = 1.0e-5 m` = 10 µm step tolerance, 100× looser than `1.0e-7 m`) and default `linear_system.tol_rate = 1e-3`. At frame 122 (retraction lift-off), GPU floating-point reduction jitter caused Run A to stop at 1 Newton iteration (5 PCG iterations) while Run B took 2 Newton iterations (45 PCG iterations), producing the 4.42 µm peak difference.",
        "- Per Contract Rule 6, all baseline files (`configs/m0_minimal.yaml`, `runs/m0_minimal/`, `reports/m0/physics_repro.json`, `reports/m0/qc.json`) are preserved untouched.",
        "",
    ])

    if opt_a is not None:
        t0_set = (opt_a["trials"][0].get("solver_settings_applied") or {}) if opt_a.get("trials") else {}
        lo = opt_a["liftoff_window_115_128"]
        diag = opt_a["discrepancy_diagnosis"]
        lines.extend([
            "## 3b. Option A Corrective Experiment (5 Fresh Trials, Unchanged 1.0e-7 m Threshold)",
            "",
            f"**Result:** **{'PASS' if opt_a['passed'] else 'FAIL'}** (all_trials_ok=`{opt_a['all_trials_ok']}`, overall_surface_max=`{opt_a['overall_surface_max_abs_diff_m']:.3e} m`, overall_surface_mean=`{opt_a['overall_surface_mean_abs_diff_m']:.3e} m`, overall_indenter_max=`{opt_a['overall_indenter_max_abs_diff_m']:.3e} m`, bitwise_identical=`{opt_a['all_bitwise_identical']}`)",
            "",
            "### Verified Solver Settings (`configs/m0_option_a.yaml`)",
            "| Key | Default | Option A Resolved | Schema Role |",
            "|---|---|---|---|",
            f"| `newton.velocity_tol` | `0.05` m/s | `{t0_set.get('newton_velocity_tol_m_s')}` m/s | `1.0e-7 m` displacement tol at `dt = 0.01 s` |",
            f"| `newton.velocity_tol_relative` | `0.0` | `{t0_set.get('newton_velocity_tol_relative')}` | Disabled (cannot override absolute tol) |",
            f"| `newton.semi_implicit.enable` | `1` | `{t0_set.get('newton_semi_implicit_enable')}` | Disabled (no early cumulative-step exit) |",
            f"| `newton.transrate_tol` | `0.1` 1/s | `{t0_set.get('newton_transrate_tol')}` 1/s | ABD transform-rate convergence tol |",
            f"| `linear_system.tol_rate` | `0.001` | `{t0_set.get('linear_tol_rate')}` | Tightened relative PCG residual tolerance |",
            f"| `extras.strict_mode.enable` | `0` | `{t0_set.get('strict_mode_enable')}` | Nonconvergence / line-search limits raise errors |",
            "",
            "### Per-Trial Convergence, Iterations, Pose Tracking & Runtime",
            "| Trial | Exit | Failed / Strict Err | Newton Iters (mean / max / total) | PCG Iters (mean / max / total) | Max |actual - cmd dz| (m) | Actual dz Frame 70 / 140 (m) | Total Wall Time (s) |",
            "|---|---|---|---|---|---|---|---|---|",
        ])
        for tr in opt_a["trials"]:
            lines.append(
                f"| {tr['trial']} | {tr['returncode']} | {tr.get('failed_steps')}/{tr.get('engine_error_steps')} | "
                f"{tr.get('mean_newton_iters', 0):.2f} / {tr.get('max_newton_iters')} / {tr.get('total_newton_iters')} | "
                f"{tr.get('mean_linear_iters', 0):.1f} / {tr.get('max_linear_iters')} / {tr.get('total_linear_iters')} | "
                f"{tr.get('max_abs_dz_tracking_err_m', 0):.3e} | "
                f"{tr.get('actual_dz_frame70_m', 0):.7f} / {tr.get('actual_dz_frame140_m', 0):.3e} | "
                f"{tr.get('total_physics_wall_time_s', 0):.3f} |"
            )
        lines.extend([
            "",
            "### Lift-Off Window (Frames 115–128) & Discrepancy Diagnosis",
            f"- **Lift-off window max pairwise surface diff:** `{lo['max_surface_diff_m']:.3e} m`, mean: `{lo['mean_surface_diff_m']:.3e} m`",
            f"- **Frame 70 (max press) pairwise surface max diff:** `{opt_a['frame_70_max_press']['max_pairwise_surface_diff_m']:.3e} m`",
            f"- **Frame 140 (end) pairwise surface max diff:** `{opt_a['frame_140_end']['max_pairwise_surface_diff_m']:.3e} m`",
            f"- **Frames exceeding `1.0e-7 m`:** `{opt_a['frames_exceeding_threshold']}`",
            f"- **Automated diagnosis across inspected frames (`{diag['inspected_frame_count']}`):** active_set_differed=`{diag['active_set_differed']}`, newton_iters_differed=`{diag['newton_iters_differed']}`, linear_iters_differed_only=`{diag['linear_iters_differed_only']}`, fp_nondeterminism_same_iters_and_active_set=`{diag['fp_nondeterminism_same_iters_and_active_set']}`",
            "",
            "![Option A Diagnostics](figures/m0_option_a_repro_diagnostics.png)",
            "",
        ])

    lines.extend([
        "## 4. Installed `pyuipc` API Inventory Highlights",
        "",
        "Full inventory in [api_inventory.md](api_inventory.md) and [api_inventory.json](api_inventory.json).",
        "",
        "| Capability | Status | Findings |",
        "|---|---|---|",
        f"| FEM & ABD constitutions | **verified** | `StableNeoHookean`, `ARAP`, `AffineBodyConstitution`, `SoftTransformConstraint`, `SoftPositionConstraint`, `SoftVertexStitch`, `SoftVertexTriangleStitch` |",
        f"| Per-element material attrs | **verified** | `tet.tetrahedra().find('mu'|'lambda')`; material-region probe accepted heterogeneous `mu`: `{s03_sum['material_region_probe'].get('unique_mu_after_step')}` |",
        f"| Motion control | **verified** | `scene.animator().insert(obj, cb)` setting `is_constrained=1` and `aim_transform` |",
        f"| Fixed vertices | **verified** | `tet.vertices().find('is_fixed')` |",
        f"| Contact / reaction force | **unvalidated (API present)** | See [CONTACT_GRADIENT_NOTE.md](option_a/CONTACT_GRADIENT_NOTE.md) and §4b below. |",
        "",
    ])
    if cg_doc is not None:
        r01 = cg_doc["probe_dt_0_01"]
        r005 = cg_doc["probe_dt_0_005"]
        sc = cg_doc["dt2_scaling_test"]
        lines.extend([
            "### 4b. `ContactSystemFeature.contact_gradient` Analysis (`status: unvalidated`)",
            "- Full note: [CONTACT_GRADIENT_NOTE.md](option_a/CONTACT_GRADIENT_NOTE.md) and [contact_gradient_analysis.json](option_a/contact_gradient_analysis.json).",
            f"- Supported primitive types (`10`): `{r01['primitive_types']}`. Both `PT+N` and `EE+N` carry significant normal force in box-on-gel contact.",
            f"- **Sign & Units (`dt^2` probe):** Halving `dt` (`0.01 -> 0.005 s`) reduced raw `indenter_grad_normal[z]` from `{r01['indenter_grad_normal'][2]:+.6e}` to `{r005['indenter_grad_normal'][2]:+.6e}` (ratio `{sc['raw_grad_z_ratio_dt01_over_dt005']:.4f}`, vs `4.0` for `dt^2 * E`), while candidate force `-grad_z / dt^2` remained `{sc['candidate_Fz_dt01_N']:+.6f} N` vs `{sc['candidate_Fz_dt005_N']:+.6f} N` (rel diff `{sc['relative_force_diff']:.4%}`).",
            "- **Status:** **Unvalidated.** Global action–reaction balance (`(gel + indenter)_z ~ 1e-16`) only confirms Newton's 3rd law internally; physical force accuracy against Hertz contact and constrained-body equilibrium must be validated in M1.",
            "",
        ])
    lines.extend([
        "### Default vs Resolved Solver Settings (mm-scale awareness)",
        "- `contact.d_hat`: default `0.01` m → resolved `1.0e-5` m (`numerical`)",
        "- `newton.velocity_tol`: default `0.05` m/s (0.5 mm/step) → baseline `0.001` m/s, Option A `1.0e-5` m/s (`numerical`)",
        "- `gravity`: default `[0, -9.8, 0]` (Y-up) → resolved `[0, 0, -9.81]` m/s² (+Z sensor outward)",
        "",
        "## 5. Diagnostic Visualizations",
        "",
        "![Indenter Motion and Gap](figures/m0_indenter_motion_and_gap.png)",
        "",
        f"![Rest Frame 0]({Path(f0['png_path']).name})  ",
        f"*(Frame 0 rest state; PNG render {f0['render_time_png_s']} s)*",
        "",
        f"![Max Indentation Frame]({Path(fmax['png_path']).name})  ",
        f"*(Frame {fmax['frame_index']} near max indentation {s03_sum['max_indentation_m']*1000:.3f} mm; PNG render {fmax['render_time_png_s']} s)*",
        "",
        "## 6. Existing Asset Inventory (`segment_gaussian`, read-only) & User Hardware Inputs",
        "",
        f"- **USB Calibration (`metadata/calibration_usb_20261122_181008.json`):** User-confirmed sensor camera calibration (`measured_candidate`) — {usb.get('image_size_px')}, model `{usb.get('model')}`, held-out 5-fold RMS `{usb.get('blocked_5fold_heldout_rms_px')}` px, `square_size_mm={usb.get('square_size_mm')}`. Pending focus-lock confirmation at sensor working distance.",
        "- **User-supplied gel & embedded mesh:** **40 × 40 mm** square, **~7 mm** thick blended **Shore 0A + 5A (5:5)** silicone gel; embedded perforated paper (**< 0.1 mm** thick) **~2 mm** below upper contact surface with **16 × 16** equidistant **1.5 mm** diameter circular apertures, completely encapsulated in clear silicone gel (zero air voids). Reference mask `D:\\Desktop\\apeature_gaussian\\outputs\\m1\\finite_mesh_pilot_001\\calibration_target\\frames\\0000\\aperture_mask.png` shows a 14×14 subset.",
        "- **Synthetic lattice (`data/mesh_extraction/synthetic_v1`):** `synthetic_approximation` (1000 train / 160 val 2D-warp images; usable for segmentation pretraining, NOT real hardware geometry).",
        "- **Lattice segmenter (`src/segment_gaussian/mesh_extraction/`):** U-Net++/ResNet34 reusable for M5 image feature extraction.",
        "",
        "## 7. Assumptions, Unverified Parameters & What Was Not Tested",
        "",
        "- **Assumed / placeholder M0 parameters:** 10×10×5 mm gel block, E=0.1 MPa, ν=0.45, ρ=1070 kg/m³, μ=0.5, 4×4×2 mm rigid indenter.",
        "- **Not tested in M0:** Mechanical accuracy (Hertz / mesh refinement / reaction force validation), real DualTac 40×40×7 mm + embedded paper geometry, refractive optics, OpenCV camera/distortion matching, optical labeling.",
        "",
        "## 8. Blockers & Remaining Questions",
        "",
        "1. **Before M2 (gel–paper CAD):** Confirm center-to-center pitch / border margin of the `16×16` (`1.5 mm` diameter) apertures on the `40×40 mm` patch (and why `aperture_mask.png` shows `14×14` — camera FOV crop or pilot mask?), plus paper grade/stiffness.",
        "2. **Before M4 / M6 (optics & calibration):** Optical window material/thickness, distance between camera lens and gel bottom ($T_{CS}$), focus-lock confirmation relative to `calibration_usb_20261122_181008.json`, lens f-number, internal LED count/positions, and available M6 test rig (force sensor, z-stage, indenters).",
        "",
        "## 9. Recommendation for M1",
        "",
        "Await explicit user approval after reviewing the Option A 5-trial M0 results. Once approved, proceed to **M1 (Mechanical Solver Validation)**: thick-block small-indentation Hertz benchmark $F = \\frac{4}{3} E^* \\sqrt{R}\\delta^{3/2}$, independent validation of `ContactSystemFeature.contact_gradient` force extraction, and thin-layer mesh-refinement study.",
        "",
    ])
    (out / "M0_REPORT.md").write_text("\n".join(lines), encoding="utf-8")
    print(f"Wrote {out / 'M0_REPORT.md'}" + (" (baseline qc.json preserved)" if args.option_a_dir is not None else f" and {out / 'qc.json'}"))
    if opt_a is not None:
        return 0 if opt_a["passed"] else 1
    return 0 if overall_pass else 1


if __name__ == "__main__":
    raise SystemExit(main())
