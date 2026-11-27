"""Stage s04 (Option A): 5-trial physics reproducibility & solver diagnostics."""

from __future__ import annotations

import argparse
import csv
import itertools
import json
import re
import subprocess
from pathlib import Path

import matplotlib  # type: ignore
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # type: ignore
import numpy as np


FRAME_BEGIN_RE = re.compile(r">>> Begin Frame:\s*(\d+)")
FRAME_END_RE = re.compile(r"<<< End Frame:\s*(\d+)")
ACTIVE_SET_RE = re.compile(r"SimplexTrajectoryFilter PTs:\s*(\d+),\s*EEs:\s*(\d+),\s*PEs:\s*(\d+),\s*PPs:\s*(\d+)")
RESIDUAL_RE = re.compile(r"MaxTranslationChecker>\s*Residual/AbsTol:\s*([0-9eE.+-]+)/([0-9eE.+-]+)")


def parse_trial_log(log_text: str) -> dict[int, dict]:
    """Extract per-frame final contact active set and Newton residual for the main simulation."""
    # Skip the 1-frame material_region_probe that runs before the main 140-step scene.
    marker = "Scene diagonal: 0.015869"
    idx = log_text.find(marker)
    main_text = log_text[idx:] if idx >= 0 else log_text

    frames: dict[int, dict] = {}
    cur_frame: int | None = None
    last_active: tuple[int, int, int, int] | None = None
    last_res: tuple[float, float] | None = None

    for line in main_text.splitlines():
        mb = FRAME_BEGIN_RE.search(line)
        if mb:
            cur_frame = int(mb.group(1))
            last_active = None
            last_res = None
            continue
        if cur_frame is None:
            continue
        ma = ACTIVE_SET_RE.search(line)
        if ma:
            last_active = tuple(int(ma.group(i)) for i in range(1, 5))  # type: ignore[assignment]
        mr = RESIDUAL_RE.search(line)
        if mr:
            last_res = (float(mr.group(1)), float(mr.group(2)))
        me = FRAME_END_RE.search(line)
        if me and int(me.group(1)) == cur_frame:
            frames[cur_frame] = {
                "active_set": list(last_active) if last_active is not None else None,
                "final_residual": last_res[0] if last_res is not None else None,
                "abs_tol": last_res[1] if last_res is not None else None,
            }
            cur_frame = None
    return frames


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--python", required=True, type=Path)
    parser.add_argument("--s03-script", required=True, type=Path)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--runs-dir", required=True, type=Path)
    parser.add_argument("--out-dir", required=True, type=Path)
    parser.add_argument("--trials", type=int, default=5)
    parser.add_argument("--max-diff-threshold", type=float, default=1.0e-7)
    args = parser.parse_args()

    out_dir = args.out_dir.resolve()
    log_dir = out_dir / "logs"
    fig_dir = out_dir.parent / "figures"
    log_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)
    args.runs_dir.mkdir(parents=True, exist_ok=True)

    trial_records: list[dict] = []
    trial_data: list[dict] = []

    for i in range(1, args.trials + 1):
        tag = f"trial_{i}"
        rdir = (args.runs_dir / tag).resolve()
        cmd = [
            str(args.python),
            str(args.s03_script),
            "--config",
            str(args.config),
            "--out-dir",
            str(rdir),
            "--run-id",
            f"m0_option_a_{tag}",
        ]
        proc = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace")
        log_text = f"CMD: {' '.join(cmd)}\nEXIT: {proc.returncode}\n\n--- STDOUT ---\n{proc.stdout}\n--- STDERR ---\n{proc.stderr}\n"
        log_path = log_dir / f"{tag}.log"
        log_path.write_text(log_text, encoding="utf-8")

        rec: dict = {"trial": i, "run_dir": str(rdir), "log": str(log_path), "returncode": proc.returncode}
        npz_path = rdir / "surface_frames.npz"
        csv_path = rdir / "transforms.csv"
        sum_path = rdir / "summary.json"

        if sum_path.exists() and npz_path.exists() and csv_path.exists():
            summary = json.loads(sum_path.read_text(encoding="utf-8"))
            npz = np.load(npz_path)
            rows = list(csv.DictReader(csv_path.open(encoding="utf-8")))
            parsed_log = parse_trial_log(proc.stdout)
            rec.update({
                "failed_steps": summary["failed_steps"],
                "nan_steps": summary["nan_steps"],
                "hit_newton_limit_steps": summary.get("hit_newton_limit_steps", 0),
                "hit_line_search_limit_steps": summary.get("hit_line_search_limit_steps", 0),
                "engine_error_steps": summary.get("engine_error_steps", 0),
                "min_gap_overall_m": summary["min_gap_overall_m"],
                "max_indentation_m": summary["max_indentation_m"],
                "max_abs_dz_tracking_err_m": summary.get("max_abs_dz_tracking_err_m"),
                "actual_dz_frame70_m": float(rows[70]["actual_dz_m"]),
                "cmd_dz_frame70_m": float(rows[70]["cmd_dz_m"]),
                "actual_dz_frame140_m": float(rows[140]["actual_dz_m"]),
                "cmd_dz_frame140_m": float(rows[140]["cmd_dz_m"]),
                "max_newton_iters": summary.get("max_newton_iters"),
                "mean_newton_iters": summary.get("mean_newton_iters"),
                "total_newton_iters": summary.get("total_newton_iters"),
                "max_linear_iters": summary.get("max_linear_iters"),
                "mean_linear_iters": summary.get("mean_linear_iters"),
                "total_linear_iters": summary.get("total_linear_iters"),
                "mean_step_wall_time_s": summary["mean_step_wall_time_s"],
                "total_physics_wall_time_s": summary["total_physics_wall_time_s"],
                "solver_settings_applied": summary.get("solver_settings_applied"),
            })
            trial_data.append({
                "trial": i,
                "surf": npz["frame_positions"].astype(np.float64),
                "ind": npz["indenter_frame_pos"].astype(np.float64),
                "rows": rows,
                "log_frames": parsed_log,
            })
        trial_records.append(rec)
        print(f"[{tag}] exit={proc.returncode}, newton_total={rec.get('total_newton_iters')}, pcg_total={rec.get('total_linear_iters')}, wall={rec.get('total_physics_wall_time_s')}s")

    all_trials_ok = (
        len(trial_data) == args.trials
        and all(
            r["returncode"] == 0
            and r.get("failed_steps", 1) == 0
            and r.get("nan_steps", 1) == 0
            and r.get("engine_error_steps", 1) == 0
            and r.get("min_gap_overall_m", -1.0) > 0.0
            for r in trial_records
        )
    )

    if len(trial_data) < 2:
        payload = {"all_trials_ok": False, "passed": False, "trials": trial_records}
        (out_dir / "option_a_repro.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
        return 1

    n_frames = trial_data[0]["surf"].shape[0]
    per_frame_surf_max = np.zeros((n_frames,), dtype=np.float64)
    per_frame_surf_mean = np.zeros((n_frames,), dtype=np.float64)
    per_frame_ind_max = np.zeros((n_frames,), dtype=np.float64)

    pairwise: list[dict] = []
    all_bitwise = True
    overall_surf_max = 0.0
    overall_surf_mean_vals: list[float] = []
    overall_ind_max = 0.0

    for a, b in itertools.combinations(trial_data, 2):
        ds = np.abs(a["surf"] - b["surf"])
        di = np.abs(a["ind"] - b["ind"])
        bitwise = bool(np.array_equal(a["surf"], b["surf"]) and np.array_equal(a["ind"], b["ind"]))
        all_bitwise = all_bitwise and bitwise

        p_smax = ds.max(axis=(1, 2))
        p_smean = ds.mean(axis=(1, 2))
        p_imax = di.max(axis=(1, 2))

        per_frame_surf_max = np.maximum(per_frame_surf_max, p_smax)
        per_frame_surf_mean = np.maximum(per_frame_surf_mean, p_smean)
        per_frame_ind_max = np.maximum(per_frame_ind_max, p_imax)

        smax = float(p_smax.max())
        smean = float(ds.mean())
        imax = float(p_imax.max())
        overall_surf_max = max(overall_surf_max, smax)
        overall_surf_mean_vals.append(smean)
        overall_ind_max = max(overall_ind_max, imax)

        pairwise.append({
            "pair": [a["trial"], b["trial"]],
            "bitwise_identical": bitwise,
            "surface_max_abs_diff_m": smax,
            "surface_mean_abs_diff_m": smean,
            "indenter_max_abs_diff_m": imax,
            "worst_frame": int(np.argmax(p_smax)),
        })

    overall_surf_mean = float(np.mean(overall_surf_mean_vals))

    def frame_detail(fidx: int) -> dict:
        trials_f = []
        active_sets = set()
        newt_set = set()
        lin_set = set()
        for td in trial_data:
            row = td["rows"][fidx]
            lf = td["log_frames"].get(fidx, {})
            ni = int(row["newton_iters"]) if row["newton_iters"] != "" else None
            li = int(row["linear_iters"]) if row["linear_iters"] != "" else None
            aset = tuple(lf["active_set"]) if lf.get("active_set") is not None else None
            if aset is not None:
                active_sets.add(aset)
            if ni is not None:
                newt_set.add(ni)
            if li is not None:
                lin_set.add(li)
            trials_f.append({
                "trial": td["trial"],
                "newton_iters": ni,
                "linear_iters": li,
                "active_set_pt_ee_pe_pp": list(aset) if aset is not None else None,
                "final_residual_m": lf.get("final_residual"),
            })
        return {
            "frame": int(fidx),
            "sim_time_s": round(fidx * 0.01, 4),
            "max_pairwise_surface_diff_m": float(per_frame_surf_max[fidx]),
            "max_pairwise_surface_mean_diff_m": float(per_frame_surf_mean[fidx]),
            "max_pairwise_indenter_diff_m": float(per_frame_ind_max[fidx]),
            "active_set_differed": len(active_sets) > 1,
            "newton_iters_differed": len(newt_set) > 1,
            "linear_iters_differed": len(lin_set) > 1,
            "trials": trials_f,
        }

    top10_idx = np.argsort(per_frame_surf_max)[::-1][:10].tolist()
    top10_frames = [frame_detail(i) for i in top10_idx]

    liftoff_range = list(range(115, 129))
    liftoff_details = [frame_detail(i) for i in liftoff_range]
    exceed_frames = [int(i) for i in np.where(per_frame_surf_max > args.max_diff_threshold)[0].tolist()]

    # Discrepancy diagnosis summary
    inspect_set = exceed_frames if exceed_frames else [i for i in top10_idx if per_frame_surf_max[i] > 0.0]
    diag_counts = {
        "inspected_frame_count": len(inspect_set),
        "active_set_differed": 0,
        "newton_iters_differed": 0,
        "linear_iters_differed_only": 0,
        "fp_nondeterminism_same_iters_and_active_set": 0,
    }
    for fidx in inspect_set:
        fd = frame_detail(fidx)
        if fd["active_set_differed"]:
            diag_counts["active_set_differed"] += 1
        elif fd["newton_iters_differed"]:
            diag_counts["newton_iters_differed"] += 1
        elif fd["linear_iters_differed"]:
            diag_counts["linear_iters_differed_only"] += 1
        else:
            diag_counts["fp_nondeterminism_same_iters_and_active_set"] += 1

    repro_passed = (overall_surf_max <= args.max_diff_threshold) and (overall_ind_max <= args.max_diff_threshold)
    overall_passed = bool(all_trials_ok and repro_passed)

    # Diagnostic figure
    steps = np.arange(n_frames)
    fig, (ax1, ax2, ax3) = plt.subplots(3, 1, figsize=(9.5, 9.0), sharex=True)

    ax1.axvspan(115, 128, color="gold", alpha=0.18, label="Contact release / lift-off window (115-128)")
    ax1.semilogy(steps, np.maximum(per_frame_surf_max, 1e-16), label="Max pairwise surface |dx| (m)", linewidth=1.8)
    ax1.semilogy(steps, np.maximum(per_frame_surf_mean, 1e-16), label="Max pairwise mean surface |dx| (m)", linewidth=1.4, linestyle="--")
    ax1.axhline(args.max_diff_threshold, color="red", linestyle=":", linewidth=1.6, label=f"Threshold ({args.max_diff_threshold:.1e} m)")
    ax1.set_ylabel("Position diff (m)")
    ax1.set_title("M0 Option A (5 Fresh Trials): Repeatability, Solver Iterations & Indenter Tracking")
    ax1.grid(True, which="both", alpha=0.3)
    ax1.legend(loc="upper left", fontsize=8)

    for td in trial_data:
        newt = [int(r["newton_iters"]) if r["newton_iters"] != "" else 0 for r in td["rows"]]
        lin = [int(r["linear_iters"]) if r["linear_iters"] != "" else 0 for r in td["rows"]]
        ax2.plot(steps[1:], newt[1:], linewidth=1.0, alpha=0.8, label=f"Trial {td['trial']} Newton" if td["trial"] == 1 else None, color="tab:blue")
        ax2_r = ax2.twinx() if td["trial"] == 1 else ax2_r  # type: ignore[name-defined]
        ax2_r.plot(steps[1:], lin[1:], linewidth=0.9, alpha=0.65, linestyle="--", label="PCG iters (all trials)" if td["trial"] == 1 else None, color="tab:purple")
    ax2.set_ylabel("Newton iters / step", color="tab:blue")
    ax2_r.set_ylabel("PCG iters / step", color="tab:purple")
    ax2.grid(True, alpha=0.3)
    ax2.legend(loc="upper left", fontsize=8)
    ax2_r.legend(loc="upper right", fontsize=8)

    r0 = trial_data[0]["rows"]
    cmd_dz_um = np.array([float(r["cmd_dz_m"]) * 1e6 for r in r0])
    act_dz_um = np.array([float(r["actual_dz_m"]) * 1e6 for r in r0])
    err_dz_um = act_dz_um - cmd_dz_um
    ax3.plot(steps, cmd_dz_um, label="Commanded dz (um)", linewidth=1.8)
    ax3.plot(steps, act_dz_um, "--", label="Actual dz (um)", linewidth=1.6)
    ax3_r = ax3.twinx()
    ax3_r.plot(steps, err_dz_um, color="tab:red", linewidth=1.1, alpha=0.8, label="Tracking lag actual - cmd (um)")
    ax3.set_xlabel("Simulation step (dt = 0.01 s)")
    ax3.set_ylabel("Indenter dz (um)")
    ax3_r.set_ylabel("Tracking diff (um)", color="tab:red")
    ax3.grid(True, alpha=0.3)
    ax3.legend(loc="lower left", fontsize=8)
    ax3_r.legend(loc="lower right", fontsize=8)

    fig.tight_layout()
    fig_path = fig_dir / "m0_option_a_repro_diagnostics.png"
    fig.savefig(fig_path, dpi=150)
    plt.close(fig)

    payload = {
        "config": str(args.config),
        "trials_requested": args.trials,
        "all_trials_ok": all_trials_ok,
        "threshold_max_abs_diff_m": args.max_diff_threshold,
        "all_bitwise_identical": all_bitwise,
        "overall_surface_max_abs_diff_m": overall_surf_max,
        "overall_surface_mean_abs_diff_m": overall_surf_mean,
        "overall_indenter_max_abs_diff_m": overall_ind_max,
        "frames_exceeding_threshold": exceed_frames,
        "liftoff_window_115_128": {
            "max_surface_diff_m": float(per_frame_surf_max[115:129].max()),
            "mean_surface_diff_m": float(per_frame_surf_mean[115:129].mean()),
            "frames": liftoff_details,
        },
        "frame_70_max_press": frame_detail(70),
        "frame_140_end": frame_detail(140),
        "top_10_worst_frames": top10_frames,
        "discrepancy_diagnosis": diag_counts,
        "pairwise": pairwise,
        "trials": trial_records,
        "diagnostic_figure": str(fig_path),
        "passed": overall_passed,
    }
    (out_dir / "option_a_repro.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")

    qc_opt_a = {
        "milestone": "M0_Option_A",
        "calibration_status": "uncalibrated",
        "overall_passed": overall_passed,
        "trials": args.trials,
        "all_trials_ok": all_trials_ok,
        "repro_passed": repro_passed,
        "threshold_max_abs_diff_m": args.max_diff_threshold,
        "overall_surface_max_abs_diff_m": overall_surf_max,
        "overall_surface_mean_abs_diff_m": overall_surf_mean,
        "overall_indenter_max_abs_diff_m": overall_ind_max,
        "frames_exceeding_threshold": exceed_frames,
        "discrepancy_diagnosis": diag_counts,
    }
    (out_dir / "qc_option_a.json").write_text(json.dumps(qc_opt_a, indent=2), encoding="utf-8")

    print(json.dumps({
        "overall_passed": overall_passed,
        "overall_surface_max_abs_diff_m": overall_surf_max,
        "overall_surface_mean_abs_diff_m": overall_surf_mean,
        "overall_indenter_max_abs_diff_m": overall_ind_max,
        "exceed_count": len(exceed_frames),
        "discrepancy_diagnosis": diag_counts,
    }, indent=2))
    return 0 if overall_passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
