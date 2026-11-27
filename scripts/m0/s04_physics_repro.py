"""Stage s04: Physics reproducibility check across two fresh subprocess runs."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

import numpy as np


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--python", required=True, type=Path)
    parser.add_argument("--s03-script", required=True, type=Path)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--run-a-dir", required=True, type=Path)
    parser.add_argument("--run-b-dir", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--max-diff-threshold", type=float, default=1.0e-7)
    args = parser.parse_args()

    for tag, rdir in [("run_a", args.run_a_dir), ("run_b", args.run_b_dir)]:
        cmd = [
            str(args.python),
            str(args.s03_script),
            "--config",
            str(args.config),
            "--out-dir",
            str(rdir),
            "--run-id",
            tag,
        ]
        proc = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace")
        if proc.returncode != 0:
            raise RuntimeError(f"{tag} failed (exit {proc.returncode}):\n{proc.stdout}\n{proc.stderr}")

    a = np.load(args.run_a_dir / "surface_frames.npz")
    b = np.load(args.run_b_dir / "surface_frames.npz")

    pos_a = a["frame_positions"].astype(np.float64)
    pos_b = b["frame_positions"].astype(np.float64)
    if pos_a.shape != pos_b.shape:
        raise ValueError(f"Shape mismatch: {pos_a.shape} vs {pos_b.shape}")

    diff = np.abs(pos_a - pos_b)
    max_abs = float(np.max(diff))
    mean_abs = float(np.mean(diff))
    bitwise_identical = bool(np.array_equal(pos_a, pos_b))

    ind_a = a["indenter_frame_pos"].astype(np.float64)
    ind_b = b["indenter_frame_pos"].astype(np.float64)
    ind_max_abs = float(np.max(np.abs(ind_a - ind_b)))

    passed = max_abs <= args.max_diff_threshold and ind_max_abs <= args.max_diff_threshold
    payload = {
        "run_a_npz": str(args.run_a_dir / "surface_frames.npz"),
        "run_b_npz": str(args.run_b_dir / "surface_frames.npz"),
        "shape": list(pos_a.shape),
        "bitwise_identical": bitwise_identical,
        "surface_max_abs_diff_m": max_abs,
        "surface_mean_abs_diff_m": mean_abs,
        "indenter_max_abs_diff_m": ind_max_abs,
        "threshold_max_abs_diff_m": args.max_diff_threshold,
        "passed": passed,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps(payload, indent=2))
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
