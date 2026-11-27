"""M1 orchestrator: runs s10 -> s11 -> s12 -> s13 -> s14 with full logs and QC."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path


def run_stage(name: str, cmd: list[str], log_dir: Path, cwd: Path) -> dict:
    log_path = log_dir / f"{name}.log"
    proc = subprocess.run(
        cmd,
        cwd=str(cwd),
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    log_text = f"CMD: {' '.join(cmd)}\nEXIT: {proc.returncode}\n\n--- STDOUT ---\n{proc.stdout}\n--- STDERR ---\n{proc.stderr}\n"
    log_path.write_text(log_text, encoding="utf-8")
    print(f"[{name}] exit={proc.returncode} (log: {log_path})")
    return {"returncode": proc.returncode, "log": str(log_path), "cmd": cmd}


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--runs", required=True, type=Path)
    args = parser.parse_args()

    twin_root = Path(__file__).resolve().parents[2]
    workspace = twin_root.parent
    sdir = twin_root / "scripts" / "m1"
    cdir = twin_root / "configs"
    out = args.out.resolve()
    runs = args.runs.resolve()
    log_dir = out / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    runs.mkdir(parents=True, exist_ok=True)
    py = Path(sys.executable).resolve()

    stage_status: dict[str, dict] = {}
    stage_status["s10_constitutive"] = run_stage(
        "s10_constitutive",
        [str(py), str(sdir / "s10_constitutive_check.py"), "--out", str(out / "s10_constitutive.json")],
        log_dir, workspace,
    )
    stage_status["s11_hertz"] = run_stage(
        "s11_hertz",
        [str(py), str(sdir / "s11_hertz_benchmark.py"), "--config", str(cdir / "m1_hertz.yaml"), "--runs-dir", str(runs / "hertz"), "--out", str(out / "s11_hertz.json")],
        log_dir, workspace,
    )
    stage_status["s12_force_validation"] = run_stage(
        "s12_force_validation",
        [str(py), str(sdir / "s12_contact_force_validation.py"), "--config", str(cdir / "m1_force_val.yaml"), "--hertz-json", str(out / "s11_hertz.json"), "--runs-dir", str(runs / "force_val"), "--out", str(out / "s12_force_validation.json")],
        log_dir, workspace,
    )
    stage_status["s13_thin_layer"] = run_stage(
        "s13_thin_layer",
        [str(py), str(sdir / "s13_thin_layer_benchmark.py"), "--config", str(cdir / "m1_thin_layer.yaml"), "--runs-dir", str(runs / "thin_layer"), "--out", str(out / "s13_thin_layer.json")],
        log_dir, workspace,
    )
    (out / "stage_status.json").write_text(json.dumps(stage_status, indent=2), encoding="utf-8")

    stage_status["s14_report"] = run_stage(
        "s14_report",
        [str(py), str(sdir / "s14_m1_report.py"), "--out-dir", str(out), "--runs-dir", str(runs)],
        log_dir, workspace,
    )
    (out / "stage_status.json").write_text(json.dumps(stage_status, indent=2), encoding="utf-8")
    return 0 if all(v["returncode"] == 0 for v in stage_status.values()) else 1


if __name__ == "__main__":
    raise SystemExit(main())
