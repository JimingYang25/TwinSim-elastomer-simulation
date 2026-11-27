"""M2 orchestrator: runs s200 -> s201 -> s202 -> s203 -> s204 -> s205 -> s206 with full logs and resumability."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path


def run_stage(name: str, cmd: list[str], log_dir: Path, cwd: Path, allow_fail: bool = False) -> dict:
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
    print(f"[{name}] exit={proc.returncode} (log: {log_path})", flush=True)
    return {"returncode": proc.returncode, "log": str(log_path), "cmd": cmd, "allow_fail": allow_fail}


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--runs", required=True, type=Path)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    twin_root = Path(__file__).resolve().parents[2]
    workspace = twin_root.parent
    sdir = twin_root / "scripts" / "m2"
    cfg_path = twin_root / "configs" / "m2_gel_film.yaml"
    out = args.out.resolve()
    runs = args.runs.resolve()
    log_dir = out / "logs"
    fig_dir = out / "figures"
    log_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)
    runs.mkdir(parents=True, exist_ok=True)
    py = Path(sys.executable).resolve()

    stage_status: dict[str, dict] = {}
    stage_status["s200_constitutive"] = run_stage(
        "s200_constitutive",
        [str(py), str(sdir / "s200_constitutive_regression.py"), "--config", str(cfg_path), "--out", str(out / "s200_constitutive_regression.json")],
        log_dir, workspace,
    )
    stage_status["s201_tensile_bar"] = run_stage(
        "s201_tensile_bar",
        [str(py), str(sdir / "s201_tensile_bar.py"), "--config", str(cfg_path), "--out", str(out / "s201_tensile_bar.json")],
        log_dir, workspace,
    )
    stage_status["s202_film_coupon"] = run_stage(
        "s202_film_coupon",
        [str(py), str(sdir / "s202_film_membrane_coupon.py"), "--config", str(cfg_path), "--out", str(out / "s202_film_membrane_coupon.json")],
        log_dir, workspace,
    )
    stage_status["s203_mesh_build"] = run_stage(
        "s203_mesh_build",
        [str(py), str(sdir / "s203_mesh_build.py"), "--config", str(cfg_path), "--runs-dir", str(runs), "--out", str(out / "s203_mesh.json"), "--fig-dir", str(fig_dir)],
        log_dir, workspace,
    )
    s204_cmd = [str(py), str(sdir / "s204_trajectories.py"), "--config", str(cfg_path), "--runs-dir", str(runs), "--out", str(out / "s204_trajectories.json"), "--mode", "all"]
    if args.force:
        s204_cmd.append("--force")
    stage_status["s204_trajectories"] = run_stage("s204_trajectories", s204_cmd, log_dir, workspace)

    stage_status["s205_shell_crosscheck"] = run_stage(
        "s205_shell_crosscheck",
        [str(py), str(sdir / "s205_shell_crosscheck.py"), "--config", str(cfg_path), "--runs-dir", str(runs), "--out", str(out / "s205_shell_crosscheck.json")],
        log_dir, workspace, allow_fail=True,
    )
    stage_status["s206_m2_report"] = run_stage(
        "s206_m2_report",
        [str(py), str(sdir / "s206_m2_report.py"), "--config", str(cfg_path), "--out-dir", str(out), "--runs-dir", str(runs)],
        log_dir, workspace,
    )
    (out / "stage_status.json").write_text(json.dumps(stage_status, indent=2), encoding="utf-8")

    ok = all(v["returncode"] == 0 or v["allow_fail"] for v in stage_status.values())
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
