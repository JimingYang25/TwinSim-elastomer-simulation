"""M3 orchestrator: runs s301 -> s302 -> s303 with logs and resumability."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path


def run_stage(name: str, cmd: list[str], log_dir: Path, cwd: Path) -> dict:
    log_path = log_dir / f"{name}.log"
    proc = subprocess.run(cmd, cwd=str(cwd), capture_output=True, text=True, encoding="utf-8", errors="replace")
    log_text = f"CMD: {' '.join(cmd)}\nEXIT: {proc.returncode}\n\n--- STDOUT ---\n{proc.stdout}\n--- STDERR ---\n{proc.stderr}\n"
    log_path.write_text(log_text, encoding="utf-8")
    print(f"[{name}] exit={proc.returncode} (log: {log_path})", flush=True)
    return {"returncode": proc.returncode, "log": str(log_path), "cmd": cmd}


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=None, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--runs", required=True, type=Path)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    twin_root = Path(__file__).resolve().parents[2]
    workspace = twin_root.parent
    sdir = twin_root / "scripts" / "m3"
    cfg_path = args.config.resolve() if args.config is not None else (twin_root / "configs" / "m3_observability.yaml")
    out = args.out.resolve()
    runs = args.runs.resolve()
    log_dir = out / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    runs.mkdir(parents=True, exist_ok=True)
    py = Path(sys.executable).resolve()

    stage_status: dict[str, dict] = {}
    s301_cmd = [str(py), str(sdir / "s301_generate_trajectories.py"), "--config", str(cfg_path), "--runs-dir", str(runs), "--out", str(out / "s301_trajectories.json")]
    if args.force:
        s301_cmd.append("--force")
    stage_status["s301_trajectories"] = run_stage("s301_trajectories", s301_cmd, log_dir, workspace)

    stage_status["s302_observability"] = run_stage(
        "s302_observability",
        [str(py), str(sdir / "s302_observability_eval.py"), "--config", str(cfg_path), "--s301-json", str(out / "s301_trajectories.json"), "--runs-dir", str(runs), "--out", str(out / "s302_observability.json")],
        log_dir, workspace,
    )
    stage_status["s303_m3_report"] = run_stage(
        "s303_m3_report",
        [str(py), str(sdir / "s303_m3_report.py"), "--config", str(cfg_path), "--out-dir", str(out), "--runs-dir", str(runs)],
        log_dir, workspace,
    )
    (out / "stage_status.json").write_text(json.dumps(stage_status, indent=2), encoding="utf-8")
    return 0 if all(v["returncode"] == 0 for v in stage_status.values()) else 1


if __name__ == "__main__":
    raise SystemExit(main())
