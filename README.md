# DualTac Digital Twin

Physically consistent single-camera visual–tactile simulation and dataset pipeline built on `pyuipc` / `libuipc` and headless Blender Cycles.

## Scope

- **Purpose:** Generate physically consistent synthetic datasets for training models deployed on the real DualTac sensor, and support sensor design exploration.
- **Specification:** See [docs/SPEC_v1.md](docs/SPEC_v1.md).
- **Current milestone:** M0 (Environment & API Verification).

## Layout

```text
dualtac_twin/
  configs/          # Scene and simulation YAML configs with parameter status tags
  docs/             # Specification (SPEC_v1.md)
  reports/          # Milestone reports, logs, figures, QC reports
  runs/             # Simulation outputs and geometry caches (gitignored)
  scripts/          # Milestone execution scripts (m0/, ...)
  .tools/           # Portable Blender installation if downloaded (gitignored)
  .venv/            # Python 3.12 virtual environment (gitignored)
```

## Quickstart (M0)

PowerShell:
```powershell
.\.venv\Scripts\python.exe scripts\m0\run_m0.py --blender <path-to-blender.exe> --out reports\m0 --runs runs
```

Bash / WSL2:
```bash
./.venv/bin/python scripts/m0/run_m0.py --blender <path-to-blender> --out reports/m0 --runs runs
```
