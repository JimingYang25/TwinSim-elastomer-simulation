# DualTac Digital Twin — M3 Oracle Geometric Observability Report

**Overall Status:** PASS  
**Conditional Scope:** `coupled_gel_elastomeric_polymer_film_oracle_observability` (reconstructs dense surface indentation `delta` and 3D displacement `u` from coupled M2 `medium` gel–film aperture features under ideal pinhole projection; optical refraction & distortion deferred to M4)  
**Calibration Status:** `uncalibrated`  

## 1. Exact Reproduction Commands

**PowerShell (Windows native, tested):**
```powershell
dualtac_twin\.venv\Scripts\python.exe dualtac_twin\scripts\m3\run_m3.py --config dualtac_twin\configs\m3_soft_film.yaml --out dualtac_twin\reports\m3_soft_film --runs dualtac_twin\runs\m3_soft_film
```

**Bash / WSL2:**
```bash
./dualtac_twin/.venv/bin/python dualtac_twin/scripts/m3/run_m3.py --config dualtac_twin/configs/m3_soft_film.yaml --out dualtac_twin/reports/m3_soft_film --runs dualtac_twin/runs/m3_soft_film
```

## 2. Environment & Dataset Summary

- **Python / Solver:** `3.12.10`, `pyuipc == 0.0.29`, `numpy == 2.5.5`, GPU `NVIDIA GeForce RTX 5090 Laptop GPU, 616.92, 24463 MiB`, git `unavailable`.
- **Trajectories:** `9` training trajectories (`100` active frames) and `6` strictly disjoint held-out test geometries (`70` active frames; `2` press, `2` slide `1.5 mm`, `2` twist `±10 deg`).
- **Physical substrate:** M2 `medium` mesh (`92,411` verts, `497,520` tets, `15 MPa / nu=0.45 / 0.08 mm` polymer film at `z = -2.0 mm`, `16×16×1.5 mm` holes at `2.1 mm` pitch, potted lower sides, rigid acrylic bottom).

### 2.1 M2.5 Soft-Film Mechanics & Mesh Convergence Check (`s310`)

- **SNH Constitutive Verification (`E=15.0 MPa, nu=0.45`):** `E_eff = 15.0000 MPa` (`rel_err = 7.451e-15`), `nu_eff = 0.450000` (`abs_err = 1.060e-14`), `PK1_err = 7.734e-14`.

| Case (`C1_centre_press`) | Mesh | `E_film` | Hold Force Z (N) | Film `max |dz|` (mm) | Film `max |dxy|` (mm) | `max |dA_3D/A0|` | `min_tet_J` | Foldovers |
|---|---|---|---:|---:|---:|---:|---:|---:|
| `C1_soft_5MPa_med` | medium | 5 MPa | 0.608 | 0.449 | 0.0964 | 14.24% | 0.841 | 0 |
| `C1_soft_15MPa_med` | medium | 15 MPa | 0.668 | 0.452 | 0.0602 | 10.39% | 0.832 | 0 |
| `C1_soft_30MPa_med` | medium | 30 MPa | 0.710 | 0.450 | 0.0397 | 7.56% | 0.825 | 0 |
| `C1_soft_15MPa_fine` | fine | 15 MPa | 0.636 | 0.459 | 0.0590 | 10.71% | 0.837 | 0 |

- **`15 MPa` Mesh Convergence (`medium` vs `fine`):** Force diff = `5.009%` (`CONDITIONAL vs <=5.0%`), `delta`-grid NRMSE = `0.147%` (`PASS`), hole-disp RMS rel = `0.353%`, `|dA/A0|` diff = `0.324 pp` (kinematics PASS; force calibration deferred to M6).

## 3. Pre-Declared Acceptance Criteria (Pass / Fail Table)

| Check | Threshold | Actual | Result |
|---|---|---|---|
| Lagrangian 33x33 grid rest barycentric accuracy | <= 1.0e-12 m | 3.469e-18 m | **PASS** |
| M3 trajectory solver health (all 15 runs) | 0 failed/NaN/strict, J>0, poly_gap>0 | all_healthy=True | **PASS** |
| Max indenter tracking lag (all 15 runs) | <= 1.0e-05 m | 2.983e-08 m | **PASS** |
| Top-surface foldovers across all M3 saved frames | <= 0 | 0 | **PASS** |
| Gel-film hole dilation max |dA_3D/A0| (all 15 runs) | <= 20.0% | 12.565% | **PASS** |
| Zero out-of-FOV projected aperture samples (primary 30 mm) | <= 0 | 0 | **PASS** |
| Delta 3D C+S Median Full-Grid NRMSE | <= 0.08 | 0.0179 | **PASS** |
| Delta 3D C+S Median Deformed-Region NRMSE | <= 0.15 | 0.0744 | **PASS** |
| Delta 3D C+S P90 Full-Grid NRMSE | <= 0.15 | 0.0276 | **PASS** |
| Delta 2D C+S Median Full-Grid NRMSE | <= 0.12 | 0.0182 | **PASS** |
| Delta 2D C+S Median Deformed-Region NRMSE | <= 0.22 | 0.0750 | **PASS** |
| Delta 2D C+S P90 Full-Grid NRMSE | <= 0.2 | 0.0292 | **PASS** |
| 3D Disp u (3D C+S) Median Full-Grid Vec NRMSE | <= 0.1 | 0.0249 | **PASS** |
| 3D Disp u (3D C+S) Median Deformed-Region Vec NRMSE | <= 0.2 | 0.1082 | **PASS** |
| 3D Disp u (2D C+S) Median Full-Grid Vec NRMSE | <= 0.15 | 0.0317 | **PASS** |
| 3D Disp u (2D C+S) Median Deformed-Region Vec NRMSE | <= 0.28 | 0.1297 | **PASS** |
| Regime Delta 2D C+S Def Med NRMSE (press) | <= 0.25 | 0.1008 | **PASS** |
| Regime Delta 2D C+S Def Med NRMSE (slide) | <= 0.25 | 0.0644 | **PASS** |
| Regime Delta 2D C+S Def Med NRMSE (twist) | <= 0.25 | 0.0814 | **PASS** |

## 4. Dense Indentation `delta` & 3D Displacement `u` Observability (Held-Out Geometries)

| Model & Feature Set | delta Full Med | delta Full P90 | delta Def Med | u_3D Full Med | u_3D Def Med | u_xy Def RMSE (mm) | u_z Def NRMSE |
|---|---|---|---|---|---|---|---|
| `TPS::3D_center_dz` | 0.0466 | 0.0645 | 0.2233 | - | - | - | - |
| `TPS::2D_area_perspective` | 0.1317 | 0.1610 | 0.5502 | - | - | - | - |
| `GlobalRidge::3D_center` | 0.0726 | 0.0975 | 0.3051 | - | - | - | - |
| `GlobalRidge::3D_center_plus_shape` | 0.0674 | 0.0871 | 0.2894 | - | - | - | - |
| `GlobalRidge::2D_center` | 0.0710 | 0.1074 | 0.2964 | - | - | - | - |
| `GlobalRidge::2D_center_plus_shape` | 0.0690 | 0.0962 | 0.2913 | - | - | - | - |
| `LocalPatchRidge::3D_center` | 0.0208 | 0.0346 | 0.0903 | 0.0297 | 0.1294 | 0.0318 | 0.1072 |
| `LocalPatchRidge::3D_center_plus_shape` | 0.0179 | 0.0276 | 0.0744 | 0.0249 | 0.1082 | 0.0326 | 0.0842 |
| `LocalPatchRidge::2D_center` | 0.0287 | 0.0413 | 0.1193 | 0.0424 | 0.1802 | 0.0571 | 0.1449 |
| `LocalPatchRidge::2D_center_plus_shape` | 0.0182 | 0.0292 | 0.0750 | 0.0317 | 0.1297 | 0.0502 | 0.0957 |
| `LocalPatchRidge::3D_dual_face` | 0.0179 | 0.0272 | 0.0762 | 0.0245 | 0.1078 | 0.0304 | 0.0901 |

## 5. Regime Breakdown (`LocalPatchRidge` on Held-Out Test Shapes)

| Regime / Phase | delta 3D C+S Def Med | delta 2D C+S Def Med | u_3D 3D C+S Def Med | u_3D 2D C+S Def Med | u_xy Def RMSE 2D (mm) | u_xy/max_uxy 2D |
|---|---|---|---|---|---|---|
| `press` | 0.0959 | 0.1008 | 0.1026 | 0.1285 | 0.0365 | 1.4685 |
| `slide` | 0.0654 | 0.0644 | 0.1219 | 0.1774 | 0.0874 | 0.2354 |
| `slide_motion` | 0.0605 | 0.0620 | 0.1240 | 0.1891 | 0.1191 | 0.1797 |
| `twist` | 0.0813 | 0.0814 | 0.1059 | 0.1170 | 0.0504 | 0.3366 |
| `twist_motion` | 0.0778 | 0.0761 | 0.1098 | 0.1299 | 0.0739 | 0.2544 |

## 6. M1.5 Virtual Markers vs M3 Actual Coupled Gel–Film (`LocalPatchRidge 2D C+S`)

| Stage & Physical Substrate | Full-Grid Med NRMSE | Deformed-Region Med NRMSE | Full-Grid P90 NRMSE | 0.05px Noise Full / Def Med |
|---|---|---|---|---|
| M1.5 Gel-Only (24% dilation) | 0.0171 | 0.0708 | 0.0373 | 0.0217 / 0.0720 |
| M1.5 Option A Rigid A1 | 0.0175 | 0.0666 | 0.0312 | 0.0786 / 0.1105 |
| M1.5 Option A Pure-Persp A2 | 0.0341 | 0.1376 | 0.1119 | 0.0799 / 0.1518 |
| M3 Stiff PET (`2.0 GPa`, `1.16%` max dilation) | 0.0290 | 0.1164 | 0.0394 | 2.1129 / 2.5507 |
| **M3 Actual Gel–Film (`15 MPa`, `12.57%` max dilation)** | **0.0182** | **0.0750** | **0.0292** | **0.0876 / 0.1200** |

## 7. Failure Cases, Noise & Stand-off Sensitivity

| Rank | Trajectory (Regime / Step) | GT Peak (mm) | 2D C+S Def NRMSE | 3D C+S Def NRMSE | Peak Amp Err (mm) |
|---|---|---|---|---|---|
| 1 | `m3_test_03_twin_spheres_slide_diag` (slide, step 11) | 0.225 | 0.2049 | 0.1743 | 0.055 |
| 2 | `m3_test_01_ellipsoid_press` (press, step 11) | 0.221 | 0.1788 | 0.1543 | 0.078 |
| 3 | `m3_test_02_wedge_press` (press, step 11) | 0.152 | 0.1777 | 0.1547 | 0.022 |

- **Noise sweep (`2D C+S` `delta` Full / Def Med NRMSE):** `0.00px: 0.0182/0.0750`, `0.02px: 0.0385/0.0837`, `0.05px: 0.0876/0.1200`, `0.10px: 0.1765/0.1988`, `0.25px: 0.5038/0.5235`
- **Stand-off `T_CS` sweep (`2D C+S` `delta` Def Med, out-of-FOV):** `20mm: 0.0774 (oof=192)`, `30mm: 0.0750 (oof=0)`, `40mm: 0.0748 (oof=0)`

## 8. Diagnostic Figures

![Coupled Film Aperture Motion](figures/m3_fig1_film_aperture_motion.png)
![GT vs Reconstructed Delta Maps](figures/m3_fig2_delta_gt_vs_recon.png)
![3D Surface Displacement](figures/m3_fig3_3d_disp_ux_uy_uz.png)
![Baselines, Regimes, and M1.5 Comparison](figures/m3_fig4_regime_and_baseline_comparison.png)
![Failure Cases](figures/m3_fig5_failure_cases.png)
![Noise and Stand-off Diagnostics](figures/m3_fig6_noise_and_standoff.png)

## 9. Assumptions, Not Tested & Next Milestone (M4)

- **Assumptions & Limitations:** Uncalibrated moduli (`0.1 MPa, nu=0.45` gel, `15 MPa, nu=0.45` film, `mu=0.5`), ideal pinhole projection (`T_CS = 30 mm`), and oracle noise-free/Gaussian aperture boundary localization.
- **Not Tested:** Optical refraction through gel/PMMA (`n ≈ 1.49`), radial distortion, LED lighting/shadows, and aperture edge segmentation from RGB images (**M4–M5**).
- **Recommendation:** All gating checks passed — ready for user review to authorize **M4 — Camera & Refractive Optics** (please supply `.STEP`/`.STL` exports of `Bottom_v3` and `Sensor_Shell_v3_modified` before M4).
