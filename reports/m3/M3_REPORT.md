# DualTac Digital Twin — M3 Oracle Geometric Observability Report

**Overall Status:** PASS  
**Conditional Scope:** `coupled_gel_perforated_polymer_film_oracle_observability` (reconstructs dense surface indentation `delta` and 3D displacement `u` from coupled M2 `medium` gel–film aperture features under ideal pinhole projection; optical refraction & distortion deferred to M4)  
**Calibration Status:** `uncalibrated`  

## 1. Exact Reproduction Commands

**PowerShell (Windows native, tested):**
```powershell
dualtac_twin\.venv\Scripts\python.exe dualtac_twin\scripts\m3\run_m3.py --out dualtac_twin\reports\m3 --runs dualtac_twin\runs\m3
```

**Bash / WSL2:**
```bash
./dualtac_twin/.venv/bin/python dualtac_twin/scripts/m3/run_m3.py --out dualtac_twin/reports/m3 --runs dualtac_twin/runs/m3
```

## 2. Environment & Dataset Summary

- **Python / Solver:** `3.12.10`, `pyuipc == 0.0.29`, `numpy == 2.5.5`, GPU `NVIDIA GeForce RTX 5090 Laptop GPU, 616.92, 24463 MiB`, git `unavailable`.
- **Trajectories:** `9` training trajectories (`100` active frames) and `6` strictly disjoint held-out test geometries (`70` active frames; `2` press, `2` slide `1.5 mm`, `2` twist `±10 deg`).
- **Physical substrate:** M2 `medium` mesh (`92,411` verts, `497,520` tets, `2.0 GPa / 0.08 mm` polymer film at `z = -2.0 mm`, `16×16×1.5 mm` holes at `2.1 mm` pitch, potted lower sides, rigid acrylic bottom).

## 3. Pre-Declared Acceptance Criteria (Pass / Fail Table)

| Check | Threshold | Actual | Result |
|---|---|---|---|
| Lagrangian 33x33 grid rest barycentric accuracy | <= 1.0e-12 m | 3.469e-18 m | **PASS** |
| M3 trajectory solver health (all 15 runs) | 0 failed/NaN/strict, J>0, poly_gap>0 | all_healthy=True | **PASS** |
| Max indenter tracking lag (all 15 runs) | <= 1.0e-05 m | 4.527e-08 m | **PASS** |
| Top-surface foldovers across all M3 saved frames | <= 0 | 0 | **PASS** |
| Gel-film hole dilation max |dA_3D/A0| (all 15 runs) | <= 3.0% | 1.157% | **PASS** |
| Zero out-of-FOV projected aperture samples (primary 30 mm) | <= 0 | 0 | **PASS** |
| Delta 3D C+S Median Full-Grid NRMSE | <= 0.08 | 0.0221 | **PASS** |
| Delta 3D C+S Median Deformed-Region NRMSE | <= 0.15 | 0.0865 | **PASS** |
| Delta 3D C+S P90 Full-Grid NRMSE | <= 0.15 | 0.0312 | **PASS** |
| Delta 2D C+S Median Full-Grid NRMSE | <= 0.12 | 0.0290 | **PASS** |
| Delta 2D C+S Median Deformed-Region NRMSE | <= 0.22 | 0.1164 | **PASS** |
| Delta 2D C+S P90 Full-Grid NRMSE | <= 0.2 | 0.0394 | **PASS** |
| 3D Disp u (3D C+S) Median Full-Grid Vec NRMSE | <= 0.1 | 0.0353 | **PASS** |
| 3D Disp u (3D C+S) Median Deformed-Region Vec NRMSE | <= 0.2 | 0.1418 | **PASS** |
| 3D Disp u (2D C+S) Median Full-Grid Vec NRMSE | <= 0.15 | 0.0494 | **PASS** |
| 3D Disp u (2D C+S) Median Deformed-Region Vec NRMSE | <= 0.28 | 0.2381 | **PASS** |
| Regime Delta 2D C+S Def Med NRMSE (press) | <= 0.25 | 0.1332 | **PASS** |
| Regime Delta 2D C+S Def Med NRMSE (slide) | <= 0.25 | 0.1164 | **PASS** |
| Regime Delta 2D C+S Def Med NRMSE (twist) | <= 0.25 | 0.1044 | **PASS** |

## 4. Dense Indentation `delta` & 3D Displacement `u` Observability (Held-Out Geometries)

| Model & Feature Set | delta Full Med | delta Full P90 | delta Def Med | u_3D Full Med | u_3D Def Med | u_xy Def RMSE (mm) | u_z Def NRMSE |
|---|---|---|---|---|---|---|---|
| `TPS::3D_center_dz` | 0.0654 | 0.0821 | 0.2997 | - | - | - | - |
| `TPS::2D_area_perspective` | 0.0722 | 0.0932 | 0.2996 | - | - | - | - |
| `GlobalRidge::3D_center` | 0.0723 | 0.0893 | 0.3144 | - | - | - | - |
| `GlobalRidge::3D_center_plus_shape` | 0.0659 | 0.0835 | 0.2941 | - | - | - | - |
| `GlobalRidge::2D_center` | 0.0719 | 0.0829 | 0.2957 | - | - | - | - |
| `GlobalRidge::2D_center_plus_shape` | 0.0746 | 0.0847 | 0.2998 | - | - | - | - |
| `LocalPatchRidge::3D_center` | 0.0322 | 0.0485 | 0.1276 | 0.0626 | 0.2870 | 0.0407 | 0.2239 |
| `LocalPatchRidge::3D_center_plus_shape` | 0.0221 | 0.0312 | 0.0865 | 0.0353 | 0.1418 | 0.0555 | 0.1056 |
| `LocalPatchRidge::2D_center` | 0.0482 | 0.0755 | 0.1793 | 0.0750 | 0.2952 | 0.0475 | 0.2487 |
| `LocalPatchRidge::2D_center_plus_shape` | 0.0290 | 0.0394 | 0.1164 | 0.0494 | 0.2381 | 0.0562 | 0.1708 |
| `LocalPatchRidge::3D_dual_face` | 0.0200 | 0.0304 | 0.0827 | 0.0332 | 0.1387 | 0.0561 | 0.1005 |

## 5. Regime Breakdown (`LocalPatchRidge` on Held-Out Test Shapes)

| Regime / Phase | delta 3D C+S Def Med | delta 2D C+S Def Med | u_3D 3D C+S Def Med | u_3D 2D C+S Def Med | u_xy Def RMSE 2D (mm) | u_xy/max_uxy 2D |
|---|---|---|---|---|---|---|
| `press` | 0.1050 | 0.1332 | 0.1337 | 0.1822 | 0.0324 | 0.6305 |
| `slide` | 0.0813 | 0.1164 | 0.1781 | 0.3538 | 0.2319 | 0.5345 |
| `slide_motion` | 0.0800 | 0.1082 | 0.2234 | 0.5711 | 0.4050 | 0.4784 |
| `twist` | 0.0887 | 0.1044 | 0.1410 | 0.2231 | 0.0706 | 0.4739 |
| `twist_motion` | 0.0843 | 0.1022 | 0.1467 | 0.2401 | 0.1443 | 0.4348 |

## 6. M1.5 Virtual Markers vs M3 Actual Coupled Gel–Film (`LocalPatchRidge 2D C+S`)

| Stage & Physical Substrate | Full-Grid Med NRMSE | Deformed-Region Med NRMSE | Full-Grid P90 NRMSE | 0.05px Noise Full / Def Med |
|---|---|---|---|---|
| M1.5 Gel-Only (24% dilation) | 0.0171 | 0.0708 | 0.0373 | 0.0217 / 0.0720 |
| M1.5 Option A Rigid A1 | 0.0175 | 0.0666 | 0.0312 | 0.0786 / 0.1105 |
| M1.5 Option A Pure-Persp A2 | 0.0341 | 0.1376 | 0.1119 | 0.0799 / 0.1518 |
| **M3 Actual Gel–Film (`1.16%` max dilation)** | **0.0290** | **0.1164** | **0.0394** | **2.1129 / 2.5507** |

## 7. Failure Cases, Noise & Stand-off Sensitivity

| Rank | Trajectory (Regime / Step) | GT Peak (mm) | 2D C+S Def NRMSE | 3D C+S Def NRMSE | Peak Amp Err (mm) |
|---|---|---|---|---|---|
| 1 | `m3_test_03_twin_spheres_slide_diag` (slide, step 11) | 0.226 | 0.2566 | 0.2182 | 0.059 |
| 2 | `m3_test_02_wedge_press` (press, step 11) | 0.153 | 0.2506 | 0.1877 | 0.047 |
| 3 | `m3_test_04_ellipsoid_slide_x` (slide, step 11) | 0.261 | 0.2477 | 0.1739 | 0.117 |

- **Noise sweep (`2D C+S` `delta` Full / Def Med NRMSE):** `0.00px: 0.0290/0.1164`, `0.02px: 0.8322/0.9396`, `0.05px: 2.1129/2.5507`, `0.10px: 4.5125/5.0764`, `0.25px: 14.7961/15.8709`
- **Stand-off `T_CS` sweep (`2D C+S` `delta` Def Med, out-of-FOV):** `20mm: 0.1207 (oof=192)`, `30mm: 0.1164 (oof=0)`, `40mm: 0.1139 (oof=0)`

## 8. Diagnostic Figures

![Coupled Film Aperture Motion](figures/m3_fig1_film_aperture_motion.png)
![GT vs Reconstructed Delta Maps](figures/m3_fig2_delta_gt_vs_recon.png)
![3D Surface Displacement](figures/m3_fig3_3d_disp_ux_uy_uz.png)
![Baselines, Regimes, and M1.5 Comparison](figures/m3_fig4_regime_and_baseline_comparison.png)
![Failure Cases](figures/m3_fig5_failure_cases.png)
![Noise and Stand-off Diagnostics](figures/m3_fig6_noise_and_standoff.png)

## 9. Assumptions, Not Tested & Next Milestone (M4)

- **Assumptions & Limitations:** Uncalibrated moduli (`0.1 MPa` gel, `2.0 GPa` film, `mu=0.5`), ideal pinhole projection (`T_CS = 30 mm`), and oracle noise-free/Gaussian aperture boundary localization.
- **Not Tested:** Optical refraction through gel/PMMA (`n ≈ 1.49`), radial distortion, LED lighting/shadows, and aperture edge segmentation from RGB images (**M4–M5**).
- **Recommendation:** All gating checks passed — ready for user review to authorize **M4 — Camera & Refractive Optics** (please supply `.STEP`/`.STL` exports of `Bottom_v3` and `Sensor_Shell_v3_modified` before M4).
