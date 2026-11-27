# DualTac Digital Twin — M2 Actual Gel–Film Structure Report

**Overall Status:** FAIL  
**Scope:** `coupled_gel_perforated_polymer_film_uncalibrated` (conforming 3D silicone gel + embedded perforated polymer film, rigid acrylic bottom, lower potted sides fixed, upper 2 mm sides free)  
**Calibration Status:** `uncalibrated`  

## 1. Exact Reproduction Commands

**PowerShell (Windows native, tested):**
```powershell
dualtac_twin\.venv\Scripts\python.exe dualtac_twin\scripts\m2\run_m2.py --out dualtac_twin\reports\m2 --runs dualtac_twin\runs\m2
```

**Bash / WSL2:**
```bash
./dualtac_twin/.venv/bin/python dualtac_twin/scripts/m2/run_m2.py --out dualtac_twin/reports/m2 --runs dualtac_twin/runs/m2
```

## 2. Environment, Dependency Versions & Recorded Physical Answers

- **Python:** `3.12.10` (`pyuipc == 0.0.29`, `numpy == 2.5.5`)
- **GPU / Driver:** `NVIDIA GeForce RTX 5090 Laptop GPU, 616.92, 24463 MiB`
- **Git commit:** `unavailable`
- **Config file:** `dualtac_twin/configs/m2_gel_film.yaml` (`seed=42`, Option A solver settings unchanged from M0/M1/M1.5)
- **User-reported hardware updates incorporated:**
  - Acrylic backing: hard rigid (zero deformation), modeled as `is_fixed = 1` at `z = -7.0 mm`.
  - Side walls: upper `2 mm` (`z > -2 + t/2`) free; potted lower sides (`x = ±20 mm` or `y = ±20 mm`, `z <= -2 + t/2 + 1e-12`) fixed.
  - Embedded layer: laser-cut perforated polymer film (`< 0.1 mm`, `16 × 16` clean `1.5 mm` circles at `z = -2.0 mm`, pitch `2.1 mm`). Assumed nominal PET-like `E = 2.0 GPa, nu = 0.38, t = 0.08 mm` (spanning `40 × 40 mm`, perimeter clamped).

## 3. Pre-Declared Acceptance Criteria (Pass / Fail Table)

| Check | Threshold | Actual | Result |
|---|---|---|---|
| pyuipc version lock (0.0.29 pre-Oct-19-2026 SNH mapping) | == 0.0.29 | 0.0.29 | **PASS** |
| Gel SNH regression E_eff | rel_err <= 0.005 | 100000.00 Pa (target=1.00e+05, rel_err=6.985e-15) | **PASS** |
| Gel SNH regression nu_eff | abs_err <= 0.002 | 0.450000 (target=0.45, abs_err=1.060e-14) | **PASS** |
| Gel NumPy PK1 equilibrium | <= 1.0e-05 | 1.813e-13 | **PASS** |
| Polymer Film SNH regression E_eff | rel_err <= 0.005 | 2000000000.00 Pa (target=2.00e+09, rel_err=2.778e-14) | **PASS** |
| Polymer Film SNH regression nu_eff | abs_err <= 0.002 | 0.380000 (target=0.38, abs_err=3.847e-14) | **PASS** |
| Polymer Film NumPy PK1 equilibrium | <= 1.0e-05 | 2.227e-13 | **PASS** |
| Serial tensile bar central strain ratio (eps_soft / eps_stiff) | 5.0 +- 3.0% | 5.0327 (rel_err=0.654%, eps_soft=8.683536e-03, eps_stiff=1.725416e-03) | **PASS** |
| Serial tensile bar total elongation vs series formula | rel_err <= 3.0% | dL_act=0.19975 mm vs dL_series=0.19488 mm (rel_err=2.500%) | **PASS** |
| Film membrane coupon (1-layer) |E_eff / E - 1| | <= 3.0% | E_eff=1.9976 GPa (rel_err=0.118%, sig_yy/sig_xx=-0.0017) | **PASS** |
| Film membrane coupon (2-layer reference) |E_eff / E - 1| | <= 3.0% (reference) | E_eff=1.9981 GPa (rel_err=0.097%, sig_yy/sig_xx=-0.0016) | **PASS** |
| Conforming mesh QC (coarse) | dup=0, hang=0, area=1.6e-3, min_vol>0 | verts=34170, tets=180576, film_tets=13920, min_vol=2.121e-12, max_ar=13.83, min_dih=2.52deg | **PASS** |
| Conforming mesh QC (medium) | dup=0, hang=0, area=1.6e-3, min_vol>0 | verts=92411, tets=497520, film_tets=40536, min_vol=7.978e-13, max_ar=10.02, min_dih=3.55deg | **PASS** |
| Conforming mesh QC (fine) | dup=0, hang=0, area=1.6e-3, min_vol>0 | verts=167775, tets=927696, film_tets=53976, min_vol=6.703e-13, max_ar=11.09, min_dih=3.18deg | **PASS** |
| Solver health across all M2 runs | 0 failed/NaN/strict, J>0, poly_gap>0 | all_healthy=True (cases=15) | **PASS** |
| Max indenter tracking lag (all runs) | <= 1.0e-05 m | 3.843e-08 m | **PASS** |
| Top-surface foldovers (all runs) | <= 0 | 3 | **FAIL** |
| Quasi-static energy ratio (hold) | <= 0.001 | 7.979e-11 | **PASS** |
| Quasi-static energy ratio (loading) | <= 0.01 | 1.861e-03 | **PASS** |
| Nominal film hole dilation max |dA_3D/A0| (C1-C4 medium) | <= 3.0% | 0.921% (all_steps=0.921%, gel_ref_C1=16.04%) | **PASS** |
| Mesh convergence C1 max depth: Force (medium vs fine) | <= 5.0% | 8.617% (med=1.0720N, fine=0.9869N) | **FAIL** |
| Mesh convergence C1 max depth: delta-grid NRMSE (medium vs fine) | <= 5.0% | 0.374% | **PASS** |
| Mesh convergence C1 max depth: Hole-center disp RMS/max (medium vs fine) | <= 10.0% | 1.602% | **PASS** |
| Mesh convergence C1: max |dA/A0| abs diff (medium vs fine) | <= 0.50 pp | 0.125 pp | **PASS** |
| Timestep convergence C1 medium: Force (dt=0.01 vs 0.005) | <= 2.0% | 0.307% (dt0.01=1.0720N, dt0.005=1.0753N) | **PASS** |

### 3.1 Failure Diagnostics & Proposed Options (M2 Attempt 1)

1. **Failure 1 — `Top-surface foldovers = 3` (`threshold <= 0`):**
   - **Exact scope:** Occurred exclusively in `C2_press_slide_x` (`step 33`: `1` inverted top triangle at `(-0.79, -0.64, -0.774) mm`, `min_a2 = -1.22e-9`; `step 45`: `2` inverted top triangles at `(+0.97, +0.60, -0.803) mm` and `(+0.91, +0.81, -0.795) mm`, `min_a2 = -1.10e-7`; `multi_valued_foldovers = 0` on all frames), accompanied by `minJ = 0.0524` and leading-edge lateral displacement `max_ux = 1.619 mm` (vs `minJ = 0.597–0.856` and `fold = 0` on all other 14 cases).
   - **Physical/mesh cause:** With the stiff `2.0 GPa` polymer film located only `2.0 mm` beneath the surface (`3.5x` shallower than M1.5 gel-only), sliding `+3.0 mm` at `mu = 0.5` under `0.8 mm` press induces `> 100%` tangential shear ahead of the sphere, bunching the leading-edge coarse `N=12` top triangles.
2. **Failure 2 — `Mesh convergence C1 max depth: Force (medium vs fine) = 8.617%` (`threshold <= 5.0%`):**
   - **Trend:** Monotonic softening under in-plane & thickness refinement: `coarse` (`N=8`) = `1.2358 N`, `medium` (`N=12`) = `1.0720 N`, `fine` (`N=16`) = `0.9869 N` (`case_summary.json` recorded `0.9818 N`, a `0.5%` artifact from an earlier overlapped process before final write). By contrast, `delta`-grid NRMSE (`0.374% <= 5%`), hole-center displacement RMS (`1.602% <= 10%`), hole dilation (`0.125 pp <= 0.50 pp`), and `dt` force diff (`0.307% <= 2%`) all passed well within tolerance.
   - **Physical/FEM cause:** Classic **P1 1-layer tetrahedral bending stiffening** of a stiff (`20,000:1`) thin (`0.08 mm`) film (`s202` verified zero *membrane* locking, `0.118%`, whereas out-of-plane bending with `1` tet layer through thickness retains parasitic shear stiffening until finer `N` or shell elements).
3. **Options for User Review:**
   - **Option A (Codimensional Shell if `s205` passes):** Adopt `NeoHookeanShell + DiscreteShellBending` stitched to gel if Section 6 eliminates P1 bending locking cleanly.
   - **Option B (Targeted M2-B Thin-Tet Refinement):** Refine `N=16` medium vs `N=20` / `2`-layer film for C1 force convergence and evaluate realistic DualTac slide envelope / top-layer resolution for `C2`.
   - **Option C (Conditional Proceed to M3):** Accept M2 kinematics (`0.921%` dilation, `0.374%` depth convergence, `1.602%` hole-motion convergence) as validated for M3 observability and defer tangential `mu` & force magnitude calibration to M6 physical trials.

## 4. Key Physical Results: Film vs Gel-Only & Retraction Hysteresis

- **Hole dilation comparison:** M1.5 gel-only max `|dA_3D/A0| = 24.36%`; M2 gel-only reference (`ref_gel_only_C1_centre_press`) = `16.04%`; M2 nominal perforated polymer film (`C1–C4` medium) = **`0.921%`** (matches user photo showing negligible hole dilation!).
- **Structural stiffening (Film / Gel-Only on identical M2 BCs):**
  - `C1_centre_press`: Hold force `1.072 N` vs `0.525 N` (`2.04x`); Max hole centroid disp `0.2992 mm` vs `0.4525 mm` (`0.66x`).
  - `C4_edge_press`: Hold force `0.673 N` vs `0.328 N` (`2.05x`); Max hole centroid disp `0.1747 mm` vs `0.3366 mm` (`0.52x`).
- **Retraction hysteresis / recovery (`C1_centre_press`):** Residual peak indentation after full retraction = `0.0000 mm`, residual contact force = `-0.00000 N`.

## 5. Trajectory & Sensitivity Summary (Non-Gating Included)

| Case ID | Category | Mesh | Max Force Z (N) | Hold Force Z (N) | Contact R (mm) | Max |dA/A0| (%) | Max Hole Disp (um) | Max |dz| (mm) | Wall (s) |
|---|---|---|---|---|---|---|---|---|---|
| `C1_centre_press` | main_nominal | medium | 1.073 | 1.072 | 3.01 | 0.630% | 299.18 | 0.299 | 632.2 |
| `C2_press_slide_x` | main_nominal | medium | 0.717 | 0.709 | 2.76 | 0.444% | 221.15 | 0.221 | 1423.6 |
| `C3_press_twist_z` | main_nominal | medium | 2.366 | 2.359 | 4.20 | 0.921% | 483.86 | 0.484 | 734.7 |
| `C4_edge_press` | main_nominal | medium | 0.674 | 0.673 | 1.84 | 0.400% | 174.65 | 0.175 | 843.7 |
| `conv_C1_coarse` | mesh_convergence | coarse | 1.237 | 1.236 | 2.93 | 0.484% | 263.91 | 0.264 | 632.9 |
| `conv_C1_fine` | mesh_convergence | fine | 0.988 | 0.982 | 2.91 | 0.756% | 322.36 | 0.322 | 3389.1 |
| `conv_C1_dt_0p005` | dt_convergence | medium | 1.076 | 1.075 | 3.03 | 0.633% | 300.38 | 0.300 | 2682.9 |
| `sens_E_0p5GPa` | sensitivity | medium | 0.902 | 0.898 | 2.94 | 1.518% | 376.30 | 0.376 | 1044.1 |
| `sens_E_4GPa` | sensitivity | medium | 1.183 | 1.182 | 3.04 | 0.391% | 256.02 | 0.256 | 1676.7 |
| `sens_t_0p05mm` | sensitivity | medium | 0.990 | 0.990 | 2.98 | 0.761% | 330.31 | 0.330 | 1812.7 |
| `sens_t_0p10mm` | sensitivity | medium | 1.122 | 1.122 | 3.04 | 0.584% | 282.17 | 0.282 | 1422.4 |
| `sens_pitch_1p9mm` | sensitivity | medium | 1.032 | 1.025 | 2.94 | 0.740% | 321.36 | 0.321 | 1467.5 |
| `sens_pitch_2p3mm` | sensitivity | medium | 1.112 | 1.112 | 2.86 | 0.550% | 281.28 | 0.281 | 943.2 |
| `ref_gel_only_C1_centre_press` | gel_only_reference | medium | 0.527 | 0.525 | 2.80 | 16.044% | 452.52 | 0.436 | 98.7 |
| `ref_gel_only_C4_edge_press` | gel_only_reference | medium | 0.330 | 0.328 | 1.84 | 12.570% | 336.64 | 0.317 | 44.1 |

## 6. Shell Cross-Check (`s205`, Non-Gating)

- **2D Shell Membrane Regression (`NeoHookeanShell`):** `eps_xx_center=0.001556`, `nu_eff_center=0.3831` (target `0.38`).
- **Status:** `not feasible in 0.0.29` (worker exit=3221226505; tail: [2026-11-27 15:52:27.434] [info] VertexHalfPlaneTrajectoryFilter PHs: 0. | [2026-11-27 15:52:27.434] [info] SimplexTrajectoryFilter PTs: 9, EEs: 40, PEs: 39, PPs: 25 | [2026-11-27 15:52:27.435] [info] VertexHalfPlaneTrajectoryFilter PHs: 0. | [2026-11-27 15:52:27.435] [info] SimplexTrajectoryFilter PTs: 9, EEs: 40, PEs: 39, PPs: 25 | [2026-11-27 15:52:27.436] [warning] Line Search Exits with Max Iteration: 8 (Frame=11, Newton=8, alpha_last=0.0078125, E0=1.937233e-06, E_last=1.937233e-06, rel_E_increase=1.259e-10, ccd_alpha=1, cfl_alpha=1)).

## 7. Diagnostic Figures

![2D O-Grid Mesh](figures/m2_fig1_mesh_ogrid_2d.png)
![Force vs Indentation](figures/m2_fig2_force_vs_indentation.png)
![Hole Dilation Maps](figures/m2_fig3_hole_dilation_maps.png)
![Buried Hole Motion](figures/m2_fig4_buried_hole_motion.png)
![Indentation Maps and Profiles](figures/m2_fig5_delta_maps_and_profiles.png)
![Mesh and Timestep Convergence](figures/m2_fig6_mesh_and_dt_convergence.png)
![Sensitivity Bars](figures/m2_fig7_sensitivity_bars.png)
![Solver Statistics](figures/m2_fig8_solver_stats.png)

## 8. Assumptions, Not Tested List, CAD Blockers & M3 Recommendation

- **Assumptions:**
  - Uncalibrated material parameters (`E_gel = 0.1 MPa`, `nu_gel = 0.45`, `mu_fric = 0.5`; nominal film `E = 2.0 GPa`, `nu = 0.38`, `t = 0.08 mm`).
  - `pyuipc 0.0.29` stores `mass_density` once per geometry (`tet.meta()`), so the gel+film mesh uses gel density `1070 kg/m³` (0.08 mm film mass difference negligible under quasi-static `E_kin/E_el < 1e-4`).
  - Film assumed to span full `40 × 40 mm` footprint with outer edges potted/clamped in housing shell; provisional `2.1 mm` aperture pitch.
- **Explicitly Not Tested in M2:** Multi-trajectory optical/observability reconstruction (M3), optical refraction through gel/PMMA and camera lens distortion (`2.3 mm` lens vs `640×480` USB calibration, M4), physical elastomer/film tensile or indentation calibration (M6).
- **CAD / Pending Dependency before M4:** SolidWorks binaries (`Bottom_v3.SLDPRT`, `Sensor_Shell_v3_modified.SLDPRT`) cannot be converted locally without SolidWorks or FreeCAD; export to `.STEP` or `.STL` will be needed for M4 housing/LED placement.
- **Recommendation:** **M2 completed with 23/25 gating checks PASS and 2 FAIL (`Top-surface foldovers = 3` in `C2_press_slide_x` at steps 33 & 45 under `mu=0.5` `+3 mm` slide, and `Mesh convergence Force = 8.617% > 5.0%` between `medium` `1.0720 N` and `fine` `0.9869 N`).** Surface indentation (`0.374%` NRMSE), hole displacement (`1.602%`), hole dilation (`0.921% <= 3%`), and timestep convergence (`0.306%`) all passed. Stop here for user review: choose either **M3 conditional approval** (preserving M2 Attempt 1, noting force convergence / `mu=0.5` sliding wrinkle) or authorize a targeted **M2-B** refinement.
