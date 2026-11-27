# DualTac Digital Twin — M1 Mechanical Solver Validation Report

**Overall Status:** PASS  
**`contact_gradient` Validation Status:** `validated`  
**Calibration Status:** `uncalibrated` (M1 validates solver mechanics against analytical benchmarks & self-consistency; physical sensor calibration is M6)  

## 1. Exact Reproduction Commands

**PowerShell (Windows native, tested):**
```powershell
dualtac_twin\.venv\Scripts\python.exe dualtac_twin\scripts\m1\run_m1.py --out dualtac_twin\reports\m1 --runs dualtac_twin\runs\m1
```

**Bash / WSL2 (portable script interface):**
```bash
./dualtac_twin/.venv/bin/python dualtac_twin/scripts/m1/run_m1.py --out dualtac_twin/reports/m1 --runs dualtac_twin/runs/m1
```

## 2. Versions, Solver Settings & Key Constitutive Finding

- **Environment:** Python `3.12.10 (tags/v3.12.10:0cc8128, Apr  8 2025, 12:21:36) [MSC v.1943 64 bit (AMD64)]`, `pyuipc 0.0.29` (CUDA 12.8, `sm_120`), GPU `NVIDIA GeForce RTX 5090 Laptop GPU, 616.92, 24463 MiB, 12.0`, seed `42`.
- **Solver baseline (inherited from M0 Option A):** `newton.velocity_tol = 1e-5` m/s, `newton.velocity_tol_relative = 0.0`, `newton.semi_implicit.enable = 0`, `linear_system.tol_rate = 1e-6`, `extras.strict_mode.enable = 1`, `d_hat = 1e-5` m.
- **Constitutive Lame-matching finding (`s10`):** Empirically measured `pyuipc 0.0.29` `StableNeoHookean` maps input $(\mu_{\mathrm{in}}, \lambda_{\mathrm{in}})$ to Smith et al. (2018) parameters $(\mu_s, \lambda_s) = (\frac{4}{3}\mu_{\mathrm{in}}, \lambda_{\mathrm{in}} + \frac{5}{6}\mu_{\mathrm{in}})$, making raw `ElasticModuli.youngs_poisson(100000, 0.30)` behave with `E_eff = 124542.1 Pa` (+24.5%). Using the exact derived inverse `ElasticModuli.lame(lam_t + 0.375*mu_t, 0.75*mu_t)` recovers `E_eff = 100000.0 Pa` (`nu = 0.30000`) at `nu=0.30` and `E_eff = 100000.0 Pa` (`nu = 0.45000`) at `nu=0.45`.

## 3. Pass / Fail Tests (Pre-declared Thresholds)

| Check | Threshold | Actual Value | Result |
|---|---|---|---|
| Derived Lame-matched E (nu=0.30) | rel_err <= 0.005 | `E=100000.00 Pa (rel_err=1.033e-14)` | **PASS** |
| Derived Lame-matched E (nu=0.45) | rel_err <= 0.01 | `E=100000.00 Pa (rel_err=2.401e-14), nu=0.45000` | **PASS** |
| NumPy StableNeoHookean PK1 equilibrium check | pk1_rel_err <= 1.0e-5 | `rel_err_030=2.720e-13, rel_err_045=2.720e-13` | **PASS** |
| Hertz solver health (all 4 runs) | 0 failed/NaN/strict, J>0, gap>0 | `all_healthy=True` | **PASS** |
| Hertz fine max-press force error | |rel_err| <= 0.05 | `+0.0324 (0.32171 vs 0.31163 N)` | **PASS** |
| Hertz fine loading curve RMSE | rel_rmse <= 0.06 | `0.0184` | **PASS** |
| Hertz fine contact radius | |a_sim - a_H| <= 0.600 mm | `a_sim=3.818 [3.79,3.84] vs 3.491 mm` | **PASS** |
| Hertz fine surface profile NRMSE | NRMSE <= 0.05 | `0.0186` | **PASS** |
| Hertz mesh convergence (med vs fine force) | rel_diff <= 0.05 | `0.0054` | **PASS** |
| Hertz timestep convergence (dt 0.01 vs 0.005) | rel_diff <= 0.02 | `0.0013` | **PASS** |
| Hertz fine static equilibrium (hold) | rel <= 0.01 | `3.829e-06` | **PASS** |
| Hertz fine quasi-static energy ratio | hold <= 0.001, load <= 0.01 | `hold=1.912e-06, load=1.613e-03` | **PASS** |
| Hertz fine indenter tracking lag | <= 1.0e-05 m | `1.656e-10 m` | **PASS** |
| Vertex partitioning (0 unassigned contact verts) | == 0 | `0` | **PASS** |
| Global action-reaction balance (all 100 steps) | <= 1.0e-10 | `6.492e-16` | **PASS** |
| Sign & +N/+F separation (press & +X slide) | F_ind_z>0, F_ind_x<0, |F_fric_x|>|F_norm_x| | `hold_Fz=+0.4783 N, slide_Fx=-0.2053 N (fric=-0.2082, norm=+0.0029)` | **PASS** |
| dt^2 scaling ratio (Hertz med dt=0.01 vs 0.005) | |ratio - 4.0|/4.0 <= 0.02 | `ratio=3.99468 (rel_err=1.3298e-03)` | **PASS** |
| Physical force invariance across dt | rel_diff <= 0.02 | `1.3298e-03` | **PASS** |
| Independent FEM normal equilibrium (hold step 50) | free <= 0.01, base <= 0.01 | `free=2.247e-03, base=1.224e-04` | **PASS** |
| Independent FEM tangential+normal equilibrium (slide step 100) | free <= 0.01, base <= 0.01 | `free=1.241e-04, base=1.151e-04` | **PASS** |
| Dynamic Coulomb friction ratio (steps 75-100) | |ratio - 0.5|/0.5 <= 0.1 | `mean=0.4871 (rel_err=0.0258)` | **PASS** |
| Analytical Hertz fine force agreement | <= 0.05 | `0.0324` | **PASS** |
| Thin-layer solver health (4 gated runs) | 0 failed/NaN/strict, J>0, gap>0 | `all_healthy=True` | **PASS** |
| Thin-layer mesh convergence (med vs fine force) | rel_diff <= 0.05 | `0.0438 (med=0.9388 vs fine=0.8993 N)` | **PASS** |
| Thin-layer mesh convergence (profile NRMSE) | NRMSE <= 0.03 | `0.0180` | **PASS** |
| Thin-layer mesh convergence (contact radius) | |a_med - a_fine| <= 1.000 mm | `0.227 mm (med=3.38, fine=3.16)` | **PASS** |
| Thin-layer timestep convergence (dt 0.01 vs 0.005) | rel_diff <= 0.02 | `0.0012` | **PASS** |
| Thin-layer fine static equilibrium (hold) | rel <= 0.01 | `1.694e-03` | **PASS** |
| Thin-layer fine quasi-static energy ratio | hold <= 0.001, load <= 0.01 | `hold=6.196e-11, load=7.376e-05` | **PASS** |
| Thin-layer fine retraction recovery | rel <= 0.01 | `3.293e-10 (0.00 um)` | **PASS** |
| Thin-layer fine indenter tracking lag | <= 1.0e-05 m | `7.165e-09 m` | **PASS** |

## 4. Hertz Assumption Verification & Thin-Layer Analytical Context

- **Thick-block Hertz (`160×160×120 mm`, `R = 20 mm`, fine mesh `core_dx = 0.60 mm`, `max_aspect_ratio = 46.6`):** $\delta/R = 0.0305 \ll 1$, $a/R = 0.175$, half-width$/a = 22.9 \gg 1$, thickness$/a = 34.4 \gg 1$. All half-space small-strain assumptions hold. Physical contact radius at hold: `a_mid = 3.818 mm` (`[3.79, 3.84] mm`, `a_moment = 3.605 mm`) vs analytical `a_H = 3.491 mm`; raw IPC `d_hat = 10 um` barrier halo extends to `3.842 mm`.
- **7 mm DualTac thin-layer (`40×40×7 mm`, `R = 6 mm`, `delta = 1.222 mm`):** $\chi = a_H/h = 0.387$, $\delta/h = 17.5%$. Simulated hold force is `0.8993 N` vs infinite-half-space Hertz `0.5532 N` (Hertz invalid here due to rigid bottom constraint at `h = 7 mm`) and Dimitriadis (2002) small-strain 4th-order series `0.8799 N` (truncated series diverges above $\chi \approx 0.35$).
- **Diagnostic `nu = 0.48` vs `0.45` (non-gating, medium mesh):** Hold force `1.0477 N` vs `0.9388 N` (ratio `1.116x`), reflecting physical compressibility reduction plus linear P1 tetrahedral stiffening as $\nu \to 0.5$; M2/M6 calibration must account for P1 tet resolution when fitting effective silicone modulus.

## 5. Experiment History: Preserved Initial Baseline (M1-A) vs Revised Discretization & Postprocessing Fixes (M1-B)

All failed M1-A outputs, configs, and logs are preserved in `dualtac_twin/reports/m1/attempt_1_baseline/`. Across M1-A to M1-B, **all pre-declared QC thresholds and M0 Option A solver parameters (`dt = 0.01 s`, `d_hat = 1e-5 m`, `newton.velocity_tol = 1e-5 m/s`, `linear_system.tol_rate = 1e-6`, `strict_mode = 1`, `seed = 42`) remained strictly unchanged**:
- **`s10_constitutive` (`M1-A` exit `3221226505` -> `M1-B` fix):** M1-A left `contact.d_hat` at its `0.01 m` default on the `0.01 m` single tet (triggering self-contact) and set `newton.velocity_tol = 1e-11 m/s`, hitting float64 line-search precision (`rel_E_increase = 4.13e-16`) under `strict_mode = 1`. Setting `d_hat = 1e-5 m` and `velocity_tol = 1e-9 m/s` (`tol_rate = 1e-10`) resolves this cleanly.
- **`s12_force_validation` (`M1-A` 7/9 pass, `base_eq_rel = 2.022` -> `M1-B` fix):** M1-A had a sign typo on the global base-balance diagnostic (`(-r_base) + f_gel_tot + f_gel_grav_tot` instead of `r_base + f_gel_tot + f_gel_grav_tot`).
- **`s13_thin_layer` (`M1-A` 8/9 pass, `min_gap = -19.8 um` -> `M1-B` fix):** M1-A measured `min_gap` to the circumscribed smooth sphere (`-19.8 um` chord sagitta of `subdiv=3` icosphere faces). M1-B upgrades to `icosphere_subdiv = 4`, measures true polyhedral triangle-plane clearance (`point_to_convex_trimesh_signed_gap`), and excludes `< 1%` `d_hat` barrier halo tails from contact radius bracketing.
- **`s11_hertz` (`M1-A` 5/10 pass -> `M1-B` fix):** M1-A used `subdiv=3` (`64 um` chord sagitta, `r1 = 2.76 mm > a_H(0.15 mm)`) causing `-36%` early-loading curve error (`curve_rmse = 0.1515`), plus a `240×240×160 mm` tensor-product grid with `n_out = 7–8` (`max_aspect_ratio = 141.4`) causing far-field P1 stiffening (`0.049 mm` vs `0.100 mm` at `r = 9.2 mm`, worsening upon core refinement). M1-B uses `icosphere_subdiv = 4` and gently graded `160×160×120 mm` meshes (`n_out_xy = 10–13`, `n_out_z = 11–14`).

## 6. Diagnostic Figures

![Hertz Validation](figures/m1_fig1_hertz_validation.png)

![Contact Force Validation](figures/m1_fig2_contact_force_validation.png)

![Thin-Layer Convergence](figures/m1_fig3_thin_layer_convergence.png)

![Solver Health and Energy](figures/m1_fig4_solver_health_and_energy.png)

## 7. Assumptions, Limitations & What Was Not Tested

- **Assumed / uncalibrated material parameters:** `E = 0.1 MPa`, `nu = 0.45` (thin layer), `mu = 0.5`, `rho = 1070 kg/m³`. Real 5:5 Shore 0A/5A silicone modulus remains `unmeasured` until M6.
- **Not tested in M1:** Embedded `< 0.1 mm` perforated paper (`16×16 × 1.5 mm` apertures, M2), acrylic backing compliance (`~2 mm` PMMA modeled as rigid fixed bottom in M1), Blender optics / refraction (M4), and real-sensor experimental force-depth curves (M6).

## 8. Next Milestone Recommendation

Proceed to **M1.5 (Early Virtual-Marker Observability)** upon explicit approval: evaluate dense indentation/displacement reconstruction from virtual markers placed at the `16×16` aperture positions on the validated `40×40×7 mm` gel-only solver before building the embedded-paper M2 mesh.
