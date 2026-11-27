# DualTac M1.5 Addendum (Option A) — Zero-Dilation Aperture Ablation

**Scope:** Post-hoc Kabsch $SO(3)$ rigid-aperture ablation (`max |dA_3D/A0| <= 1e-12`) applied to the 16 existing M1.5 trajectories (`141` train / `86` held-out test active frames, `T_CS = 30 mm`). Existing M0, M1, and baseline M1.5 files remain untouched. Real embedded-paper stiffening and draw-in mechanics are deferred to M2.

## 1. Exact Reproduction Command

```powershell
dualtac_twin\.venv\Scripts\python.exe dualtac_twin\scripts\m1_5\s154_zero_dilation_ablation.py --config dualtac_twin\configs\m15_observability.yaml --s151-json dualtac_twin\reports\m1_5\s151_trajectories.json --s152-json dualtac_twin\reports\m1_5\s152_observability.json --runs-dir dualtac_twin\runs\m1_5 --out-dir dualtac_twin\reports\m1_5
```

## 2. Dilation Verification (`max |dA_3D/A0|` vs `max |dA_2D/A0|`)

- **Gel-Only Baseline:** `max |dA_3D/A0| = 24.36%`, `max |dA_2D/A0| = 27.36%`
- **Rigid A1 (`rigid_hole_gel_center`, gel centers kept + zero 3D dilation):** `max |dA_3D/A0| = 2.58e-15`, `max |dA_2D/A0| = 8.87%` (pure perspective + tilt foreshortening)
- **Pure-Persp A2 (`rigid_hole_pure_persp_tilt`, zero lateral push + zero 3D dilation):** `max |dA_3D/A0| = 2.58e-15`, `max |dA_2D/A0| = 8.93%`

## 3. Held-Out Reconstruction Comparison (`LocalPatchRidge`)

| Variant & Features | Full Med | Full P90 | Full Max | Def Med | Def P90 | Def Max | Peak Amp Med (mm) |
|---|---|---|---|---|---|---|---|
| Gel-Only `3D C+S` | 0.0139 | 0.0219 | 0.0238 | 0.0588 | 0.0891 | 0.1384 | 0.051 |
| Rigid A1 `3D C+S` | 0.0153 | 0.0235 | 0.0268 | 0.0631 | 0.1016 | 0.1465 | 0.050 |
| Pure-Persp A2 `3D C+S` | 0.0152 | 0.0237 | 0.0273 | 0.0634 | 0.1031 | 0.1529 | 0.047 |
| Gel-Only `2D C` | 0.0196 | 0.0424 | 0.0477 | 0.0740 | 0.1962 | 0.2355 | 0.069 |
| Gel-Only `2D C+S` | 0.0171 | 0.0373 | 0.0412 | 0.0708 | 0.1782 | 0.2562 | 0.050 |
| Rigid A1 `2D C` | 0.0196 | 0.0424 | 0.0477 | 0.0740 | 0.1961 | 0.2354 | 0.070 |
| Rigid A1 `2D C+S` | 0.0175 | 0.0312 | 0.0378 | 0.0666 | 0.1464 | 0.2132 | 0.051 |
| Pure-Persp A2 `2D C` | 0.0630 | 0.2683 | 0.3111 | 0.2338 | 1.2403 | 1.4639 | 0.356 |
| Pure-Persp A2 `2D C+S` | 0.0341 | 0.1119 | 0.1693 | 0.1376 | 0.5702 | 0.7404 | 0.171 |

## 4. Sub-Pixel Noise Budget (`2D C+S`, Full-Grid / Deformed-Region Median NRMSE)

| Noise sigma (px) | Gel-Only (Full / Def) | Rigid A1 (Full / Def) | Pure-Persp A2 (Full / Def) |
|---|---|---|---|
| 0.00px | 0.0171 / 0.0708 | 0.0175 / 0.0666 | 0.0341 / 0.1376 |
| 0.02px | 0.0176 / 0.0707 | 0.0245 / 0.0688 | 0.0465 / 0.1371 |
| 0.05px | 0.0217 / 0.0720 | 0.0786 / 0.1105 | 0.0799 / 0.1518 |
| 0.10px | 0.0398 / 0.0803 | 0.3075 / 0.3523 | 0.1380 / 0.2040 |
| 0.25px | 0.1808 / 0.2159 | 1.9148 / 2.1780 | 0.3734 / 0.4552 |

## 5. Camera Stand-off Sensitivity (`2D C` vs `2D C+S`, Deformed-Region Median NRMSE)

| T_CS | Rigid A1 (`2D C` / `2D C+S`) | Pure-Persp A2 (`2D C` / `2D C+S`) |
|---|---|---|
| 20mm | 0.0756 / 0.0672 | 0.2346 / 0.1372 |
| 30mm | 0.0740 / 0.0666 | 0.2338 / 0.1376 |
| 40mm | 0.0735 / 0.0662 | 0.2335 / 0.1364 |

## 6. Diagnostic Figures

![Zero-Dilation Ablation](figures/m15_fig6_zero_dilation_ablation.png)

![Zero-Dilation Spatial Maps](figures/m15_fig7_zero_dilation_maps.png)
