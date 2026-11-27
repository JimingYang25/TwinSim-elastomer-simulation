"""Stage s201: Serial two-material tensile bar sanity check (5:1 modulus ratio, equal nu=0.45)."""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
from pathlib import Path

import numpy as np
import uipc  # type: ignore
import yaml
from uipc import constitution as C  # type: ignore
from uipc import geometry as G  # type: ignore

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "m1"))
from m1_common import build_alt5_tet_mesh_from_axes  # noqa: E402
from m2_common import (
    REGION_FILM,
    REGION_GEL,
    apply_gel_film_constitution,
    evaluate_snh_state,
    precompute_tet_rest,
    snh_moduli_for_target_versioned,
)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()

    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    sol_cfg = cfg["physics_solver"]
    th = cfg["thresholds"]
    expected_ver = str(cfg["gel_block"]["snh_compat_pyuipc_version"]["value"])

    # 2 x 2 x 40 mm bar along Z: z in [0, 0.020] = 0.5 MPa (stiff), z in [0.020, 0.040] = 0.1 MPa (soft)
    E_stiff, E_soft = 500000.0, 100000.0
    nu = 0.45
    rho = 1070.0
    L_tot = 0.040
    L_seg = 0.020
    area = 0.002 * 0.002
    strain_target = 0.005
    dL_cmd = strain_target * L_tot  # 0.2 mm

    xs = np.linspace(-0.001, 0.001, 5, dtype=np.float64)
    ys = np.linspace(-0.001, 0.001, 5, dtype=np.float64)
    zs = np.linspace(0.0, L_tot, 41, dtype=np.float64)
    verts, tets = build_alt5_tet_mesh_from_axes(xs, ys, zs)

    tet_cz = np.mean(verts[tets, 2], axis=1)
    # Use REGION_FILM=1 for stiff (0.5 MPa), REGION_GEL=0 for soft (0.1 MPa)
    tet_reg = np.where(tet_cz < L_seg, REGION_FILM, REGION_GEL).astype(np.int32)
    mod_soft = snh_moduli_for_target_versioned(E_soft, nu, expected_version=expected_ver)
    mod_stiff = snh_moduli_for_target_versioned(E_stiff, nu, expected_version=expected_ver)

    tet = G.tetmesh(verts, tets)
    G.label_surface(tet)
    apply_gel_film_constitution(tet, tet_reg, mod_soft, mod_stiff, rho)
    C.SoftPositionConstraint().apply_to(tet, 1.0e6)

    bot_mask = verts[:, 2] <= 1e-12
    top_mask = verts[:, 2] >= L_tot - 1e-12
    uipc.view(tet.vertices().find("is_fixed"))[bot_mask] = 1
    uipc.view(tet.vertices().find("is_constrained"))[top_mask] = 1
    uipc.view(tet.vertices().find("strength_ratio"))[top_mask] = 1.0e6
    top_rest = verts[top_mask].copy()

    n_pull = 20
    n_hold = 10
    total_steps = n_pull + n_hold

    sc_cfg = uipc.Scene.default_config()
    sc_cfg["dt"] = float(sol_cfg["dt_s"]["value"])
    sc_cfg["gravity"] = [[0.0], [0.0], [0.0]]
    sc_cfg["contact"]["d_hat"] = float(sol_cfg["d_hat_m"]["value"])
    sc_cfg["newton"]["velocity_tol"] = float(sol_cfg["newton_velocity_tol_m_s"]["value"])
    sc_cfg["newton"]["velocity_tol_relative"] = float(sol_cfg["newton_velocity_tol_relative"]["value"])
    sc_cfg["newton"]["semi_implicit"]["enable"] = int(sol_cfg["newton_semi_implicit_enable"]["value"])
    sc_cfg["linear_system"]["tol_rate"] = float(sol_cfg["linear_tol_rate"]["value"])
    sc_cfg["extras"]["strict_mode"]["enable"] = int(sol_cfg["strict_mode_enable"]["value"])
    scene = uipc.Scene(sc_cfg)
    obj = scene.objects().create("bar")
    slot, _ = obj.geometries().create(tet)

    def cb(info: uipc.Animation.UpdateInfo) -> None:
        s = int(info.frame())
        frac = min(s / float(n_pull), 1.0)
        aim_top = top_rest.copy()
        aim_top[:, 2] += dL_cmd * frac
        for gs in info.geo_slots():
            aim_v = uipc.view(gs.geometry().vertices().find("aim_position")).reshape(-1, 3)
            aim_v[top_mask] = aim_top

    scene.animator().insert(obj, cb)
    with tempfile.TemporaryDirectory() as td:
        eng = uipc.Engine("cuda", td)
        w = uipc.World(eng)
        w.init(scene)
        for _ in range(total_steps):
            w.advance()
        w.retrieve()
        st = eng.status()
        if hasattr(st, "has_error") and st.has_error():
            raise RuntimeError("Engine strict error in s201")
        pos = uipc.view(slot.geometry().positions()).reshape(-1, 3).copy()

    # Central third of each 20 mm segment: [6.67, 13.33] mm and [26.67, 33.33] mm
    p0 = pos[tets[:, 0]]
    ds = np.stack([pos[tets[:, 1]] - p0, pos[tets[:, 2]] - p0, pos[tets[:, 3]] - p0], axis=2)
    rd = precompute_tet_rest(verts, tets, rho)
    F = ds @ rd["dm_inv"]
    J = np.linalg.det(F)
    f_inv_t = np.swapaxes(np.linalg.inv(F), 1, 2)
    tet_mu_s = np.where(tet_reg == REGION_FILM, mod_stiff["mu_s"], mod_soft["mu_s"])
    tet_lam_s = np.where(tet_reg == REGION_FILM, mod_stiff["lam_s"], mod_soft["lam_s"])
    P = tet_mu_s[:, None, None] * F + ((tet_lam_s * (J - 1.0) - tet_mu_s) * J)[:, None, None] * f_inv_t
    sigma = (P @ np.swapaxes(F, 1, 2)) / J[:, None, None]  # Cauchy stress

    # Vertex axial displacement on cross-section slices away from ends/interface
    stiff_mid = (tet_cz >= 0.0066) & (tet_cz <= 0.0134)
    soft_mid = (tet_cz >= 0.0266) & (tet_cz <= 0.0334)
    eps_stiff = float(np.sum(rd["v0"][stiff_mid] * (F[stiff_mid, 2, 2] - 1.0)) / np.sum(rd["v0"][stiff_mid]))
    eps_soft = float(np.sum(rd["v0"][soft_mid] * (F[soft_mid, 2, 2] - 1.0)) / np.sum(rd["v0"][soft_mid]))
    sig_stiff = float(np.sum(rd["v0"][stiff_mid] * sigma[stiff_mid, 2, 2]) / np.sum(rd["v0"][stiff_mid]))
    sig_soft = float(np.sum(rd["v0"][soft_mid] * sigma[soft_mid, 2, 2]) / np.sum(rd["v0"][soft_mid]))
    sigma_zz_mean = 0.5 * (sig_stiff + sig_soft)

    strain_ratio = eps_soft / eps_stiff
    ratio_target = float(th["tensile_bar_strain_ratio_target"])
    ratio_rel_err = abs(strain_ratio - ratio_target) / ratio_target

    dL_actual = float(np.mean(pos[top_mask, 2]) - L_tot)
    dL_series = float(sigma_zz_mean * (L_seg / E_stiff + L_seg / E_soft))
    elong_rel_err = abs(dL_actual - dL_series) / dL_series

    checks = [
        {
            "name": "Serial tensile bar central strain ratio (eps_soft / eps_stiff)",
            "threshold": f"{ratio_target:.1f} +- {float(th['tensile_bar_strain_ratio_rel_tol'])*100:.1f}%",
            "actual": f"{strain_ratio:.4f} (rel_err={ratio_rel_err*100:.3f}%, eps_soft={eps_soft:.6e}, eps_stiff={eps_stiff:.6e})",
            "passed": ratio_rel_err <= float(th["tensile_bar_strain_ratio_rel_tol"]),
        },
        {
            "name": "Serial tensile bar total elongation vs series formula",
            "threshold": f"rel_err <= {float(th['tensile_bar_elongation_rel_tol'])*100:.1f}%",
            "actual": f"dL_act={dL_actual*1e3:.5f} mm vs dL_series={dL_series*1e3:.5f} mm (rel_err={elong_rel_err*100:.3f}%)",
            "passed": elong_rel_err <= float(th["tensile_bar_elongation_rel_tol"]),
        },
    ]
    passed = all(c["passed"] for c in checks)
    payload = {
        "E_stiff_pa": E_stiff,
        "E_soft_pa": E_soft,
        "nu": nu,
        "eps_stiff_mid": eps_stiff,
        "eps_soft_mid": eps_soft,
        "strain_ratio": strain_ratio,
        "ratio_rel_err": ratio_rel_err,
        "sigma_zz_stiff_pa": sig_stiff,
        "sigma_zz_soft_pa": sig_soft,
        "dL_actual_m": dL_actual,
        "dL_series_formula_m": dL_series,
        "elongation_rel_err": elong_rel_err,
        "checks": checks,
        "passed": passed,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps({"passed": passed, "strain_ratio": strain_ratio, "elong_rel_err": elong_rel_err}, indent=2))
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
