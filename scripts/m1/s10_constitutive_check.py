"""Stage s10: Verify pyuipc StableNeoHookean constitutive mapping and exact NumPy PK1 balance."""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
from pathlib import Path

import numpy as np
import uipc  # type: ignore
from uipc import constitution as C  # type: ignore
from uipc import geometry as G  # type: ignore

sys.path.insert(0, str(Path(__file__).resolve().parent))
from m1_common import evaluate_snh_state, precompute_tet_rest, snh_moduli_for_target


def measure_1tet_moduli(E_target: float, nu_target: float, use_lame_matching: bool) -> dict:
    Vs = np.array([[0.0, 0.0, 0.0], [0.01, 0.0, 0.0], [0.0, 0.01, 0.0], [0.0, 0.0, 0.01]], dtype=np.float64)
    Ts = np.array([[0, 1, 2, 3]], dtype=np.int32)
    rho = 1070.0
    m = snh_moduli_for_target(E_target, nu_target)
    if use_lame_matching:
        mod = C.ElasticModuli.lame(m["lam_in"], m["mu_in"])
        mu_s, lam_s = m["mu_s"], m["lam_s"]
    else:
        mod = C.ElasticModuli.youngs_poisson(E_target, nu_target)
        mu_s = (4.0 / 3.0) * mod.mu()
        lam_s = mod.lambda_() + (5.0 / 6.0) * mod.mu()

    def run_dir(grav: list[float]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        tet = G.tetmesh(Vs, Ts)
        G.label_surface(tet)
        C.StableNeoHookean().apply_to(tet, mod, rho)
        uipc.view(tet.vertices().find("is_fixed"))[[0, 1, 2]] = 1
        cfg = uipc.Scene.default_config()
        cfg["dt"] = 0.01
        cfg["gravity"] = [[grav[0]], [grav[1]], [grav[2]]]
        cfg["contact"]["d_hat"] = 1e-5
        cfg["newton"]["velocity_tol"] = 1e-9
        cfg["newton"]["velocity_tol_relative"] = 0.0
        cfg["newton"]["semi_implicit"]["enable"] = 0
        cfg["linear_system"]["tol_rate"] = 1e-10
        cfg["extras"]["strict_mode"]["enable"] = 1
        sc = uipc.Scene(cfg)
        obj = sc.objects().create("tet")
        slot, _ = obj.geometries().create(tet)
        with tempfile.TemporaryDirectory() as td:
            eng = uipc.Engine("cuda", td)
            w = uipc.World(eng)
            w.init(sc)
            for _ in range(150):
                w.advance()
            w.retrieve()
            x = uipc.view(slot.geometry().positions()).reshape(-1, 3).copy()
        return x, x[3] - Vs[3], np.asarray(grav, dtype=np.float64)

    x_z, du_z, gz = run_dir([0.0, 0.0, -10.0])
    _, du_x, gx = run_dir([10.0, 0.0, 0.0])

    rest_data = precompute_tet_rest(Vs, Ts, rho)
    V0 = float(rest_data["v0"][0])
    m3 = float(rest_data["nodal_mass"][3])
    fg_z = gz * m3
    fg_x = gx * m3

    # Exact PK1 check at equilibrium on node 3 under uniaxial compression
    snh_state = evaluate_snh_state(x_z, Ts, rest_data, mu_s, lam_s)
    f_int_3 = snh_state["f_int"][3]
    pk1_rel_err = float(np.linalg.norm(f_int_3 + fg_z) / np.linalg.norm(fg_z))

    # Small-strain effective moduli: f_ext = + (V0 / h^2) * K_eff * du
    h = 0.01
    M_meas = float(fg_z[2] / (du_z[2] * (V0 / (h * h))))
    mu_meas = float(fg_x[0] / (du_x[0] * (V0 / (h * h))))
    lam_meas = M_meas - 2.0 * mu_meas
    E_meas = mu_meas * (3.0 * lam_meas + 2.0 * mu_meas) / (lam_meas + mu_meas)
    nu_meas = lam_meas / (2.0 * (lam_meas + mu_meas))

    return {
        "E_target_pa": E_target,
        "nu_target": nu_target,
        "use_lame_matching": use_lame_matching,
        "E_measured_pa": float(E_meas),
        "nu_measured": float(nu_meas),
        "E_rel_err": float(abs(E_meas - E_target) / E_target),
        "nu_abs_err": float(abs(nu_meas - nu_target)),
        "pk1_equilibrium_rel_err": pk1_rel_err,
        "strain_zz": float(du_z[2] / h),
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()

    raw_030 = measure_1tet_moduli(1e5, 0.30, use_lame_matching=False)
    matched_030 = measure_1tet_moduli(1e5, 0.30, use_lame_matching=True)
    matched_045 = measure_1tet_moduli(1e5, 0.45, use_lame_matching=True)

    checks = [
        {
            "name": "Derived Lame-matched E (nu=0.30)",
            "threshold": "rel_err <= 0.005",
            "actual": f"E={matched_030['E_measured_pa']:.2f} Pa (rel_err={matched_030['E_rel_err']:.3e})",
            "passed": matched_030["E_rel_err"] <= 0.005 and matched_030["nu_abs_err"] <= 0.002,
        },
        {
            "name": "Derived Lame-matched E (nu=0.45)",
            "threshold": "rel_err <= 0.01",
            "actual": f"E={matched_045['E_measured_pa']:.2f} Pa (rel_err={matched_045['E_rel_err']:.3e}), nu={matched_045['nu_measured']:.5f}",
            "passed": matched_045["E_rel_err"] <= 0.01 and matched_045["nu_abs_err"] <= 0.003,
        },
        {
            "name": "NumPy StableNeoHookean PK1 equilibrium check",
            "threshold": "pk1_rel_err <= 1.0e-5",
            "actual": f"rel_err_030={matched_030['pk1_equilibrium_rel_err']:.3e}, rel_err_045={matched_045['pk1_equilibrium_rel_err']:.3e}",
            "passed": matched_030["pk1_equilibrium_rel_err"] <= 1e-5 and matched_045["pk1_equilibrium_rel_err"] <= 1e-5,
        },
    ]
    overall = all(c["passed"] for c in checks)
    payload = {
        "raw_youngs_poisson_030_unmatched": raw_030,
        "matched_030": matched_030,
        "matched_045": matched_045,
        "checks": checks,
        "passed": overall,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps({"passed": overall, "raw_E": raw_030["E_measured_pa"], "matched_030_E": matched_030["E_measured_pa"], "matched_045_E": matched_045["E_measured_pa"]}, indent=2))
    return 0 if overall else 1


if __name__ == "__main__":
    raise SystemExit(main())
