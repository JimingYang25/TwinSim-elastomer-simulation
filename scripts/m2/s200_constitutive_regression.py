"""Stage s200: Version-guarded StableNeoHookean constitutive regression for both gel and perforated polymer film."""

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
from m2_common import (
    evaluate_snh_state,
    precompute_tet_rest,
    snh_moduli_for_target_versioned,
)


def run_1tet_material(
    label: str,
    E_target: float,
    nu_target: float,
    rho: float,
    expected_ver: str,
    th: dict,
) -> tuple[dict, list[dict]]:
    mod = snh_moduli_for_target_versioned(E_target, nu_target, expected_version=expected_ver)
    Vs = np.array([[0.0, 0.0, 0.0], [0.01, 0.0, 0.0], [0.0, 0.01, 0.0], [0.0, 0.0, 0.01]], dtype=np.float64)
    Ts = np.array([[0, 1, 2, 3]], dtype=np.int32)
    lame_mod = C.ElasticModuli.lame(mod["lam_in"], mod["mu_in"])

    # Scale body acceleration so axial displacement is ~0.03 mm (~0.3% small strain) for both 0.1 MPa and 2 GPa
    grav_mag = 30.0 * (E_target / 1.0e5) * (1070.0 / rho)

    def run_1tet(grav: list[float]) -> tuple[np.ndarray, np.ndarray]:
        tet = G.tetmesh(Vs, Ts)
        G.label_surface(tet)
        C.StableNeoHookean().apply_to(tet, lame_mod, rho)
        uipc.view(tet.vertices().find("is_fixed"))[[0, 1, 2]] = 1
        sc_cfg = uipc.Scene.default_config()
        sc_cfg["dt"] = 0.01
        sc_cfg["gravity"] = [[grav[0]], [grav[1]], [grav[2]]]
        sc_cfg["contact"]["d_hat"] = 1e-5
        sc_cfg["newton"]["velocity_tol"] = 1e-8
        sc_cfg["newton"]["velocity_tol_relative"] = 0.0
        sc_cfg["newton"]["semi_implicit"]["enable"] = 0
        sc_cfg["linear_system"]["tol_rate"] = 1e-9
        sc_cfg["extras"]["strict_mode"]["enable"] = 1
        sc = uipc.Scene(sc_cfg)
        obj = sc.objects().create("tet")
        slot, _ = obj.geometries().create(tet)
        with tempfile.TemporaryDirectory() as td:
            eng = uipc.Engine("cuda", td)
            w = uipc.World(eng)
            w.init(sc)
            for _ in range(180):
                w.advance()
            w.retrieve()
            x = uipc.view(slot.geometry().positions()).reshape(-1, 3).copy()
        return x, x[3] - Vs[3]

    x_z, du_z = run_1tet([0.0, 0.0, -grav_mag])
    _, du_x = run_1tet([grav_mag, 0.0, 0.0])

    rd = precompute_tet_rest(Vs, Ts, rho)
    V0 = float(rd["v0"][0])
    m3 = float(rd["nodal_mass"][3])
    h = 0.01
    fg_z = np.array([0.0, 0.0, -grav_mag * m3], dtype=np.float64)

    M_meas = float(fg_z[2] / (du_z[2] * (V0 / (h * h))))
    mu_meas = float((grav_mag * m3) / (du_x[0] * (V0 / (h * h))))
    lam_meas = M_meas - 2.0 * mu_meas
    E_meas = mu_meas * (3.0 * lam_meas + 2.0 * mu_meas) / (lam_meas + mu_meas)
    nu_meas = lam_meas / (2.0 * (lam_meas + mu_meas))

    snh_st = evaluate_snh_state(x_z, Ts, rd, mod["mu_s"], mod["lam_s"])
    pk1_err = float(np.linalg.norm(snh_st["f_int"][3] + fg_z) / np.linalg.norm(fg_z))
    E_rel_err = float(abs(E_meas - E_target) / E_target)
    nu_abs_err = float(abs(nu_meas - nu_target))

    checks = [
        {
            "name": f"{label} SNH regression E_eff",
            "threshold": f"rel_err <= {th['constitutive_E_rel_err_max']}",
            "actual": f"{E_meas:.2f} Pa (target={E_target:.2e}, rel_err={E_rel_err:.3e})",
            "passed": E_rel_err <= float(th["constitutive_E_rel_err_max"]),
        },
        {
            "name": f"{label} SNH regression nu_eff",
            "threshold": f"abs_err <= {th['constitutive_nu_abs_err_max']}",
            "actual": f"{nu_meas:.6f} (target={nu_target:.2f}, abs_err={nu_abs_err:.3e})",
            "passed": nu_abs_err <= float(th["constitutive_nu_abs_err_max"]),
        },
        {
            "name": f"{label} NumPy PK1 equilibrium",
            "threshold": f"<= {th['constitutive_pk1_rel_err_max']:.1e}",
            "actual": f"{pk1_err:.3e}",
            "passed": pk1_err <= float(th["constitutive_pk1_rel_err_max"]),
        },
    ]
    res = {
        "E_target_pa": E_target,
        "nu_target": nu_target,
        "E_measured_pa": float(E_meas),
        "nu_measured": float(nu_meas),
        "E_rel_err": E_rel_err,
        "nu_abs_err": nu_abs_err,
        "pk1_equilibrium_rel_err": pk1_err,
        "pyuipc_version": mod["pyuipc_version"],
    }
    return res, checks


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()

    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    gel_cfg = cfg["gel_block"]
    film_cfg = cfg["paper_film"]
    expected_ver = str(gel_cfg["snh_compat_pyuipc_version"]["value"])
    th = cfg["thresholds"]

    mod_chk = snh_moduli_for_target_versioned(
        float(gel_cfg["youngs_modulus_pa"]["value"]),
        float(gel_cfg["poisson_ratio"]["value"]),
        expected_version=expected_ver,
    )
    checks = [
        {
            "name": "pyuipc version lock (0.0.29 pre-Oct-19-2026 SNH mapping)",
            "threshold": f"== {expected_ver}",
            "actual": mod_chk["pyuipc_version"],
            "passed": mod_chk["pyuipc_version"] == expected_ver,
        }
    ]

    gel_res, gel_chk = run_1tet_material(
        "Gel",
        float(gel_cfg["youngs_modulus_pa"]["value"]),
        float(gel_cfg["poisson_ratio"]["value"]),
        float(gel_cfg["density_kg_m3"]["value"]),
        expected_ver,
        th,
    )
    film_res, film_chk = run_1tet_material(
        "Polymer Film",
        float(film_cfg["youngs_modulus_pa"]["value"]),
        float(film_cfg["poisson_ratio"]["value"]),
        float(film_cfg["density_kg_m3"]["value"]),
        expected_ver,
        th,
    )
    checks.extend(gel_chk)
    checks.extend(film_chk)
    passed = all(c["passed"] for c in checks)

    payload = {
        "pyuipc_version": mod_chk["pyuipc_version"],
        "gel": gel_res,
        "polymer_film": film_res,
        "checks": checks,
        "passed": passed,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps({"passed": passed, "gel_E_err": gel_res["E_rel_err"], "film_E_err": film_res["E_rel_err"]}, indent=2))
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
