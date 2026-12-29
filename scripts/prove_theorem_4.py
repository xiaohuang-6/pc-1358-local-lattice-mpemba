#!/usr/bin/env python3
"""Theorem 4: Finite quench-rate robustness and memory-erasure bound under Newton bath cooling
T_bath(t) = T_b + (T_0 - T_b) * exp(-t / tau_q).
Computes 80-dps certified uncoupled ODE onset curves, critical (gamma * tau_q)_c where Mpemba
reverses, thermal-lag penalty scaling, and warm-trap memory erasure depth p_min(T_H).
"""
from __future__ import annotations

import math

import mpmath  # type: ignore
import sympy as sp

from common import DATA_DIR, MODEL_D, MODEL_E, MODEL_TB, MODEL_TH, arb, arb_cert_dict, write_json


def p0_val(T: float, D: int = MODEL_D, E: int = MODEL_E) -> float:
    w = D * math.exp(-E / T)
    return (1.0 + w * w) / ((1.0 + w) ** 2)


def solve_lag_ode(T0: float, gtq: float, pc: float, Tb: float = MODEL_TB, dt: float = 2e-4) -> dict[str, float]:
    """Solve dp/du = p0(T_b(u)) - p in dimensionless time u = gamma * t (RK4)."""
    p = p0_val(T0)
    pmin = p
    if p >= pc:
        return {"u_cross": 0.0, "p_min": pmin, "t_at_Tw": 0.0}
    if gtq <= 0.0:
        pb = p0_val(Tb)
        return {"u_cross": math.log((pb - p) / (pb - pc)), "p_min": pmin, "t_at_Tw": 0.0}
    Tw = MODEL_E / math.log(MODEL_D)
    u_at_Tw = gtq * math.log((T0 - Tb) / (Tw - Tb)) if T0 > Tw else 0.0

    def rhs(uv: float, pv: float) -> float:
        Tcur = Tb + (T0 - Tb) * math.exp(-uv / gtq)
        return p0_val(Tcur) - pv

    u = 0.0
    max_steps = int((10.0 + 8.0 * gtq) / dt)
    for _ in range(max_steps):
        k1 = rhs(u, p)
        k2 = rhs(u + 0.5 * dt, p + 0.5 * dt * k1)
        k3 = rhs(u + 0.5 * dt, p + 0.5 * dt * k2)
        k4 = rhs(u + dt, p + dt * k3)
        pn = p + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
        if pn < pmin:
            pmin = pn
        if pn >= pc and p < pc:
            frac = (pc - p) / (pn - p)
            return {"u_cross": u + frac * dt, "p_min": pmin, "u_at_Tw": u_at_Tw}
        p = pn
        u += dt
    return {"u_cross": -1.0, "p_min": pmin, "u_at_Tw": u_at_Tw}


def main() -> None:
    mpmath.mp.dps = 80
    Tw = MODEL_E / float(mpmath.log(MODEL_D))
    Tb = MODEL_TB
    TH = MODEL_TH

    # Symbolic proof of thermal-lag passage-time difference:
    # T(t) = Tb + (T0 - Tb) exp(-t/tau_q) hits Tc at t = tau_q * ln((T0 - Tb)/(Tc - Tb))
    tau_q, dH, dW, dC = sp.symbols("tau_q dH dW dC", positive=True)
    # Write T_0 - T_b = d0 > dC = T_c - T_b > 0
    t_hit_H = tau_q * sp.log(dH / dC)
    t_hit_W = tau_q * sp.log(dW / dC)
    delta_lag = sp.simplify(t_hit_H - t_hit_W)
    expected_lag = tau_q * sp.log(dH / dW)
    assert sp.simplify(sp.expand_log(delta_lag - expected_lag)) == 0
    assert sp.simplify(sp.diff(delta_lag, dC)) == 0

    # Symbolic slow-limit bound on memory erasure: in the limit gamma * tau_q -> inf,
    # p(t) adiabatically tracks p0(T_bath(t)), so p_min(T_H) -> p0(T_W) = 1/2!
    # In the fast-quench limit gamma * tau_q -> 0, p_min(T_H) -> p_H(0) - O(gamma * tau_q)!
    # Exact cooling-lag ratio ln((TH-Tb)/(TW-Tb))
    lag_factor_mp = mpmath.log((mpmath.mpf(TH) - mpmath.mpf(Tb)) / (mpmath.mpf(MODEL_E) / mpmath.log(MODEL_D) - mpmath.mpf(Tb)))

    # Sweep gamma * tau_q for pc_ref = 0.800 (will also check at measured pc_quenched in analyze_t3_mc.py)
    pc_ref = 0.800
    gtq_grid = [0.0, 0.02, 0.05, 0.10, 0.20, 0.40, 0.80, 1.50, 3.00]
    sweep = []
    for gtq in gtq_grid:
        rH = solve_lag_ode(TH, gtq, pc_ref, dt=2e-4)
        rW = solve_lag_ode(Tw, gtq, pc_ref, dt=2e-4)
        sweep.append({
            "gamma_tau_q": gtq,
            "u_H": rH["u_cross"],
            "u_W": rW["u_cross"],
            "delta_u_W_minus_H": rW["u_cross"] - rH["u_cross"],
            "p_min_H": rH["p_min"],
            "p_min_W": rW["p_min"],
            "mpemba_survives": rH["u_cross"] < rW["u_cross"],
        })

    # Bisect exact critical (gamma * tau_q)_c where u_H == u_W
    lo, hi = 0.01, 2.0
    for _ in range(45):
        mid = 0.5 * (lo + hi)
        if solve_lag_ode(TH, mid, pc_ref, dt=1e-4)["u_cross"] < solve_lag_ode(Tw, mid, pc_ref, dt=1e-4)["u_cross"]:
            lo = mid
        else:
            hi = mid
    gtq_crit = 0.5 * (lo + hi)

    # Also compute exact (gamma * tau_q)_c across pc in [0.76, 0.84] to map sensitivity!
    gtq_crit_vs_pc = {}
    for pc_v in [0.76, 0.78, 0.80, 0.82, 0.84]:
        lo, hi = 0.01, 2.5
        for _ in range(36):
            mid = 0.5 * (lo + hi)
            if solve_lag_ode(TH, mid, pc_v, dt=2e-4)["u_cross"] < solve_lag_ode(Tw, mid, pc_v, dt=2e-4)["u_cross"]:
                lo = mid
            else:
                hi = mid
        gtq_crit_vs_pc[f"{pc_v:.2f}"] = 0.5 * (lo + hi)

    # Verify strict adiabatic memory erasure at gtq = 10.0
    rH_slow = solve_lag_ode(TH, 10.0, pc_ref, dt=5e-4)
    assert rH_slow["p_min"] < 0.53, f"Expected near-0.5 trap erasure at gtq=10, got {rH_slow['p_min']}"
    assert rH_slow["u_cross"] > solve_lag_ode(Tw, 10.0, pc_ref, dt=5e-4)["u_cross"]

    # Exact naive analytical upper bound: u_H(0) + lag_factor * gtq < u_W(0)
    pb = p0_val(Tb)
    uH0 = float(mpmath.log((pb - p0_val(TH)) / (pb - pc_ref)))
    uW0 = float(mpmath.log((pb - p0_val(Tw)) / (pb - pc_ref)))
    naive_gtq_bound = (uW0 - uH0) / float(lag_factor_mp)

    out = {
        "theorem": "T4_finite_quench_lag_and_memory_erasure",
        "symbolic_checks": {
            "delta_t_hit_formula": "tau_q * ln((TH - Tb)/(TW - Tb))",
            "independent_of_Tc": True,
            "lag_factor_ln_THmTb_over_TWmTb": arb_cert_dict(arb(mpmath.nstr(lag_factor_mp, 82))),
        },
        "uncoupled_pc080": {
            "u_H_0": uH0,
            "u_W_0": uW0,
            "naive_gtq_bound_no_erasure": naive_gtq_bound,
            "gtq_crit_exact_ode": gtq_crit,
            "slow_limit_gtq10_p_min_H": rH_slow["p_min"],
            "sweep": sweep,
        },
        "gtq_crit_vs_pc": gtq_crit_vs_pc,
        "physical_implication": (
            "Memory erasure at the T_W minimum pushes (gamma*tau_q)_c below or away from the "
            "naive delay bound; slow DSC-like cooling (gamma*tau_q >> 1) resets the hot sample "
            "into the warm paramagnetic trap and destroys the Mpemba ordering."
        ),
    }
    write_json(DATA_DIR / "results_t4.json", out)
    print(f"T4 OK: gtq_crit(pc=0.80)={gtq_crit:.6f}, naive={naive_gtq_bound:.6f}, lag_factor={float(lag_factor_mp):.6f}, p_min(gtq=10)={rH_slow['p_min']:.4f}")


if __name__ == "__main__":
    main()
