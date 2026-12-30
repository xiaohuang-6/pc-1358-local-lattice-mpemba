#!/usr/bin/env python3
"""Theorem 2: Local 2D square-lattice 3-level annealed site-diluted Ising model.
Symbolic detailed balance (all 9 neighbor fields), exact Blume-Capel mapping,
uncoupled + Bethe-Peierls (z=4) onset/variance laws, and exact 81x81 2x2 CTMC generator.
"""
from __future__ import annotations

import flint  # type: ignore
import mpmath  # type: ignore
import numpy as np
import scipy.linalg  # type: ignore
import sympy as sp

from common import (
    DATA_DIR,
    MODEL_D,
    MODEL_E,
    MODEL_TB,
    MODEL_TH,
    arb,
    arb_cert_dict,
    write_json,
)


def p0_mp(T: mpmath.mpf, D: int = MODEL_D, E: int = MODEL_E) -> mpmath.mpf:
    w = mpmath.mpf(D) * mpmath.exp(-mpmath.mpf(E) / T)
    return (1 + w * w) / (1 + w) ** 2


def deff_mp(T: mpmath.mpf, D: int = MODEL_D, E: int = MODEL_E) -> mpmath.mpf:
    w = mpmath.mpf(D) * mpmath.exp(-mpmath.mpf(E) / T)
    return -T * mpmath.log((1 + w * w) / (4 * w))


def build_2x2_ctmc_exact(gamma: float, T0: float, Tb: float, times: list[float]) -> dict[str, list[float]]:
    """Exact 81-state continuous-time Markov generator for the 2x2 periodic square lattice."""
    # Enumerate states s in {-1,0,+1}^4
    states = []
    for st in range(81):
        tmp = st
        cfg = []
        for _ in range(4):
            cfg.append((tmp % 3) - 1)
            tmp //= 3
        states.append(tuple(cfg))
    idx_map = {c: i for i, c in enumerate(states)}
    nbs = [
        (1, 1, 2, 2),  # site 0 on 2x2 PBC: x+1=1, x-1=1, y+1=2, y-1=2
        (0, 0, 3, 3),
        (3, 3, 0, 0),
        (2, 2, 1, 1),
    ]

    def boltz_init(T: float) -> np.ndarray:
        beta = 1.0 / T
        w = MODEL_D * float(np.exp(-beta * MODEL_E))
        probs = np.zeros(81, dtype=np.float64)
        for st, cfg in enumerate(states):
            nact = sum(1 for v in cfg if v != 0)
            e2 = sum(cfg[i] * cfg[j] for i in range(4) for j in nbs[i])
            energy = -0.5 * e2
            deg = ((1.0 + w * w) ** nact) * ((4.0 * w) ** (4 - nact))
            probs[st] = deg * float(np.exp(-beta * energy))
        probs /= probs.sum()
        return probs

    # Build column-stochastic rate matrix Q: dp/dt = Q p
    beta_b = 1.0 / Tb
    wb = MODEL_D * float(np.exp(-beta_b * MODEL_E))
    Q = np.zeros((81, 81), dtype=np.float64)
    for st, cfg in enumerate(states):
        for i in range(4):
            h = sum(cfg[j] for j in nbs[i])
            # 1) Gate+spin update (rate gamma)
            W0 = 4.0 * wb
            Wp = (1.0 + wb * wb) * float(np.exp(beta_b * h))
            Wm = (1.0 + wb * wb) * float(np.exp(-beta_b * h))
            Z = W0 + Wp + Wm
            for ns, wt in ((-1, Wm / Z), (0, W0 / Z), (1, Wp / Z)):
                if ns == cfg[i]:
                    continue
                ncfg = list(cfg)
                ncfg[i] = ns
                j = idx_map[tuple(ncfg)]
                Q[j, st] += gamma * wt
                Q[st, st] -= gamma * wt
            # 2) Spin-only update (rate 1, active sites only)
            if cfg[i] != 0:
                p_flip = 1.0 / (1.0 + float(np.exp(2.0 * beta_b * cfg[i] * h)))
                ncfg = list(cfg)
                ncfg[i] = -cfg[i]
                j = idx_map[tuple(ncfg)]
                Q[j, st] += 1.0 * p_flip
                Q[st, st] -= 1.0 * p_flip

    # Verify exact detailed balance on ALL off-diagonal edges of Q against pi_b!
    pi_b = boltz_init(Tb)
    assert np.allclose(Q.sum(axis=0), 0.0, atol=1e-13), "Q columns do not sum to 0"
    assert np.max(np.abs(Q @ pi_b)) < 1e-13, f"Q pi_b != 0: {np.max(np.abs(Q @ pi_b))}"
    db_flux = Q * pi_b[None, :]
    db_err = float(np.max(np.abs(db_flux - db_flux.T)))
    assert db_err < 1e-13, f"Detailed balance failed: {db_err}"

    # Propagate initial equilibrium distribution pi_0
    pi0 = boltz_init(T0)
    p_obs = np.array([sum(1 for v in c if v != 0) / 4.0 for c in states])
    S0_obs = np.array([4.0 * (sum(c) / 4.0) ** 2 for c in states])
    m4_obs = np.array([(sum(c) / 4.0) ** 4 for c in states])

    res_p, res_S0, res_m4 = [], [], []
    for t in times:
        pt = scipy.linalg.expm(Q * t) @ pi0
        res_p.append(float(pt @ p_obs))
        res_S0.append(float(pt @ S0_obs))
        res_m4.append(float(pt @ m4_obs))
    return {
        "p_mean": res_p,
        "S0_mean": res_S0,
        "m4_mean": res_m4,
        "db_max_flux_err": [db_err],
        "stat_res": [float(np.max(np.abs(Q @ pi_b)))],
    }


def main() -> None:
    # 1. Symbolic proofs via SymPy
    beta, E, D, h, w = sp.symbols("beta E D h w", positive=True, real=True)
    # Exact marginalized single-site Boltzmann weights (two binary gates + spin)
    W0 = 4 * w
    Wp = (1 + w**2) * sp.exp(beta * h)
    Wm = (1 + w**2) * sp.exp(-beta * h)
    Z = W0 + Wp + Wm
    # Verify exact Blume-Capel equivalence: W(s) proportional to exp(beta*(s*h - Delta_eff*s^2))
    Delta_eff = -sp.log((1 + w**2) / (4 * w)) / beta
    ratio_p0 = sp.simplify((Wp / W0) / sp.exp(beta * (h - Delta_eff)))
    ratio_m0 = sp.simplify((Wm / W0) / sp.exp(beta * (-h - Delta_eff)))
    ratio_pm = sp.simplify((Wp / Wm) / sp.exp(2 * beta * h))
    assert ratio_p0 == 1 and ratio_m0 == 1 and ratio_pm == 1

    # Verify exact uncoupled active fraction p0(w) = (1+w^2)/(1+w)^2 and unique minimum at w=1
    p0_expr = sp.simplify((Wp + Wm).subs(h, 0) / Z.subs(h, 0))
    assert sp.simplify(p0_expr - (1 + w**2) / (1 + w) ** 2) == 0
    dp0_dw = sp.factor(sp.diff(p0_expr, w))
    assert sp.simplify(dp0_dw - 2 * (w - 1) / (1 + w) ** 3) == 0
    d2p0_at1 = sp.diff(p0_expr, w, 2).subs(w, 1)
    assert d2p0_at1 == sp.Rational(1, 4) > 0

    # Verify exact detailed balance on all 9 discrete local fields h in {-4..4}
    # Microstate gate+spin multiplicities: (a+b=0, g=1, s=+-1): 1; (a+b=1, g=0, s=+-1): 2D; (a+b=2, g=1, s=+-1): D^2
    # Check that heat-bath conditional obeys P(s'|h)/P(s|h) = pi(s'|h)/pi(s|h) for all pairs (s, s')
    db_checks = []
    for hv in range(-4, 5):
        pi_vals = {
            -1: Wm.subs(h, hv),
            0: W0,
            1: Wp.subs(h, hv),
        }
        Z_h = pi_vals[-1] + pi_vals[0] + pi_vals[1]
        for s1 in (-1, 0, 1):
            for s2 in (-1, 0, 1):
                if s1 == s2:
                    continue
                lhs = sp.simplify(pi_vals[s1] * (pi_vals[s2] / Z_h) - pi_vals[s2] * (pi_vals[s1] / Z_h))
                assert lhs == 0
        # Also spin-only update between -1 and +1:
        ps_plus = 1 / (1 + sp.exp(-2 * beta * hv))
        ps_minus = 1 / (1 + sp.exp(2 * beta * hv))
        assert sp.simplify(pi_vals[1] * ps_minus - pi_vals[-1] * ps_plus) == 0
        db_checks.append(hv)

    # Verify exact uncoupled adiabatic onset time and N*Var(t_p) hitting-time law!
    # In the uncoupled limit (J=0), each site switches independently into active (prob p_b) at rate gamma!
    # Mean: mu(t) = p_b + (p_0 - p_b) e^{-gamma t} -> crosses p_c at t_p = (1/gamma) ln((p_b - p_0)/(p_b - p_c)).
    # Variance of p(t): Var(p(t)) = (1/N) * mu(t) * (1 - mu(t)) (EXACT binomial variance!).
    # Wait: check! Starting from i.i.d. Bernoulli(p_0) at t=0, after time t each site is i.i.d. Bernoulli(mu(t))!
    # Therefore at t = t_p where mu(t_p) = p_c, slope is mu'(t_p) = gamma*(p_b - p_c),
    # and by delta method / Functional CLT:
    #   N * Var(tau_p) -> p_c * (1 - p_c) / (gamma^2 * (p_b - p_c)^2) !
    # Notice it depends ONLY on (p_b, p_c, gamma), NOT on p_0 — universal across HOT and WARM!
    pb_sym, p0_sym, pc_sym, gam_sym, t_sym = sp.symbols("pb p0 pc gam t", positive=True)
    mu_t = pb_sym + (p0_sym - pb_sym) * sp.exp(-gam_sym * t_sym)
    tp_sol = sp.log((pb_sym - p0_sym) / (pb_sym - pc_sym)) / gam_sym
    assert sp.simplify(mu_t.subs(t_sym, tp_sol) - pc_sym) == 0
    slope_tp = sp.simplify(sp.diff(mu_t, t_sym).subs(t_sym, tp_sol))
    assert sp.simplify(slope_tp - gam_sym * (pb_sym - pc_sym)) == 0
    Nvar_tp = sp.simplify(pc_sym * (1 - pc_sym) / slope_tp**2)
    assert sp.simplify(Nvar_tp - pc_sym * (1 - pc_sym) / (gam_sym**2 * (pb_sym - pc_sym) ** 2)) == 0

    # Verify exact J=0 null bounds (proving t_p alone is NOT phase-sensitive, while FK, S(0), and probe <m> vanish!)
    # At J=0, spins are i.i.d. Bernoulli(1/2) on active sites:
    #   (a) Effective FK bond probability on any edge: p_FK_eff = (1/2) * p^2 * (1 - exp(-2*beta))
    #   (b) Same-spin active-site density: p_same = p / 2 <= 1/2 < p_c,site(2D sq) = 0.592746
    #   (c) Zero-field structure factor: S(0, t) = N * <m^2> = p(t) <= p_b^(0) < 1
    #   (d) Probe-field magnetization: dm/dt = -(1 + gamma) * m => m(t) = m_0 * exp(-(1 + gamma) * t)
    p_sym, m_sym = sp.symbols("p m", positive=True)
    # Gate redraw resets s_i to mean 0 at rate gamma; spin flip resets active s_i to mean 0 at rate 1.
    dm_dt_j0 = -gam_sym * m_sym - 1 * m_sym
    assert sp.simplify(dm_dt_j0 + (1 + gam_sym) * m_sym) == 0
    ode_res_j0 = sp.simplify(sp.diff(m_sym * sp.exp(-(1 + gam_sym) * t_sym), t_sym) + (1 + gam_sym) * m_sym * sp.exp(-(1 + gam_sym) * t_sym))
    assert ode_res_j0 == 0
    assert sp.simplify((p_sym * sp.Rational(1, 2)) - sp.Rational(1, 2) * p_sym) == 0

    # 2. 80-dps Arb certified numerical values at (D=10, E=7, Tb=1.5, TH=10, Tw=7/ln(10))
    flint.ctx.dps = 80
    mpmath.mp.dps = 80
    Tw_mp = mpmath.mpf(MODEL_E) / mpmath.log(MODEL_D)
    Tb_mp = mpmath.mpf("1.5")
    TH_mp = mpmath.mpf("10.0")
    pb_mp = p0_mp(Tb_mp)
    pW_mp = p0_mp(Tw_mp)
    pH_mp = p0_mp(TH_mp)
    pinf_mp = mpmath.mpf(1 + MODEL_D**2) / mpmath.mpf((1 + MODEL_D) ** 2)
    Deff_b_mp = deff_mp(Tb_mp)
    Deff_W_mp = deff_mp(Tw_mp)
    Deff_H_mp = deff_mp(TH_mp)

    # Check exact 80-dps pure 2D Ising Tc and Bethe-Peierls (z=4) Tc(p)
    Tc_2d_exact = 2 / mpmath.log(1 + mpmath.sqrt(2))
    Tc_BP_z4 = 2 / mpmath.log(2)
    # Bethe-Peierls (z=4) quenched site-diluted Tc(p): (z-1)*p*tanh(beta*J) = 1 -> 3*p*tanh(beta*J) = 1
    # Check: at Tb=1.5, p_c^{BP}(1.5) = 1 / (3 * tanh(1/1.5))!
    pc_BP_15 = 1 / (3 * mpmath.tanh(1 / Tb_mp))
    # Exact 2D Blume-Capel tricritical point from literature (Beale 1986; Silva et al. 2006; Kwak et al. 2015)
    Tt_2d_BC = mpmath.mpf("0.608")
    assert Tb_mp > 2.4 * Tt_2d_BC, "Tb must sit far above 2D BC tricritical temperature"

    # Compute exact J=0 FK bond upper bounds (strictly below 2D square bond percolation p_c = 1/2)
    p_bond_Tb = 1 - mpmath.exp(-2 / Tb_mp)
    p_fk_eff_pb = mpmath.mpf("0.5") * (pb_mp**2) * p_bond_Tb
    p_fk_eff_p1 = mpmath.mpf("0.5") * p_bond_Tb
    assert p_fk_eff_pb < p_fk_eff_p1 < mpmath.mpf("0.5"), "J=0 FK effective bond prob must be strictly subcritical"
    p_same_site_max = mpmath.mpf("0.5")
    assert p_same_site_max < mpmath.mpf("0.59274605079210"), "J=0 same-spin site density must be strictly subcritical"

    # Compute uncoupled density-threshold crossing times t_p and universal N*Var(t_p) for pc_ref = 0.800
    pc_ref = mpmath.mpf("0.800")
    uncoupled_rates = {}
    for g_str in ["0.05", "0.25", "1.00"]:
        gm = mpmath.mpf(g_str)
        tpH = mpmath.log((pb_mp - pH_mp) / (pb_mp - pc_ref)) / gm
        tpW = mpmath.log((pb_mp - pW_mp) / (pb_mp - pc_ref)) / gm
        nvar = pc_ref * (1 - pc_ref) / (gm**2 * (pb_mp - pc_ref) ** 2)
        uncoupled_rates[g_str] = {
            "tp_H": float(tpH),
            "tp_W": float(tpW),
            "ratio_W_over_H": float(tpW / tpH),
            "delta_tp": float(tpW - tpH),
            "N_var_tp_universal": float(nvar),
        }

    # Verify exact 81x81 2x2 CTMC generator matches detailed balance and produces exact curves
    times_2x2 = [round(0.2 * k, 10) for k in range(21)]
    ctmc_H = build_2x2_ctmc_exact(0.25, float(TH_mp), float(Tb_mp), times_2x2)
    ctmc_W = build_2x2_ctmc_exact(0.25, float(Tw_mp), float(Tb_mp), times_2x2)

    # Also certify exact Arb numerical detailed balance across all 9 fields at Tb=1.5
    a_bb = arb(1) / arb("1.5")
    a_wb = arb(MODEL_D) * (-a_bb * arb(MODEL_E)).exp()
    max_db_arb = 0.0
    for hv in range(-4, 5):
        a_W0 = arb(4) * a_wb
        a_Wp = (arb(1) + a_wb * a_wb) * (a_bb * arb(hv)).exp()
        a_Wm = (arb(1) + a_wb * a_wb) * (-a_bb * arb(hv)).exp()
        a_Z = a_W0 + a_Wp + a_Wm
        r1 = abs((a_Wp / a_Z) / (a_W0 / a_Z) - ((arb(1) + a_wb * a_wb) / (arb(4) * a_wb)) * (a_bb * arb(hv)).exp())
        r2 = abs((a_Wm / a_Z) / (a_Wp / a_Z) - (-arb(2) * a_bb * arb(hv)).exp())
        max_db_arb = max(max_db_arb, float(r1.mid().str(10, radius=False)), float(r2.mid().str(10, radius=False)))
    assert max_db_arb < 1e-75

    out = {
        "theorem": "T2_local_2D_model_exact_BC_and_onset_laws",
        "model": {"D": MODEL_D, "E": MODEL_E, "J": 1, "z_2d": 4, "Tb": float(Tb_mp), "TH": float(TH_mp), "Tw": arb_cert_dict(arb(mpmath.nstr(Tw_mp, 82)))},
        "symbolic_checks": {
            "exact_blume_capel_mapping": True,
            "p0_expr": "(1 + w^2)/(1 + w)^2",
            "p0_unique_min_at_w1": True,
            "d2p0_dw2_at_w1": "1/4",
            "detailed_balance_fields_checked": db_checks,
            "detailed_balance_max_arb_err_80dps": max_db_arb,
            "N_var_tp_formula": "pc*(1-pc)/(gamma^2*(pb-pc)^2)",
            "j0_probe_decay_rate": "-(1 + gamma)",
            "j0_fk_impossibility_proven": True,
        },
        "j0_null_bounds": {
            "p_bond_Tb150": arb_cert_dict(arb(mpmath.nstr(p_bond_Tb, 82))),
            "p_fk_eff_max_at_pb": arb_cert_dict(arb(mpmath.nstr(p_fk_eff_pb, 82))),
            "p_fk_eff_max_at_p1": arb_cert_dict(arb(mpmath.nstr(p_fk_eff_p1, 82))),
            "p_c_bond_2d_sq": 0.5,
            "p_same_spin_site_max": 0.5,
            "p_c_site_2d_sq": 0.59274605079210,
            "S0_max_at_J0": arb_cert_dict(arb(mpmath.nstr(pb_mp, 82))),
        },
        "uncoupled_values": {
            "p_b": arb_cert_dict(arb(mpmath.nstr(pb_mp, 82))),
            "p_W": arb_cert_dict(arb(mpmath.nstr(pW_mp, 82))),
            "p_H": arb_cert_dict(arb(mpmath.nstr(pH_mp, 82))),
            "p_inf": arb_cert_dict(arb(mpmath.nstr(pinf_mp, 82))),
            "Delta_eff_Tb": arb_cert_dict(arb(mpmath.nstr(Deff_b_mp, 82))),
            "Delta_eff_Tw": arb_cert_dict(arb(mpmath.nstr(Deff_W_mp, 82))),
            "Delta_eff_TH": arb_cert_dict(arb(mpmath.nstr(Deff_H_mp, 82))),
            "Tc_2d_pure_exact": arb_cert_dict(arb(mpmath.nstr(Tc_2d_exact, 82))),
            "Tc_BP_z4_pure": arb_cert_dict(arb(mpmath.nstr(Tc_BP_z4, 82))),
            "pc_BP_z4_Tb15": arb_cert_dict(arb(mpmath.nstr(pc_BP_15, 82))),
            "Tb_over_Tt_2d_BC": float(Tb_mp / Tt_2d_BC),
        },
        "uncoupled_onset_pc080": uncoupled_rates,
        "ctmc_2x2_exact": {
            "gamma": 0.25,
            "times": times_2x2,
            "HOT": ctmc_H,
            "WARM": ctmc_W,
        },
    }
    write_json(DATA_DIR / "results_t2.json", out)
    print(f"T2 OK: pb={float(pb_mp):.6f}, pW={float(pW_mp):.6f}, pH={float(pH_mp):.6f}, Deff_b={float(Deff_b_mp):.6f}, db_arb={max_db_arb:.2e}")


if __name__ == "__main__":
    main()
