#!/usr/bin/env python3
"""Theorem 5: Matched-experiment statistical design, sample-size / power certificates,
calibration-tolerance bounds, and physical platform timescale mapping for PC-1358.
"""
from __future__ import annotations

import mpmath  # type: ignore
import sympy as sp

from common import DATA_DIR, MODEL_D, MODEL_E, MODEL_TB, MODEL_TH, arb, arb_cert_dict, write_json


def mp_norm_ppf(q: mpmath.mpf) -> mpmath.mpf:
    # Phi(x) = 1/2 * erfc(-x / sqrt(2)) = q
    lo, hi = mpmath.mpf("-12"), mpmath.mpf("12")
    s2 = mpmath.sqrt(2)
    for _ in range(300):
        mid = (lo + hi) / 2
        cdf = mpmath.erfc(-mid / s2) / 2
        if cdf < q:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2


def p0_mp(T: mpmath.mpf) -> mpmath.mpf:
    w = mpmath.mpf(MODEL_D) * mpmath.exp(-mpmath.mpf(MODEL_E) / T)
    return (1 + w * w) / (1 + w) ** 2


def main() -> None:
    mpmath.mp.dps = 80
    # 1. Exact one-sided normal quantiles for alpha = 5-sigma, 3-sigma, 0.001 and power = 99%, 99.9%
    alpha_5s = mpmath.erfc(mpmath.mpf(5) / mpmath.sqrt(2)) / 2
    z_5s = mp_norm_ppf(1 - alpha_5s)
    assert abs(z_5s - 5) < mpmath.mpf("1e-70")
    z_99 = mp_norm_ppf(mpmath.mpf("0.99"))
    z_999 = mp_norm_ppf(mpmath.mpf("0.999"))
    z_001 = mp_norm_ppf(mpmath.mpf("0.999"))
    n_factor_5s_99 = (z_5s + z_99) ** 2
    n_factor_5s_999 = (z_5s + z_999) ** 2

    # 2. Symbolic Hoeffding single-pair separation & two-arm Welch sample-size theorem
    mu_d, sigma_d, M_sym, B_sym, eps_sym, tau_r = sp.symbols(
        "mu_d sigma_d M B eps tau_r", positive=True
    )
    # Two-arm variance with readout noise sigma_r per replicate: Var(bar_tW - bar_tH) = (2/M)*(sigma_t^2 + sigma_r^2)
    # Required replicates per arm M >= 2*(z_a + z_b)^2 * (sigma_t^2 + sigma_r^2) / (Delta_mu - delta_sys)^2
    # Exact Hoeffding bound for bounded crossing-time difference D_k in [-B, B]:
    #   P(bar_D <= 0) <= exp(-M * mu_d^2 / (2 * B^2))
    hoeff_expr = sp.exp(-M_sym * mu_d**2 / (2 * B_sym**2))
    M_hoeff = sp.solve(sp.Eq(hoeff_expr, eps_sym), M_sym)[0]
    assert sp.simplify(M_hoeff - 2 * B_sym**2 * sp.log(1 / eps_sym) / mu_d**2) == 0

    # 3. Exact initial-temperature mismatch & bath-temperature mismatch sensitivities (uncoupled model!)
    # t_p(T0, Tb) = (1/gamma) ln((pb(Tb) - p0(T0)) / (pb(Tb) - pc))
    T_sym = sp.symbols("T", positive=True)
    w_s = MODEL_D * sp.exp(-MODEL_E / T_sym)
    p0_s = (1 + w_s**2) / (1 + w_s) ** 2
    dp0_dT = sp.simplify(sp.diff(p0_s, T_sym))
    Tw_mp = mpmath.mpf(MODEL_E) / mpmath.log(MODEL_D)
    Tb_mp = mpmath.mpf("1.5")
    TH_mp = mpmath.mpf("10.0")
    pc_mp = mpmath.mpf("0.800")
    pb_mp = p0_mp(Tb_mp)
    pW_mp = p0_mp(Tw_mp)
    pH_mp = p0_mp(TH_mp)

    # First derivative dp0/dT at Tw is IDENTICALLY zero (quadratic minimum!); curvature d2p0/dT2 > 0!
    dp0_Tw = mpmath.diff(p0_mp, Tw_mp)
    d2p0_Tw = mpmath.diff(p0_mp, Tw_mp, 2)
    dp0_TH = mpmath.diff(p0_mp, TH_mp)
    dp0_Tb = mpmath.diff(p0_mp, Tb_mp)
    assert abs(dp0_Tw) < mpmath.mpf("1e-75")
    assert d2p0_Tw > 0

    # Sensitivity of dimensionless onset u_p = gamma * t_p to fractional errors in (TH, TW, Tb)
    # du_p/dp0 = -1/(pb - p0); du_p/dpb = 1/(pb - p0) - 1/(pb - pc) = -(pc - p0)/((pb - p0)(pb - pc))
    sens_TH = abs(-1 / (pb_mp - pH_mp) * dp0_TH * TH_mp)  # |d(u_H) / d(ln TH)|
    sens_TW_quad = abs(-1 / (pb_mp - pW_mp) * (mpmath.mpf("0.5") * d2p0_Tw * Tw_mp**2))  # coeff of (dTW/TW)^2
    sens_Tb_H = abs(-(pc_mp - pH_mp) / ((pb_mp - pH_mp) * (pb_mp - pc_mp)) * dp0_Tb * Tb_mp)
    sens_Tb_W = abs(-(pc_mp - pW_mp) / ((pb_mp - pW_mp) * (pb_mp - pc_mp)) * dp0_Tb * Tb_mp)
    # Differential bath mismatch sensitivity (same-bath matched shift cancels mostly, unmatched shifts by diff):
    diff_sens_Tb = abs(sens_Tb_W - sens_Tb_H)
    uW_m_uH = mpmath.log((pb_mp - pW_mp) / (pb_mp - pH_mp))

    # Max tolerable fractional bath-temp shift between the two sample chambers before losing 10% of signal:
    max_unmatched_dTb_frac = (mpmath.mpf("0.10") * uW_m_uH) / max(sens_Tb_W, sens_Tb_H)
    max_matched_dTb_frac = (mpmath.mpf("0.10") * uW_m_uH) / diff_sens_Tb
    max_dTH_frac_10pct = (mpmath.mpf("0.10") * uW_m_uH) / sens_TH

    # 4. Exact Gaussian two-arm sample-size table using universal uncoupled variance N*Var(u_p) = pc*(1-pc)/(pb-pc)^2
    nvar_u = pc_mp * (1 - pc_mp) / (pb_mp - pc_mp) ** 2
    sample_size_table = []
    for L in [16, 24, 32, 48, 64]:
        N = L * L
        var_u = nvar_u / N
        # Include readout jitter sigma_read_u = 0.05 (5% of switching time scale 1/gamma)
        var_tot = var_u + mpmath.mpf("0.05") ** 2
        # Required M per arm for 5-sigma discovery at 99% power (using 90% of nominal Delta u for sys margin)
        eff_gap = mpmath.mpf("0.90") * uW_m_uH
        M_5s_99 = 2 * n_factor_5s_99 * var_tot / (eff_gap**2)
        # Single-replicate failure prob P(u_H >= u_W) under Gaussian approx
        z_single = uW_m_uH / mpmath.sqrt(2 * var_tot)
        p_fail_single = mpmath.erfc(z_single / mpmath.sqrt(2)) / 2
        # Single-replicate failure prob WITHOUT readout jitter
        z_ideal = uW_m_uH / mpmath.sqrt(2 * var_u)
        p_fail_ideal = mpmath.erfc(z_ideal / mpmath.sqrt(2)) / 2
        sample_size_table.append({
            "L": L,
            "N": N,
            "std_u_ideal": float(mpmath.sqrt(var_u)),
            "std_u_with_readout_005": float(mpmath.sqrt(var_tot)),
            "p_fail_single_ideal": float(p_fail_ideal),
            "p_fail_single_with_readout_005": float(p_fail_single),
            "M_per_arm_5s_99pow_with_readout": int(mpmath.ceil(M_5s_99)),
        })

    # 5. Distribution-free Hoeffding certificate example (N=1024, B=2.0 in u=gamma*t, eps=1e-3)
    M_hoeff_1e3 = int(mpmath.ceil(2 * mpmath.mpf("2.0") ** 2 * mpmath.log(1000) / (uW_m_uH**2)))

    # 6. Experimental platform feasibility table (strictly tagged as design estimates, NOT completed experiments!)
    platforms = [
        {
            "name": "Programmable CMOS p-bit array (ref: arXiv:2606.25313)",
            "kind": "hardware_emulator_not_thermal_material",
            "typical_N": "up to 10^6 (L=64 uses 4,096)",
            "spin_flip_time_s": 1e-9,
            "illustrative_gamma_tau_q": "< 1e-3 (digital instant quench)",
            "estimated_time_per_replicate_at_g025": "~1e-7 s (10^6 updates/s per spin-equivalent)",
            "status": "feasible_for_exact_hardware_emulation; no Mpemba onset run reported in arXiv:2606.25313",
        },
        {
            "name": "Optically trapped 2D colloidal array with switchable conformational/binding gate",
            "kind": "classical_soft_matter_proposal",
            "typical_N": "10^2 - 10^3 (L=16-32)",
            "spin_flip_time_s": 0.1,
            "illustrative_gamma_tau_q": "1e-3 - 1e-2 (electronic/laser bath switch < 10 ms vs 1/gamma ~ 2 s)",
            "estimated_time_per_replicate_at_g025": "~10 s (full microscopy S(0,t) and U4(t) observable)",
            "status": "not_yet_performed; Kumar-Bechhoefer 2020 demonstrated 1D double-well colloid without phase transition",
        },
        {
            "name": "Fe(II) spin-crossover molecular magnet with Ising exchange",
            "kind": "condensed_matter_candidate",
            "typical_N": "> 10^15 (macroscopic crystal)",
            "spin_flip_time_s": 1e-12,
            "illustrative_gamma_tau_q": "requires ps-ns optical/laser T-jump if 1/gamma ~ ns-us; slow DSC (tau_q ~ 1 s) FAILS Theorem 4",
            "estimated_time_per_replicate_at_g025": "~1e-9 - 1e-6 s (pump-probe XRD/MOKE/susceptibility)",
            "status": "not_yet_performed; illustrates exact role of Theorem 4 quench-lag threshold",
        },
        {
            "name": "Nuclear spin / trapped-ion / Rydberg platforms (refs: arXiv:2509.13451, PRL 133 010402, Nat Commun 16 301)",
            "kind": "quantum_mpemba_distinct_observable",
            "typical_N": "1 - 10^4 spins",
            "spin_flip_time_s": 1e-5,
            "illustrative_gamma_tau_q": "unitary/Floquet quench",
            "estimated_time_per_replicate_at_g025": "ms - s",
            "status": "quantum late-time symmetry restoration observed; classical 2nd-order instability onset NOT observed",
        },
    ]

    out = {
        "theorem": "T5_matched_experiment_power_and_platform_feasibility",
        "quantiles_80dps": {
            "alpha_5sigma_one_sided": float(alpha_5s),
            "z_5sigma": arb_cert_dict(arb(mpmath.nstr(z_5s, 82))),
            "z_99": arb_cert_dict(arb(mpmath.nstr(z_99, 82))),
            "z_999": arb_cert_dict(arb(mpmath.nstr(z_999, 82))),
            "n_factor_5s_99": arb_cert_dict(arb(mpmath.nstr(n_factor_5s_99, 82))),
            "n_factor_5s_999": arb_cert_dict(arb(mpmath.nstr(n_factor_5s_999, 82))),
        },
        "calibration_sensitivities_uncoupled_pc080": {
            "delta_u_nominal": float(uW_m_uH),
            "dp0_dT_at_Tw": float(dp0_Tw),
            "d2p0_dT2_at_Tw": float(d2p0_Tw),
            "sens_ln_TH": float(sens_TH),
            "sens_quad_TW": float(sens_TW_quad),
            "sens_ln_Tb_H": float(sens_Tb_H),
            "sens_ln_Tb_W": float(sens_Tb_W),
            "diff_sens_ln_Tb": float(diff_sens_Tb),
            "max_unmatched_dTb_frac_10pct": float(max_unmatched_dTb_frac),
            "max_matched_dTb_frac_10pct": float(max_matched_dTb_frac),
            "max_dTH_frac_10pct": float(max_dTH_frac_10pct),
        },
        "sample_size_table_uncoupled": sample_size_table,
        "hoeffding_M_per_arm_B2_eps1e3": M_hoeff_1e3,
        "platform_estimates": platforms,
        "experimental_claim_scope": (
            "Design and feasibility analysis only. No new laboratory physical experiment was performed; "
            "the experimental observation of classical Mpemba ordering of finite instability onset across "
            "a second-order phase transition remains open."
        ),
    }
    write_json(DATA_DIR / "results_t5.json", out)
    print(f"T5 OK: delta_u={float(uW_m_uH):.6f}, n_factor_5s_99={float(n_factor_5s_99):.6f}, max_unmatched_dTb={float(max_unmatched_dTb_frac):.4f}, M_hoeff={M_hoeff_1e3}")


if __name__ == "__main__":
    main()
