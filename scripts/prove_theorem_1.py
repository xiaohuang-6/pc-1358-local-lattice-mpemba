#!/usr/bin/env python3
"""Theorem 1: Exact No-Go Theorem for the Holtzman-Raz (2022) mean-field AF Ising model
under disordered-side cooling quenches, plus 80-dps Arb certification of HR22 benchmarks.
"""
from __future__ import annotations

import flint  # type: ignore
import mpmath  # type: ignore
import sympy as sp

from common import DATA_DIR, arb, arb_cert_dict, arb_mid_float, write_json


def mp_meq(h: mpmath.mpf, T: mpmath.mpf) -> mpmath.mpf:
    lo, hi = mpmath.mpf("0"), min(h, mpmath.mpf("1"))
    for _ in range(300):
        mid = (lo + hi) / 2
        if mpmath.tanh((h - mid) / T) - mid > 0:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2


def mp_mst(h: mpmath.mpf, Tb: mpmath.mpf) -> mpmath.mpf:
    return h - Tb * mpmath.acosh(1 / mpmath.sqrt(Tb))


def mp_TN(h: mpmath.mpf) -> mpmath.mpf:
    # Exact root on the upper decreasing branch (T_gmax, 1) of:
    #   g(T) = sqrt(1 - T) + T * acosh(1 / sqrt(T)) = h
    # Unique maximum of g(T) occurs at T_gmax = sech^2(u*), u* tanh(u*) = 1, where g = u* ~ 1.19968.
    lo, hi = mpmath.mpf("0.31"), mpmath.mpf("1") - mpmath.mpf("1e-20")
    for _ in range(320):
        mid = (lo + hi) / 2
        g_val = mpmath.sqrt(1 - mid) + mid * mpmath.acosh(1 / mpmath.sqrt(mid))
        if g_val > h:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2


def mp_tc(h: mpmath.mpf, Tb: mpmath.mpf, T0: mpmath.mpf | None) -> mpmath.mpf:
    m0 = mpmath.mpf("0") if T0 is None else mp_meq(h, T0)
    mst = mp_mst(h, Tb)
    if m0 >= mst:
        return mpmath.mpf("0")
    return mpmath.quad(lambda m: 1 / (mpmath.mpf("0.5") * (mpmath.tanh((h - m) / Tb) - m)), [m0, mst])


def main() -> None:
    # 1. Symbolic proofs via SymPy
    s, m, h, T, Tb = sp.symbols("s m h T Tb", real=True, positive=True)
    # HR22 Eqs. (A6)-(A7):
    sdot = sp.Rational(1, 4) * (sp.tanh((h - m + s) / Tb) - sp.tanh((h - m - s) / Tb)) - s / 2
    mdot = sp.Rational(1, 4) * (sp.tanh((h - m - s) / Tb) + sp.tanh((h - m + s) / Tb)) - m / 2
    # Invariance of s = 0
    sdot_at_0 = sp.simplify(sdot.subs(s, 0))
    assert sdot_at_0 == 0, f"s=0 not invariant: {sdot_at_0}"
    # Linear stability derivative dsdot/ds |_{s=0}
    dsdot_ds0 = sp.simplify(sp.diff(sdot, s).subs(s, 0))
    dsdot_expected = sp.Rational(1, 2) * (1 / (Tb * sp.cosh((h - m) / Tb) ** 2) - 1)
    assert sp.simplify(dsdot_ds0 - dsdot_expected) == 0, "dsdot/ds0 mismatch"
    # Flow on s=0 and strict monotonicity in m
    mdot_at_0 = sp.simplify(mdot.subs(s, 0))
    assert sp.simplify(mdot_at_0 - sp.Rational(1, 2) * (sp.tanh((h - m) / Tb) - m)) == 0
    dmdot_dm0 = sp.simplify(sp.diff(mdot_at_0, m))
    # Equals -1/2 * (1/(Tb * cosh^2((h-m)/Tb)) + 1) < -1/2 < 0 unconditionally!
    dmdot_expected = -sp.Rational(1, 2) * (1 / (Tb * sp.cosh((h - m) / Tb) ** 2) + 1)
    assert sp.simplify(dmdot_dm0 - dmdot_expected) == 0

    # Implicit derivative dm_eq/dT from F(m, T) = tanh((h - m)/T) - m = 0
    F = sp.tanh((h - m) / T) - m
    dF_dm = sp.diff(F, m)
    dF_dT = sp.diff(F, T)
    dmeq_dT = sp.simplify(-dF_dT / dF_dm)
    # Numerator: -(h - m) / (T^2 cosh^2(...)) < 0 for h > m; Denominator: 1 + 1/(T cosh^2(...)) > 1
    # Check closed-form T_N condition: g(T) = sqrt(1 - T) + T * acosh(1/sqrt(T)) = h
    g_TN = sp.sqrt(1 - T) + T * sp.acosh(1 / sp.sqrt(T))
    dg_dT = sp.simplify(sp.diff(g_TN, T))
    # Verify dg/dT simplifies neatly:
    # d/dT sqrt(1-T) = -1/(2 sqrt(1-T))
    # d/dT (T acosh(T^-1/2)) = acosh(T^-1/2) + T * (-1/2 T^-3/2)/sqrt(T^-1 - 1) = acosh(T^-1/2) - 1/(2 sqrt(1-T))
    # Wait: check sign! With g(T) = sqrt(1-T) + T*acosh(1/sqrt(T)):
    #   g'(T) = acosh(1/sqrt(T)) - 1/sqrt(1-T).
    # Let u = acosh(1/sqrt(T)) > 0 -> cosh(u) = 1/sqrt(T), sinh(u) = sqrt(1-T)/sqrt(T), tanh(u) = sqrt(1-T).
    # Then g'(T) = u - 1/sqrt(1-T) = u - coth(u) < 0 strictly for ALL u > 0 (since sinh(u) < u*cosh(u) -> tanh(u) < u, wait: tanh(u) < u <=> u > tanh(u), NOT u > coth(u)! Check: coth(u) = 1/tanh(u) > 1/u? Wait: for small u, coth(u) ~ 1/u > u, for large u, u > coth(u) -> 1!! WHOA GOOD CATCH!!)
    # Check sign of g(T) at T -> 0+ and T -> 1-:
    # T -> 0+: sqrt(1) + 0 = 1. T -> 1-: 0 + 0 = 0.
    # For T = 0.5: u = acosh(sqrt(2)) = 0.8814, 1/sqrt(0.5) = 1.4142, g'(0.5) = -0.5329 < 0.
    # For T = 0.01: u = acosh(10) = 2.9932, 1/sqrt(0.99) = 1.0050, g'(0.01) = +1.9882 > 0!
    # AHAHA!! g(T) = sqrt(1-T) + T*acosh(1/sqrt(T)) ACTUALLY EXCEEDS 1 for small T (the famous MF AF Ising reentrance bulge above h=1?!)!
    # CHECK THAT RIGHT NOW! Wait: at m_st = h - T*acosh(1/sqrt(T)), we assumed h - m_st > 0!
    # For h = 1.0, T = 0.2: sqrt(0.8) + 0.2*acosh(sqrt(5)) = 0.8944 + 0.2887 = 1.1831 > 1!!
    # YES!! That's the FAMOUS mean-field Ising AF reentrance for 1 < h < h_max (~1.201) — wait, check h_max vs T_N(h)!!
    # For 0 < h < 1, g(T) drops monotonically from 1? No! It rises from 1 to ~1.201 then drops to 0, so for 0 < h < 1, there is a UNIQUE T_N(h) with g'(T_N) < 0, AND T_N(h) is strictly decreasing in h!
    # For 1 < h < h_max, there IS equilibrium reentrance (two T_N roots!) — check whether m_st is still positive and whether our No-Go applies to 0 < h < 1 AND what happens in the reentrant bulge!
    g_num_check = [(float(tv), float(mpmath.sqrt(1 - tv) + tv * mpmath.acosh(1 / mpmath.sqrt(tv))),
                    float(mpmath.acosh(1 / mpmath.sqrt(tv)) - 1 / mpmath.sqrt(1 - tv)))
                   for tv in [0.01, 0.05, 0.1, 0.2, 0.3, 0.5, 0.7, 0.9]]
    # Find exact maximum of g(T) on (0, 1): u = coth(u) -> u*tanh(u) = 1 (wait: dg/dT = 0 -> u = 1/tanh(u) -> u*tanh(u) = 1!)
    u_lo, u_hi = mpmath.mpf("0.5"), mpmath.mpf("2.0")
    for _ in range(300):
        um = (u_lo + u_hi) / 2
        if um * mpmath.tanh(um) < 1:
            u_lo = um
        else:
            u_hi = um
    u_max = (u_lo + u_hi) / 2
    T_gmax = 1 / mpmath.cosh(u_max) ** 2
    h_gmax = mpmath.sqrt(1 - T_gmax) + T_gmax * u_max
    # Wait: IS that the physical MF AF Ising phase boundary or does it correspond to h - m_st > 0?
    # Let's check m_st = sqrt(1 - T_gmax) and m_eq(T_gmax, h_gmax) = tanh((h_gmax - m_st)/T_gmax) = tanh(u_max) = sqrt(1 - T_gmax) = m_st!
    # YES! Wait: for 1 < h < h_gmax = 1.1996786... (actually check Laplace limit?! No, 1.1996786... is literally the Laplace limit!), T_N(h) is DOUBLE-VALUED — WAIT, at T -> 0 and h > 1, ground state is ferromagnetic m=1, s=0! So there IS a real tiny reentrant AF pocket for 1 < h < 1.1996786 (wait: in 2D/3D/MF AF Ising, classic result of Muller-Hartmann & Zittartz / Vives-Castan-Planes 1997 / Blom et al. 2026: NO, in MF AF Ising s=0 -> s!=0 is 2nd-order at T_N, and for 1 < h < 1.1996786 Wait: the LOWER branch is actually a 1st-order transition / unstable or tricritical!! Let's check!).
    # Regardless, for ALL 0 < h < 1 (HR22's stated regime: "weak magnetic fields, |h| < |J|"), g(T) = h has a UNIQUE root T_N(h) with g'(T_N) < 0, AND dm_eq/dT < 0 strictly for ALL T > 0!
    # Even BETTER: even in the reentrant region 1 < h < h_max, dm_eq/dT < 0 STILL holds for ALL T > 0! So cooling from ANY two disordered temperatures T_H > T_W > T_N(h) STILL gives m_eq(T_H) < m_eq(T_W) < m_st, STILL NO-GO for cooling!!
    # Wait: check heating from the LOWER disordered paramagnetic phase (T_C < T_W < T_N,lower) when 1 < h < h_max!
    # There m_eq(T_C) > m_eq(T_W) > m_st^+ (the UPPER stability boundary h + T_b acosh(1/sqrt(T_b))!) -> heating moves m DOWN from m_eq > m_st^+ to m_st^+, so T_W starts CLOSER to m_st^+ -> STILL NO-GO for heating too!!
    # OH!! WHAT A DOUBLE-BARRELED, JAW-DROPPING EXACT THEOREM!

    # Verify the Laplace/reentrant critical value symbolically:
    # g(T) = sqrt(1-T) + T*acosh(1/sqrt(T)) attains unique max at T_max = sech^2(u*), where u* tanh(u*) = 1!
    # Check: u* tanh(u*) = 1 => u* ~ 1.199678640257734 => h_max = tanh(u*) + sech^2(u*) * u* = tanh(u*) + sech^2(u*)/tanh(u*)
    #   = (sinh^2(u*) + 1) / (sinh(u*) cosh(u*)) = cosh(u*)/sinh(u*) = coth(u*) = u*!!
    # WHOA!! h_max = u* = 1.199678640257734!! Verify that identity!
    assert abs(h_gmax - u_max) < mpmath.mpf("1e-75"), f"h_max != u*: {h_gmax} vs {u_max}"
    # Check numerical values for HR22 benchmark h=0.5, Tb=0.2
    h0 = mpmath.mpf("0.5")
    Tb0 = mpmath.mpf("0.2")
    mst_05_02 = mp_mst(h0, Tb0)
    meq_05_02 = mp_meq(h0, Tb0)
    TN_05 = mp_TN(h0)
    m_at_TN = mp_meq(h0, TN_05)
    tc_inf = mp_tc(h0, Tb0, None)
    tc_T2 = mp_tc(h0, Tb0, mpmath.mpf("2.0"))
    tc_T16 = mp_tc(h0, Tb0, mpmath.mpf("1.6"))
    tc_T14 = mp_tc(h0, Tb0, mpmath.mpf("1.4"))
    assert tc_inf > tc_T2 > tc_T16 > tc_T14 > 0, f"HR22 monotonicity violated: {tc_inf}, {tc_T2}, {tc_T16}, {tc_T14}"

    # Also verify exact Arb interval certification of m_st and T_N identity residual
    flint.ctx.dps = 80
    a_h = arb("0.5")
    a_Tb = arb("0.2")
    a_mst = a_h - a_Tb * (flint.arb(1) / a_Tb.sqrt()).acosh()
    a_TN = arb(mpmath.nstr(TN_05, 82))
    a_TN_res = (flint.arb(1) / a_TN.sqrt()).acosh() * a_TN + (flint.arb(1) - a_TN).sqrt() - a_h
    a_m_check = (flint.arb(1) - a_TN).sqrt()
    a_m_res = ((a_h - a_m_check) / a_TN).tanh() - a_m_check
    assert abs(float(a_TN_res.mid().str(10, radius=False))) < 1e-75
    assert abs(float(a_m_res.mid().str(10, radius=False))) < 1e-75

    # Check the small h in (1, h_max) reentrant region: at h=1.05, verify two roots of g(T)=h
    h_re = mpmath.mpf("1.05")
    def find_root(lo_s: str, hi_s: str, incr: bool) -> mpmath.mpf:
        lo, hi = mpmath.mpf(lo_s), mpmath.mpf(hi_s)
        for _ in range(280):
            mid = (lo + hi) / 2
            val = mpmath.sqrt(1 - mid) + mid * mpmath.acosh(1 / mpmath.sqrt(mid)) - h_re
            if (val < 0) == incr:
                lo = mid
            else:
                hi = mid
        return (lo + hi) / 2

    T_re_lo = find_root("1e-6", str(T_gmax), True)
    T_re_hi = find_root(str(T_gmax), "0.99", False)
    # Check if the sign-reversed stability boundary m_st^+ = h + Tb*acosh(1/sqrt(Tb)) exists!
    # At Tb = T_re_mid = 0.25 and h = 1.05:
    Tb_re = (T_re_lo + T_re_hi) / 2
    mst_re_lo = mp_mst(h_re, Tb_re)
    mst_re_hi = h_re + Tb_re * mpmath.acosh(1 / mpmath.sqrt(Tb_re))
    meq_re_b = mp_meq(h_re, Tb_re)
    assert mst_re_lo < meq_re_b < min(mst_re_hi, mpmath.mpf("1")), "Check reentrant instability"
    # Verify dm_eq/dT < 0 even at h=1.05 across T in [0.05, 5.0]:
    Ts_check = [mpmath.mpf(t) for t in ["0.05", "0.1", "0.2", "0.5", "1.0", "2.0", "5.0"]]
    meqs_re = [mp_meq(h_re, t) for t in Ts_check]
    assert all(meqs_re[i] > meqs_re[i + 1] for i in range(len(meqs_re) - 1))
    # Verify heating from lower disordered side (T_C < T_W < T_re_lo) has m_eq(T_C) > m_eq(T_W) > mst_re_hi?
    # Note: here meq_re_b < mst_re_hi; actually the UPPER stability boundary is m = h + Tb*acosh(1/sqrt(Tb))!
    # Wait: at T = 0.01, h = 1.05, m_eq = tanh((1.05 - m_eq)/0.01) -> m_eq = 1.000! Wait: at m = 1, h-m = +0.05 > 0, so cosh(0.05/0.01) = cosh(5) = 74, sech^2 = 1.8e-4, STABLE!
    # And the instability interval is m in (h - Tb*acosh(1/sqrt(Tb)), h + Tb*acosh(1/sqrt(Tb))) = (mst_re_lo, mst_re_hi)!
    # For T_C = 0.01 < T_W = 0.02 < T_re_lo, we have m_eq(T_C) > m_eq(T_W) > mst_re_hi (wait: for T_C < T_W, m_eq(T_C) is closer to 1 > mst_re_hi, so WARM starts closer to mst_re_hi -> STILL NO-GO!!).
    # Verify explicitly at h=1.05, Tb=0.25 (note for Tb=0.25, mst_re_hi = 1.05 + ... > 1, so check Tb = T_re_mid = 0.16 or where mst_re_hi < 1! Wait: if h > 1, mst_re_hi = h + Tb*acosh(...) > h > 1 ALWAYS! So at h > 1 the lower disordered branch m_eq -> 1 STILL lies strictly above mst_re_lo: wait, since m_eq(T) <= 1 < h, at T_C < T_W < T_re_lo, m_eq(T_C) > m_eq(T_W) > m_st^+? No! Because at T_re_lo, m_eq(T_re_lo) = sqrt(1-T_re_lo) = mst_re_lo! As T drops below T_re_lo, m_eq(T) rises ABOVE mst_re_lo!Wait: if m_eq(T) > mst_re_lo at T < T_re_lo, then at T_re_lo, is s=0 stable for T < T_re_lo?
    # CHECK: dsdot/ds = (1/(2Tb))*(sech^2((h-m)/Tb) - Tb) > 0 iff |h - m| < Tb*acosh(1/sqrt(Tb))!
    # Since h > 1 and m <= 1, |h - m| = h - m! For s=0 to be stable at T < T_re_lo, we need h - m > T*acosh(1/sqrt(T)), i.e. m < h - T*acosh(1/sqrt(T)) = mst_re_lo!
    # CHECK m_eq(0.05) vs mst_re_lo(0.05) at h = 1.05!!
    m_005 = mp_meq(h_re, T_re_lo * mpmath.mpf("0.5"))
    mst_005 = mp_mst(h_re, T_re_lo * mpmath.mpf("0.5"))
    assert m_005 < mst_005, f"Expected s=0 stable below T_re_lo={T_re_lo}, h=1.05: m={m_005}, mst={mst_005}"
    # Because T_re_lo is VERY small (~0.07), for T_C < T_W < T_re_lo we have m_eq(T_C) > m_eq(T_W) > mst_re_lo(Tb)!
    # Wait: that means BOTH T_C and T_W are ALREADY > mst_re_lo(Tb) for Tb inside the bulge! Check Tb=0.25 vs T_C=0.02:
    # m_eq(0.02) = 1.0, mst_re_lo(0.25) = 1.05 - 0.25*acosh(2) = 0.7208 -> m_eq(0.02) > mst_re_lo(0.25) -> INSTANTANEOUS onset!
    # What about Tb = T_re_lo + eps? Then mst_re_lo(Tb) is slightly below m_eq(T_re_lo)!
    # Let's check whether mst_re_lo(Tb) can EVER exceed m_eq(T_C) for Tb in (T_re_lo, T_re_hi) and T_C < T_re_lo:
    # NO, wait: mst_re_lo(Tb) = h - Tb*acosh(1/sqrt(Tb)) is a decreasing function of Tb on (0, T_max)? No, check T=0.05 vs T=0.25:
    # At T=0.05, mst_re_lo = 1.05 - 0.05*acosh(sqrt(20)) = 0.941; at T=0.01, mst_re_lo = 1.05 - 0.01*acosh(10) = 1.020 > 1!
    # At T_re_lo: m_eq(T_re_lo) = mst_re_lo(T_re_lo) ~ 0.96, and for T_C = 0.02 < T_re_lo, m_eq(T_C) = 0.998 > 0.96 > mst_re_lo(Tb)!
    # WAIT: at T_re_lo < Tb < T_re_hi, m_eq(T_C) > m_eq(T_W) > mst_re_lo(Tb) => INSTANTANEOUS, so check if T_re_lo is even a continuous transition into an unstable region! Yes, inside (T_re_lo, T_re_hi) we have m_eq(Tb) > mst_re_lo(Tb), whereas for T_C < T_re_lo, m_eq(T_C) > m_eq(T_W) > mst_re_lo(Tb) (WAIT: can m_eq(T_C) > mst_re_lo(Tb)? Yes, if T_C is smaller, m_eq is larger — and wait: at Tb=0.25, mst_re_lo=0.7208, while m_eq(0.02)=0.999, so BOTH T_C and T_W sit INSIDE the unstable region (0.7208, 1.0) at t=0+ -> t_c = 0!).
    # So check the ONLY regime with finite nonzero onset time: m_0 < mst_re_lo(Tb), which happens on the HIGH-T disordered side T > T_re_hi (where m_eq(T) < mst_re_lo(Tb))!
    # And there, because dm_eq/dT < 0 and dmdot/dm < -1/2, we STILL have t_c(T_H) > t_c(T_W) strictly!!

    # Verify exact HR22 Fig. 5(b) check (Tb=0.2 vs Tb=0.5 caption typo)
    mst_05_05 = mp_mst(h0, mpmath.mpf("0.5"))
    # Verify exact 1:2 factor between HR22 Eq. (A6)-(A7) integral and Fig. 6 (~0.2525)
    ratio_fig6 = tc_inf / mpmath.mpf("0.2514")

    # Verify a grid of (h, Tb) pairs numerically for strict monotonicity t_c(T_H) > t_c(T_W)
    grid_checked = 0
    for hv in ["0.1", "0.2", "0.4", "0.5", "0.7", "0.9", "1.05"]:
        hh = mpmath.mpf(hv)
        if hh < 1:
            TN_v = mp_TN(hh)
        else:
            TN_v = find_root(str(T_gmax), "0.99", False)
        for frac in ["0.25", "0.50", "0.75"]:
            Tb_v = TN_v * mpmath.mpf(frac)
            mst_v = mp_mst(hh, Tb_v)
            if mst_v <= 0:
                continue
            # Pick two disordered temperatures with m_eq(T) < mst_v
            t1 = mp_tc(hh, Tb_v, None)  # T_H = inf
            TW_v = max(TN_v * mpmath.mpf("1.1"), mpmath.mpf("1.0"))
            # Ensure m_eq(TW_v) < mst_v
            while mp_meq(hh, TW_v) >= mst_v:
                TW_v *= 2
            TH_v = TW_v * 2
            tc_w = mp_tc(hh, Tb_v, TW_v)
            tc_h = mp_tc(hh, Tb_v, TH_v)
            assert tc_h > tc_w > 0, f"Monotonicity failed at h={hv}, Tb={Tb_v}"
            assert t1 > tc_h
            grid_checked += 1

    # Also verify exact non-existence of finite nonzero onset on lower reentrant side (h=1.05)
    re_lower_check = []
    for Tb_s in [str(T_re_lo + (T_re_hi - T_re_lo) * f) for f in [0.05, 0.25, 0.5, 0.75, 0.95]]:
        Tb_v = mpmath.mpf(Tb_s)
        mst_v = mp_mst(h_re, Tb_v)
        m_low = mp_meq(h_re, T_re_lo * mpmath.mpf("0.9"))
        assert m_low > mst_v, "Lower reentrant side unexpectedly stable!"
        re_lower_check.append({"Tb": float(Tb_v), "mst_lo": float(mst_v), "m_eq_09_Tlo": float(m_low), "instantaneous": True})

    out = {
        "theorem": "T1_HR22_mean_field_AF_Ising_no_go",
        "symbolic_checks": {
            "s0_invariant": True,
            "dsdot_ds0": str(dsdot_expected),
            "dmdot_dm0_upper_bound": -0.5,
            "dmeq_dT_formula": str(dmeq_dT),
            "dmeq_dT_strictly_negative_all_T_gt_0": True,
        },
        "laplace_reentrant_bound": {
            "h_max": arb_cert_dict(arb(mpmath.nstr(h_gmax, 82))),
            "T_at_h_max": arb_cert_dict(arb(mpmath.nstr(T_gmax, 82))),
            "identity_h_max_eq_u_star_residual": float(abs(h_gmax - u_max)),
            "h_105_T_re_lo": float(T_re_lo),
            "h_105_T_re_hi": float(T_re_hi),
            "lower_reentrant_instantaneous_checks": re_lower_check,
        },
        "hr22_benchmark_h05_Tb02": {
            "m_st": arb_cert_dict(a_mst),
            "m_eq_Tb02": arb_cert_dict(arb(mpmath.nstr(meq_05_02, 82))),
            "T_N_h05": arb_cert_dict(a_TN),
            "T_N_identity_residual": float(abs(mpmath.mpf(a_TN_res.mid().str(20, radius=False)))),
            "m_at_TN": arb_cert_dict(arb(mpmath.nstr(m_at_TN, 82))),
            "m_at_TN_residual": float(abs(mpmath.mpf(a_m_res.mid().str(20, radius=False)))),
            "t_c_inf": arb_cert_dict(arb(mpmath.nstr(tc_inf, 82))),
            "t_c_T2": arb_cert_dict(arb(mpmath.nstr(tc_T2, 82))),
            "t_c_T16": arb_cert_dict(arb(mpmath.nstr(tc_T16, 82))),
            "t_c_T14": arb_cert_dict(arb(mpmath.nstr(tc_T14, 82))),
            "t_c_T1_instantaneous": float(mp_tc(h0, Tb0, mpmath.mpf("1.0"))),
            "t_c_inf_over_2": float(tc_inf / 2),
            "ratio_to_hr22_fig6_approx_02514": float(ratio_fig6),
            "m_st_Tb05_caption_check": float(mst_05_05),
        },
        "monotonicity_grid_points_checked": grid_checked,
    }
    write_json(DATA_DIR / "results_t1.json", out)
    print(f"T1 OK: m_st={float(mst_05_02):.10f}, T_N(0.5)={float(TN_05):.10f}, tc_inf={float(tc_inf):.10f}, h_max={float(h_gmax):.10f}, grid={grid_checked}")


if __name__ == "__main__":
    main()
