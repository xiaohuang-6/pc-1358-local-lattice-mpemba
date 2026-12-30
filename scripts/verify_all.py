#!/usr/bin/env python3
"""Verify exact PC-1358 repo deliverables, SymPy/Arb/C++17 parity, audit flags,
2D/3D local lattice MC Mpemba inequalities, and manifest SHA-256 integrity.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any

# Strict refusal of -O / -OO / PYTHONOPTIMIZE before doing any work
from common import DATA_DIR, MODEL_D, MODEL_E, MODEL_TB, MODEL_TH, REPO_ROOT, U4_2D_ISING, read_json
from build_manifest import verify_manifest


def verify_all(
    t1: dict[str, Any],
    t2: dict[str, Any],
    t3: dict[str, Any],
    t4: dict[str, Any],
    t5: dict[str, Any],
    aud: dict[str, Any],
    cpp_saved: dict[str, Any],
    cpp_live: dict[str, Any] | None = None,
    check_manifest_flag: bool = True,
    repo: Path = REPO_ROOT,
) -> dict[str, Any]:
    # 1. Theorem 1: HR22 No-Go theorem & 80-dps benchmark certs
    sc1 = t1["symbolic_checks"]
    assert sc1["s0_invariant"] is True, "T1: s=0 not invariant"
    assert sc1["dmdot_dm0_upper_bound"] <= -0.5, "T1: dmdot/dm0 bound broken"
    assert sc1["dmeq_dT_strictly_negative_all_T_gt_0"] is True, "T1: dm_eq/dT sign broken"
    hr = t1["hr22_benchmark_h05_Tb02"]
    assert abs(hr["m_st"]["value"] - 0.2112729050) < 1e-8, "T1: m_st mismatch"
    assert hr["T_N_identity_residual"] < 1e-70, "T1: T_N identity residual too large"
    assert hr["m_at_TN_residual"] < 1e-70, "T1: m(T_N) identity residual too large"
    assert hr["t_c_inf"]["value"] > hr["t_c_T2"]["value"] > hr["t_c_T16"]["value"] > hr["t_c_T14"]["value"] > 0.0, "T1: monotonicity failed"
    assert t1["laplace_reentrant_bound"]["identity_h_max_eq_u_star_residual"] < 1e-70, "T1: h_max != u* failed"
    assert t1["monotonicity_grid_points_checked"] >= 12, "T1: too few grid checks"
    assert all(r["instantaneous"] is True for r in t1["laplace_reentrant_bound"]["lower_reentrant_instantaneous_checks"]), "T1: lower reentrant check failed"

    # 2. Theorem 2: Exact local 2D model, Blume-Capel map, detailed balance, universal N*Var
    sc2 = t2["symbolic_checks"]
    assert sc2["exact_blume_capel_mapping"] is True, "T2: BC mapping failed"
    assert sc2["p0_unique_min_at_w1"] is True, "T2: p0 minimum failed"
    assert len(sc2["detailed_balance_fields_checked"]) == 9, "T2: must check all 9 local fields"
    assert sc2["detailed_balance_max_arb_err_80dps"] < 1e-70, "T2: DB Arb error too large"
    u2 = t2["uncoupled_values"]
    assert u2["p_W"]["value"] < u2["p_H"]["value"] < 0.800 < u2["p_b"]["value"], "T2: required ordering p_W < p_H < pc < p_b failed"
    assert u2["Tb_over_Tt_2d_BC"] > 2.4, "T2: bath too close to 2D BC tricritical point"
    for gs in ("0.05", "0.25", "1.00"):
        rr = t2["uncoupled_onset_pc080"][gs]
        assert 0.0 < rr["tp_H"] < rr["tp_W"], f"T2: Mpemba onset ordering failed at g={gs}"
        assert rr["N_var_tp_universal"] > 0.0, f"T2: invalid variance at g={gs}"
    assert t2["ctmc_2x2_exact"]["HOT"]["db_max_flux_err"][0] < 1e-13, "T2: 2x2 CTMC DB error"
    assert t2["ctmc_2x2_exact"]["WARM"]["db_max_flux_err"][0] < 1e-13, "T2: 2x2 CTMC DB error"
    assert sc2["j0_fk_impossibility_proven"] is True, "T2: J=0 FK impossibility proof flag missing"
    j0b = t2["j0_null_bounds"]
    assert j0b["p_fk_eff_max_at_pb"]["value"] < j0b["p_fk_eff_max_at_p1"]["value"] < 0.5, "T2: J=0 FK bond bound not subcritical"
    assert j0b["p_same_spin_site_max"] < j0b["p_c_site_2d_sq"], "T2: J=0 same-spin site bound not subcritical"
    assert j0b["S0_max_at_J0"]["value"] < 1.0, "T2: J=0 S0 upper bound invalid"

    # 3. Theorem 3: Converged 2D/3D local lattice MC
    cv = t3["ctmc_2x2_validation"]
    assert cv["n_points_checked"] == 42, "T3: 2x2 CTMC point count mismatch"
    assert cv["max_z_p"] < 4.5 and cv["max_z_S0"] < 4.5, f"T3: 2x2 CTMC mismatch z_p={cv['max_z_p']}, z_S0={cv['max_z_S0']}"
    pc_q = t3["quenched_2d_pc_Tb150"]["pc_at_U4_star_by_L"]
    for Lk in ("24", "32", "48"):
        v = pc_q.get(Lk)
        assert v is not None and 0.76 <= v <= 0.84, f"T3: quenched pc(1.50) out of range for L={Lk}: {v}"
    eq_k = t3["annealed_2d_eq"]["key_points_L32"]
    assert eq_k["Tb"]["U4"] > 0.65 and eq_k["Tb"]["p_eq"] > 0.92, "T3: bath not deeply ordered"
    assert eq_k["Tw"]["U4"] < 0.25 and eq_k["TH"]["U4"] < 0.25, "T3: initial states not disordered"
    assert eq_k["Tw"]["p_eq"] < eq_k["TH"]["p_eq"] < 0.800 < eq_k["Tb"]["p_eq"], "T3: annealed eq ordering failed"
    # Verify unimodality at Tw, TH, and Tc (~1.84) vs bimodality at Tb=1.50
    hs = t3["annealed_2d_eq"]["histograms_L32"]
    tb_h = hs["1.500"]
    assert len(tb_h["peaks_gt_001"]) == 2 and tb_h["center_over_max"] < 0.05, "T3: Tb histogram not bimodal ordered"
    tw_h = hs[f"{MODEL_E / math.log(MODEL_D):.3f}"]
    th_h = hs["10.000"]
    assert len(tw_h["peaks_gt_001"]) == 1 and len(th_h["peaks_gt_001"]) == 1, "T3: disordered histograms not unimodal"

    # Check Mpemba ordering across ALL (gamma, L) in quench_fss
    fss = t3["quench_fss"]
    assert len(fss) == 15, f"T3: expected 15 (gamma, L) entries, got {len(fss)}"
    for key, ent in sorted(fss.items()):
        assert ent["mpemba_tp"] is True, f"T3: t_p Mpemba failed at {key}"
        assert ent["z_sep_tp"] > 10.0, f"T3: insufficient t_p separation z={ent['z_sep_tp']} at {key}"
        assert ent["HOT"]["tp_mean"] > 0.0, f"T3: HOT onset not strictly positive at {key}"
        if ent.get("mpemba_fk") is not None:
            assert ent["mpemba_fk"] is True, f"T3: FK Mpemba failed at {key}"
        if ent.get("mpemba_u4") is not None:
            assert ent["mpemba_u4"] is True, f"T3: U4 Mpemba failed at {key}"
        if ent["gamma"] <= 0.25 and ent["HOT"]["n_mvis_hit"] >= 20 and ent["WARM"]["n_mvis_hit"] >= 20:
            assert ent["mpemba_mvis"] is True, f"T3: visible m Mpemba failed at {key}"
    # Verify exact FK lead constancy at gamma = 0.05 across L = 16..64
    fk_leads = [
        fss[f"g0.05_L{L}"]["WARM"]["t_fk_half"] - fss[f"g0.05_L{L}"]["HOT"]["t_fk_half"]
        for L in (16, 24, 32, 48, 64)
    ]
    assert all(9.5 < d < 13.5 for d in fk_leads), f"T3: FK lead drifted: {fk_leads}"

    # Check probe-field response (honest scope: HOT rises from t=0 and WARM turns at t=6.60, NOT at t_p!)
    pr = t3["probe_response_L32"]
    for g in ("0.05", "0.25"):
        kw = f"g{g}_m0.08_WARM"
        kh = f"g{g}_m0.08_HOT"
        assert pr[kw]["non_monotonic_turnaround"] is True, f"T3: probe WARM missing decay-then-growth turnaround at g={g}"
        assert pr[kh]["m_end"] > pr[kw]["m_end"], f"T3: probe HOT did not overtake WARM at g={g}"
        assert pr[kh]["t_min_quad"] < pr[kw]["t_min_quad"], f"T3: probe turnaround ordering failed at g={g}"

    # Check phase diagram & 3D universality
    pd_s = t3["phase_diagram_L32"]
    assert len(pd_s) == 8, "T3: expected 8 gamma slices in phase diagram"
    for gk, ent in pd_s.items():
        assert ent["n_mpemba_hot_T0"] >= 3, f"T3: too few Mpemba hot T0 points at {gk}"
    c3 = t3["cubic_3d_check"]["summary"]
    assert len(c3) == 6, "T3: expected 6 3D entries"
    for ck, ent in c3.items():
        assert ent["mpemba_tp"] is True, f"T3: 3D Mpemba failed at {ck}"

    # Revision-1: explicit density-threshold interpretation, J=0 null control, separate FK/S20,
    # frozen-gate stability audit, frozen-gate probe, and phase-sensitive lag_fk reversal.
    assert t3.get("tp_interpretation") == "quenched_reference_density_threshold_crossing_p_eq_0.800_not_annealed_stability_change", "T3: missing explicit t_p interpretation"
    rv = t3["rev1_stability_and_j0_audit"]
    j0c = rv["j0_control"]
    assert set(j0c.keys()) == {"L16", "L32", "L64"}, "T3: J=0 control sizes mismatch"
    j0_max_fk = 0.0
    for lk, ent in j0c.items():
        assert ent["mpemba_tp_at_J0"] is True, f"T3: J=0 density crossing failed at {lk}"
        assert ent["fk_ever_reaches_half"] is False, f"T3: J=0 FK must never reach 0.5 at {lk}"
        j0_max_fk = max(j0_max_fk, ent["HOT"]["max_fk_prob"], ent["WARM"]["max_fk_prob"])
        assert ent["HOT"]["max_fk_prob"] == 0.0 and ent["WARM"]["max_fk_prob"] == 0.0, f"T3: J=0 FK nonzero at {lk}"
        assert ent["HOT"]["max_S0"] < 1.25 and ent["WARM"]["max_S0"] < 1.25, f"T3: J=0 S0 unexpectedly large at {lk}"
    j0p = rv["j0_probe_L32"]
    for arm in ("HOT", "WARM"):
        assert j0p[arm]["monotone_decayed"] is True, f"T3: J=0 probe did not decay for {arm}"
        assert j0p[arm]["max_abs_err_vs_exact"] < 0.02, f"T3: J=0 probe deviated from exact exp decay for {arm}"
    fkps = rv["fk_phase_sensitive_g005"]
    assert set(fkps.keys()) == {"L16", "L24", "L32", "L48", "L64"}, "T3: fk_phase_sensitive sizes mismatch"
    for lk, ent in fkps.items():
        assert ent["mpemba_fk"] is True and 9.0 < ent["delta_fk"] < 15.0, f"T3: FK lead failed at {lk}"
        assert ent["mpemba_S20"] is True and ent["z_sep_S20"] > 2.0, f"T3: S20 Mpemba failed at {lk}"
    fst = rv["frozen_stability_g005"]
    assert set(fst.keys()) == {"L16_HOT", "L16_WARM", "L32_HOT", "L32_WARM"}, "T3: frozen_stability keys mismatch"
    for fk_k, ent in fst.items():
        assert ent["p_at_t_stab"] is not None and 0.78 <= ent["p_at_t_stab"] <= 0.82, f"T3: frozen p_stab OOB at {fk_k}: {ent['p_at_t_stab']}"
    assert fst["L16_HOT"]["t_stab_U4_star"] < fst["L16_WARM"]["t_stab_U4_star"], "T3: frozen L16 t_stab ordering failed"
    assert fst["L32_HOT"]["t_stab_U4_star"] < fst["L32_WARM"]["t_stab_U4_star"], "T3: frozen L32 t_stab ordering failed"
    fpr = rv["frozen_probe_L32"]
    assert fpr["WARM_t0.0_frozen_g0_fresh"]["end_below_start"] is True, "T3: frozen WARM t=0 fresh did not decay"
    assert fpr["WARM_t0.0_frozen_g0_keep"]["end_below_start"] is True, "T3: frozen WARM t=0 keep did not decay"
    assert fpr["HOT_t0.0_frozen_g0_fresh"]["m_max"] > fpr["HOT_t0.0_frozen_g0_fresh"]["m_dt0"], "T3: frozen HOT t=0 transient alignment missing"
    assert fpr["HOT_t0.0_frozen_g0_fresh"]["m_end"] < fpr["HOT_t0.0_frozen_g0_fresh"]["m_max"], "T3: frozen HOT t=0 post-peak decay missing"
    assert fpr["HOT_t10.2_frozen_g0_fresh"]["m_end"] > 0.15 and fpr["WARM_t24.6_frozen_g0_fresh"]["m_end"] > 0.15, "T3: frozen critical-point probe did not grow"
    lfk = rv["lag_fk_check_L32_g005"]
    assert lfk["gtq_crit_fk"] is not None and 0.05 < lfk["gtq_crit_fk"] < 0.40, f"T3: lag_fk gtq_crit OOB: {lfk['gtq_crit_fk']}"
    assert lfk["entries"][0]["mpemba_fk_survives"] is True, "T3: lag_fk instant quench failed"
    assert lfk["entries"][-1]["mpemba_fk_survives"] is False, "T3: lag_fk slow quench did not reverse"

    # 4. Theorem 4: Finite quench-lag robustness & memory erasure
    assert t4["symbolic_checks"]["independent_of_Tc"] is True, "T4: lag independence check failed"
    u4d = t4["uncoupled_pc080"]
    assert 0.05 < u4d["gtq_crit_exact_ode"] < 2.0, "T4: gtq_crit out of expected range"
    assert u4d["slow_limit_gtq10_p_min_H"] < 0.53, "T4: slow-limit memory erasure failed"
    # Verify MC quench-lag exhibits survival at gtq=0 and reversal at gtq=3.0 for all gammas
    for g in ("0.05", "0.25", "1.00"):
        ents = t3["quench_lag_L32"][f"g{g}"]["entries"]
        e0 = [e for e in ents if abs(e["gamma_tau_q"]) < 1e-9][0]
        e3 = [e for e in ents if abs(e["gamma_tau_q"] - 3.0) < 1e-9][0]
        assert e0["mpemba_survives"] is True, f"T4: MC instant quench failed at g={g}"
        assert e3["mpemba_survives"] is False, f"T4: MC slow quench did not reverse at g={g}"

    # 5. Theorem 5: Matched-experiment power & calibration certificates
    q5 = t5["quantiles_80dps"]
    assert abs(q5["z_5sigma"]["value"] - 5.0) < 1e-12, "T5: z_5sigma mismatch"
    assert q5["n_factor_5s_99"]["value"] > 50.0, "T5: invalid sample-size factor"
    cs5 = t5["calibration_sensitivities_uncoupled_pc080"]
    assert abs(cs5["dp0_dT_at_Tw"]) < 1e-70, "T5: dp0/dT at Tw must vanish"
    assert cs5["max_matched_dTb_frac_10pct"] > cs5["max_unmatched_dTb_frac_10pct"] > 0.0, "T5: matched bath cancellation broken"
    assert len(t5["sample_size_table_uncoupled"]) == 5, "T5: sample size table incomplete"
    assert t5["hoeffding_M_per_arm_B2_eps1e3"] > 0, "T5: Hoeffding M invalid"

    # 6. Dynamic primary-source audit (zero hardcoded verified/confirmed booleans!)
    assert aud["schema"] == "pc-audit/1", "AUDIT: schema mismatch"
    assert aud["n_checked_by_calculation"] == len(aud["checked_by_calculation"]) == 10, "AUDIT: calc count mismatch"
    assert aud["n_flagged"] == sum(1 for c in aud["checked_by_calculation"] if c["flagged"]), "AUDIT: flagged count inconsistent"
    assert aud["n_flagged"] >= 3, "AUDIT: expected >=3 real flagged discrepancies (HR22 x2 + BP overestimate)"
    assert aud["n_manual_reading_only"] == len(aud["manual_reading_only"]) == 15, "AUDIT: manual count mismatch"
    for row in aud["checked_by_calculation"]:
        assert "verified" not in row and "confirmed" not in row, "AUDIT: forbidden hardcoded boolean key"
        re_calc = abs(row["recomputed"] - row["reported"]) / max(abs(row["reported"]), 1e-30)
        assert abs(re_calc - row["rel_err"]) < 1e-12, f"AUDIT: rel_err tampered in {row['id']}"
        assert row["flagged"] == (re_calc > row["tol_rel"]), f"AUDIT: flag tampered in {row['id']}"

    # 7. C++17 analytical cross-check parity (saved and live!)
    def check_cpp_parity(cpp: dict[str, Any], tag: str) -> dict[str, float]:
        e_t1 = max(
            abs(cpp["t1_hr22_mst_05_02"] - hr["m_st"]["value"]),
            abs(cpp["t1_hr22_TN_05"] - hr["T_N_h05"]["value"]),
            abs(cpp["t1_hr22_tc_inf"] - hr["t_c_inf"]["value"]),
            abs(cpp["t1_hr22_tc_T2"] - hr["t_c_T2"]["value"]),
            abs(cpp["t1_hr22_tc_T16"] - hr["t_c_T16"]["value"]),
            abs(cpp["t1_hr22_tc_T14"] - hr["t_c_T14"]["value"]),
        )
        e_t2 = max(
            abs(cpp["t2_pb_uncoupled"] - u2["p_b"]["value"]),
            abs(cpp["t2_pW_uncoupled"] - u2["p_W"]["value"]),
            abs(cpp["t2_pH_uncoupled"] - u2["p_H"]["value"]),
            abs(cpp["t2_Deff_b"] - u2["Delta_eff_Tb"]["value"]),
            abs(cpp["t2_tp_H_g005"] - t2["uncoupled_onset_pc080"]["0.05"]["tp_H"]),
            abs(cpp["t2_tp_W_g005"] - t2["uncoupled_onset_pc080"]["0.05"]["tp_W"]),
            abs(cpp["t2_tc_2d_exact"] - u2["Tc_2d_pure_exact"]["value"]),
            abs(cpp["t2_tc_bp_z4"] - u2["Tc_BP_z4_pure"]["value"]),
            abs(cpp["t2_j0_p_fk_eff_pb"] - j0b["p_fk_eff_max_at_pb"]["value"]),
            abs(cpp["t2_j0_p_fk_eff_p1"] - j0b["p_fk_eff_max_at_p1"]["value"]),
            cpp["t2_db_max_err"],
        )
        e_t4 = abs(cpp["t4_gtq_crit_pc080"] - u4d["gtq_crit_exact_ode"])
        e_t5 = max(
            abs(cpp["t5_z_5sigma"] - q5["z_5sigma"]["value"]),
            abs(cpp["t5_z_99"] - q5["z_99"]["value"]),
            abs(cpp["t5_n_factor_5s_99"] - q5["n_factor_5s_99"]["value"]),
        )
        assert e_t1 < 1e-11, f"{tag}: T1 C++ parity failed ({e_t1})"
        assert e_t2 < 1e-12, f"{tag}: T2 C++ parity failed ({e_t2})"
        assert e_t4 < 2e-3, f"{tag}: T4 C++ parity failed ({e_t4})"
        assert e_t5 < 1e-10, f"{tag}: T5 C++ parity failed ({e_t5})"
        return {"T1": e_t1, "T2": e_t2, "T4": e_t4, "T5": e_t5}

    errs_saved = check_cpp_parity(cpp_saved, "CPP_SAVED")
    errs_live = check_cpp_parity(cpp_live, "CPP_LIVE") if cpp_live is not None else errs_saved
    if cpp_live is not None:
        for k in cpp_saved:
            assert abs(cpp_saved[k] - cpp_live[k]) < 1e-13, f"CPP_LIVE vs SAVED mismatch on {k}"

    # 8. Manifest SHA-256 verification
    n_manifest = verify_manifest(repo) if check_manifest_flag else -1

    return {
        "problem": "PC-001358",
        "model": f"2D_local_3level_D{MODEL_D}_E{MODEL_E}_Tb{MODEL_TB}_TH{MODEL_TH}",
        "manifest_files_verified": n_manifest,
        "audit_calc": aud["n_checked_by_calculation"],
        "audit_flagged": aud["n_flagged"],
        "audit_manual": aud["n_manual_reading_only"],
        "ctmc_2x2_max_z_p": round(cv["max_z_p"], 4),
        "ctmc_2x2_max_z_S0": round(cv["max_z_S0"], 4),
        "fss_entries_passed": len(fss),
        "phase_diagram_slices": len(pd_s),
        "cubic_3d_entries_passed": len(c3),
        "j0_control_max_fk": j0_max_fk,
        "fk_phase_sensitive_entries": len(fkps),
        "frozen_stability_entries": len(fst),
        "lag_fk_gtq_crit": round(lfk["gtq_crit_fk"], 5),
        "cpp_err_T1": float(f"{errs_live['T1']:.3e}"),
        "cpp_err_T2": float(f"{errs_live['T2']:.3e}"),
        "cpp_err_T4": float(f"{errs_live['T4']:.3e}"),
        "cpp_err_T5": float(f"{errs_live['T5']:.3e}"),
        "u4_star_2d_ising": U4_2D_ISING,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cpp-live", type=str, default=None)
    args = ap.parse_args()
    t1 = read_json(DATA_DIR / "results_t1.json")
    t2 = read_json(DATA_DIR / "results_t2.json")
    t3 = read_json(DATA_DIR / "results_t3_mc.json")
    t4 = read_json(DATA_DIR / "results_t4.json")
    t5 = read_json(DATA_DIR / "results_t5.json")
    aud = read_json(DATA_DIR / "audit_report.json")
    cpp_saved = read_json(DATA_DIR / "crosscheck_cpp.json")
    cpp_live = read_json(Path(args.cpp_live)) if args.cpp_live else None
    summary = verify_all(t1, t2, t3, t4, t5, aud, cpp_saved, cpp_live, check_manifest_flag=True, repo=REPO_ROOT)
    print("PC-1358 VERIFICATION PASSED")
    for k in sorted(summary):
        print(f"  {k}: {summary[k]}")
    print("SUMMARY_JSON=" + json.dumps(summary, sort_keys=True))


if __name__ == "__main__":
    main()
