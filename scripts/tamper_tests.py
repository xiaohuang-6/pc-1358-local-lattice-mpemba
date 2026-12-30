#!/usr/bin/env python3
"""34 adversarial math, code, physics, audit, and manifest SHA-256 tamper tests for PC-1358."""
from __future__ import annotations

import copy
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Callable

from common import DATA_DIR, REPO_ROOT, read_json
from verify_all import verify_all


def run_tamper_tests() -> None:
    t1 = read_json(DATA_DIR / "results_t1.json")
    t2 = read_json(DATA_DIR / "results_t2.json")
    t3 = read_json(DATA_DIR / "results_t3_mc.json")
    t4 = read_json(DATA_DIR / "results_t4.json")
    t5 = read_json(DATA_DIR / "results_t5.json")
    aud = read_json(DATA_DIR / "audit_report.json")
    cpp = read_json(DATA_DIR / "crosscheck_cpp.json")

    cases: list[tuple[str, Callable[[], None]]] = []

    def add(name: str, fn: Callable[[], None]) -> None:
        cases.append((name, fn))

    def call_with(**kw):
        verify_all(
            kw.get("t1", t1), kw.get("t2", t2), kw.get("t3", t3),
            kw.get("t4", t4), kw.get("t5", t5), kw.get("aud", aud),
            kw.get("cpp", cpp), kw.get("cpp_live", cpp),
            kw.get("check_manifest", False), kw.get("repo", REPO_ROOT),
        )

    # T1 tampers (1-6)
    def tm_t1_s0():
        x = copy.deepcopy(t1); x["symbolic_checks"]["s0_invariant"] = False; call_with(t1=x)
    def tm_t1_dmdot():
        x = copy.deepcopy(t1); x["symbolic_checks"]["dmdot_dm0_upper_bound"] = 0.0; call_with(t1=x)
    def tm_t1_mst():
        x = copy.deepcopy(t1); x["hr22_benchmark_h05_Tb02"]["m_st"]["value"] += 0.01; call_with(t1=x)
    def tm_t1_tn_res():
        x = copy.deepcopy(t1); x["hr22_benchmark_h05_Tb02"]["T_N_identity_residual"] = 1e-10; call_with(t1=x)
    def tm_t1_mono():
        x = copy.deepcopy(t1); x["hr22_benchmark_h05_Tb02"]["t_c_T2"]["value"] = 0.99; call_with(t1=x)
    def tm_t1_laplace():
        x = copy.deepcopy(t1); x["laplace_reentrant_bound"]["identity_h_max_eq_u_star_residual"] = 1e-5; call_with(t1=x)
    add("T1_s0_not_invariant", tm_t1_s0)
    add("T1_dmdot_bound_broken", tm_t1_dmdot)
    add("T1_mst_tampered", tm_t1_mst)
    add("T1_TN_residual_large", tm_t1_tn_res)
    add("T1_tc_monotonicity_flipped", tm_t1_mono)
    add("T1_laplace_identity_broken", tm_t1_laplace)

    # T2 tampers (7-11)
    def tm_t2_bc():
        x = copy.deepcopy(t2); x["symbolic_checks"]["exact_blume_capel_mapping"] = False; call_with(t2=x)
    def tm_t2_fields():
        x = copy.deepcopy(t2); x["symbolic_checks"]["detailed_balance_fields_checked"].pop(); call_with(t2=x)
    def tm_t2_db_err():
        x = copy.deepcopy(t2); x["symbolic_checks"]["detailed_balance_max_arb_err_80dps"] = 1e-10; call_with(t2=x)
    def tm_t2_order():
        x = copy.deepcopy(t2); x["uncoupled_values"]["p_H"]["value"] = 0.85; call_with(t2=x)
    def tm_t2_tricrit():
        x = copy.deepcopy(t2); x["uncoupled_values"]["Tb_over_Tt_2d_BC"] = 1.1; call_with(t2=x)
    add("T2_blume_capel_map_false", tm_t2_bc)
    add("T2_missing_db_field", tm_t2_fields)
    add("T2_db_arb_error_large", tm_t2_db_err)
    add("T2_pH_above_pc", tm_t2_order)
    add("T2_bath_near_tricritical", tm_t2_tricrit)

    # T3 MC tampers (12-19)
    def tm_t3_ctmc_z():
        x = copy.deepcopy(t3); x["ctmc_2x2_validation"]["max_z_p"] = 9.0; call_with(t3=x)
    def tm_t3_ctmc_n():
        x = copy.deepcopy(t3); x["ctmc_2x2_validation"]["n_points_checked"] = 40; call_with(t3=x)
    def tm_t3_pc_oob():
        x = copy.deepcopy(t3); x["quenched_2d_pc_Tb150"]["pc_at_U4_star_by_L"]["48"] = 0.65; call_with(t3=x)
    def tm_t3_eq_dis():
        x = copy.deepcopy(t3); x["annealed_2d_eq"]["key_points_L32"]["Tw"]["U4"] = 0.55; call_with(t3=x)
    def tm_t3_hist_unim():
        x = copy.deepcopy(t3); x["annealed_2d_eq"]["histograms_L32"]["10.000"]["peaks_gt_001"] = [-0.5, 0.5]; call_with(t3=x)
    def tm_t3_fss_flip():
        x = copy.deepcopy(t3); x["quench_fss"]["g0.05_L64"]["mpemba_tp"] = False; call_with(t3=x)
    def tm_t3_probe():
        x = copy.deepcopy(t3); x["probe_response_L32"]["g0.05_m0.08_WARM"]["non_monotonic_turnaround"] = False; call_with(t3=x)
    def tm_t3_3d():
        x = copy.deepcopy(t3); x["cubic_3d_check"]["summary"]["g1.00_L12"]["mpemba_tp"] = False; call_with(t3=x)
    add("T3_ctmc_z_too_large", tm_t3_ctmc_z)
    add("T3_ctmc_count_mismatch", tm_t3_ctmc_n)
    add("T3_quenched_pc_oob", tm_t3_pc_oob)
    add("T3_warm_start_ordered", tm_t3_eq_dis)
    add("T3_hot_hist_bimodal", tm_t3_hist_unim)
    add("T3_fss_mpemba_flipped", tm_t3_fss_flip)
    add("T3_probe_order_flipped", tm_t3_probe)
    add("T3_3d_mpemba_flipped", tm_t3_3d)

    # T4 quench-lag tampers (20-22)
    def tm_t4_gtq():
        x = copy.deepcopy(t4); x["uncoupled_pc080"]["gtq_crit_exact_ode"] = 5.0; call_with(t4=x)
    def tm_t4_erase():
        x = copy.deepcopy(t4); x["uncoupled_pc080"]["slow_limit_gtq10_p_min_H"] = 0.72; call_with(t4=x)
    def tm_t4_mc_rev():
        x = copy.deepcopy(t3); x["quench_lag_L32"]["g0.25"]["entries"][-1]["mpemba_survives"] = True; call_with(t3=x)
    add("T4_gtq_crit_oob", tm_t4_gtq)
    add("T4_memory_erasure_broken", tm_t4_erase)
    add("T4_mc_slow_quench_no_reversal", tm_t4_mc_rev)

    # T5 experiment tampers (23-24)
    def tm_t5_z5():
        x = copy.deepcopy(t5); x["quantiles_80dps"]["z_5sigma"]["value"] = 4.2; call_with(t5=x)
    def tm_t5_dp0():
        x = copy.deepcopy(t5); x["calibration_sensitivities_uncoupled_pc080"]["dp0_dT_at_Tw"] = 0.05; call_with(t5=x)
    add("T5_z5sigma_tampered", tm_t5_z5)
    add("T5_dp0_Tw_nonzero", tm_t5_dp0)

    # Audit tampers (25-27)
    def tm_aud_bool():
        x = copy.deepcopy(aud); x["checked_by_calculation"][0]["verified"] = True; call_with(aud=x)
    def tm_aud_flag():
        x = copy.deepcopy(aud); x["checked_by_calculation"][1]["flagged"] = False; call_with(aud=x)
    def tm_aud_count():
        x = copy.deepcopy(aud); x["n_flagged"] = 0; call_with(aud=x)
    add("AUDIT_forbidden_hardcoded_boolean", tm_aud_bool)
    add("AUDIT_flag_suppressed", tm_aud_flag)
    add("AUDIT_flagged_count_mismatch", tm_aud_count)

    # C++ parity tampers (28-29)
    def tm_cpp_t1():
        x = copy.deepcopy(cpp); x["t1_hr22_tc_inf"] += 1e-6; call_with(cpp=x)
    def tm_cpp_live_diff():
        x = copy.deepcopy(cpp); x["t2_pb_uncoupled"] += 1e-8; call_with(cpp_live=x)
    add("CPP_saved_t1_drift", tm_cpp_t1)
    add("CPP_live_vs_saved_drift", tm_cpp_live_diff)

    # Manifest SHA-256 tamper (30)
    def tm_manifest():
        with tempfile.TemporaryDirectory() as td:
            tr = Path(td) / "repo"
            shutil.copytree(REPO_ROOT, tr, ignore=shutil.ignore_patterns(".git", "__pycache__"))
            (tr / "README.md").write_text((tr / "README.md").read_text(encoding="utf-8") + "\nTAMPER\n", encoding="utf-8")
            call_with(check_manifest=True, repo=tr)
    add("MANIFEST_readme_byte_tamper", tm_manifest)

    # Revision-1 stability & J=0 null-control tampers (31-34)
    def tm_t2_j0_fk():
        x = copy.deepcopy(t2); x["j0_null_bounds"]["p_fk_eff_max_at_p1"]["value"] = 0.6; call_with(t2=x)
    def tm_t3_j0_fk():
        x = copy.deepcopy(t3); x["rev1_stability_and_j0_audit"]["j0_control"]["L64"]["HOT"]["max_fk_prob"] = 0.25; call_with(t3=x)
    def tm_t3_frozen_p():
        x = copy.deepcopy(t3); x["rev1_stability_and_j0_audit"]["frozen_stability_g005"]["L32_HOT"]["p_at_t_stab"] = 0.65; call_with(t3=x)
    def tm_t3_lag_fk():
        x = copy.deepcopy(t3); x["rev1_stability_and_j0_audit"]["lag_fk_check_L32_g005"]["entries"][-1]["mpemba_fk_survives"] = True; call_with(t3=x)
    add("T2_j0_fk_bound_supercritical", tm_t2_j0_fk)
    add("T3_j0_fk_nonzero", tm_t3_j0_fk)
    add("T3_frozen_p_stab_shifted", tm_t3_frozen_p)
    add("T3_lag_fk_no_reversal", tm_t3_lag_fk)

    rejected = 0
    for name, fn in cases:
        try:
            fn()
        except (AssertionError, KeyError, ValueError, FileNotFoundError):
            rejected += 1
        else:
            raise SystemExit(f"TAMPER TEST FAILED TO REJECT: {name}")

    # Also verify Python -O refusal directly
    r1 = subprocess.run([sys.executable, "-B", "-O", str(REPO_ROOT / "scripts" / "verify_all.py")],
                        capture_output=True, text=True)
    assert r1.returncode == 2, f"-O expected exit 2, got {r1.returncode}"
    print(f"TAMPER_TESTS_REJECTED={rejected}/{len(cases)}")
    print("PYTHON_O_EXIT_CODE=2")


if __name__ == "__main__":
    run_tamper_tests()
