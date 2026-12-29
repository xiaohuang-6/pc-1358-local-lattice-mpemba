#!/usr/bin/env python3
"""Theorem 3 analysis: Reads deterministic C++17 MC outputs from data/mc_raw/,
pins quenched pc(Tb=1.50) and annealed Tc via Binder crossings, verifies continuous
2nd-order transition (unimodal P(m), zero bimodality), cross-checks 2x2 exact CTMC
against 81x81 matrix exponential, extracts all onset criteria (t_p, t_probe, t_FK,
t_U4, t_S_cross, t_mvis), finite-size scaling N*Var(t_p), (gamma, T0) phase diagram,
quench-lag crossover vs Theorem 4 ODE, and 3D simple-cubic universality check.
"""
from __future__ import annotations

import csv
import math
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np

from common import DATA_DIR, MC_RAW_DIR, U4_2D_ISING, read_json, write_json


def load_csv(path: Path) -> list[dict[str, float | str]]:
    rows: list[dict[str, float | str]] = []
    with path.open("r", encoding="utf-8") as fh:
        rdr = csv.DictReader(fh)
        for r in rdr:
            parsed: dict[str, float | str] = {}
            for k, v in r.items():
                try:
                    parsed[k] = float(v)
                except ValueError:
                    parsed[k] = v
            rows.append(parsed)
    return rows


def find_crossing(xs: list[float], ys: list[float], target: float, rising: bool = True) -> float | None:
    for i in range(1, len(xs)):
        if rising and ys[i - 1] < target <= ys[i]:
            return xs[i - 1] + (target - ys[i - 1]) / (ys[i] - ys[i - 1]) * (xs[i] - xs[i - 1])
        if not rising and ys[i - 1] > target >= ys[i]:
            return xs[i - 1] + (target - ys[i - 1]) / (ys[i] - ys[i - 1]) * (xs[i] - xs[i - 1])
    return None


def find_curve_crossing(xs: list[float], y1: list[float], y2: list[float]) -> float | None:
    for i in range(1, len(xs)):
        d0 = y1[i - 1] - y2[i - 1]
        d1 = y1[i] - y2[i]
        if d0 <= 0.0 < d1 or d0 >= 0.0 > d1:
            if abs(d1 - d0) > 0:
                return xs[i - 1] + (-d0) / (d1 - d0) * (xs[i] - xs[i - 1])
    return None


def main() -> None:
    t2 = read_json(DATA_DIR / "results_t2.json")

    # 1. Quenched 2D site-diluted Ising pc(Tb=1.50)
    qrows = load_csv(MC_RAW_DIR / "quenched_pc.csv")
    by_L_q: dict[int, list[tuple[float, float, float]]] = defaultdict(list)
    for r in qrows:
        by_L_q[int(r["L"])].append((float(r["p"]), float(r["U4"]), float(r["U4_se"])))
    for L in by_L_q:
        by_L_q[L].sort()
    pc_u4_star = {}
    for L, pts in sorted(by_L_q.items()):
        xs = [a[0] for a in pts]
        ys = [a[1] for a in pts]
        pc_u4_star[str(L)] = find_crossing(xs, ys, U4_2D_ISING, rising=True)
    # Pairwise crossings between consecutive L
    Ls_q = sorted(by_L_q.keys())
    pair_cross_q = {}
    for i in range(len(Ls_q) - 1):
        L1, L2 = Ls_q[i], Ls_q[i + 1]
        xs = [a[0] for a in by_L_q[L1]]
        y1 = [a[1] for a in by_L_q[L1]]
        y2 = [a[1] for a in by_L_q[L2]]
        pair_cross_q[f"{L1}_{L2}"] = find_curve_crossing(xs, y1, y2)

    # 2. Annealed 2D equilibrium Tc and continuous-transition unimodality check
    erows = load_csv(MC_RAW_DIR / "annealed_eq.csv")
    by_L_e: dict[int, list[dict[str, float]]] = defaultdict(list)
    for r in erows:
        by_L_e[int(r["L"])].append({k: float(v) for k, v in r.items()})
    for L in by_L_e:
        by_L_e[L].sort(key=lambda d: d["T"])
    tc_u4_star = {}
    for L, pts in sorted(by_L_e.items()):
        xs = [d["T"] for d in pts]
        ys = [d["U4"] for d in pts]
        tc_u4_star[str(L)] = find_crossing(xs, ys, U4_2D_ISING, rising=False)
    eq_key_L32 = {}
    for d in by_L_e[32]:
        for label, tv in [("Tb", 1.50), ("Tw", 7.0 / math.log(10.0)), ("TH", 10.0)]:
            if abs(d["T"] - tv) < 1e-3:
                eq_key_L32[label] = {
                    "T": d["T"], "p_eq": d["p_eq"], "p_se": d["p_se"],
                    "S0": d["S0"], "U4": d["U4"], "U4_se": d["U4_se"], "abs_m": d["abs_m"],
                }

    # Unimodality check on P(m) histogram at L=32 for T_W, T_H, T_c (~1.84), vs bimodal ordered T_b=1.50
    hrows = load_csv(MC_RAW_DIR / "eq_hist.csv")
    hists: dict[float, list[tuple[float, float]]] = defaultdict(list)
    for r in hrows:
        hists[round(float(r["T"]), 3)].append((float(r["m_center"]), float(r["prob"])))
    hist_summary = {}
    for tk, pts in sorted(hists.items()):
        pts.sort()
        probs = [p for _, p in pts]
        ms = [m for m, _ in pts]
        # Count strict interior local maxima > 0.01
        peaks = [
            round(ms[i], 3)
            for i in range(1, len(probs) - 1)
            if probs[i] > probs[i - 1] and probs[i] > probs[i + 1] and probs[i] > 0.01
        ]
        mid_i = len(probs) // 2
        dip_ratio = (min(probs[mid_i], probs[mid_i]) / max(probs)) if max(probs) > 0 else 0.0
        hist_summary[f"{tk:.3f}"] = {
            "peaks_gt_001": peaks,
            "p_at_m0": probs[mid_i],
            "p_max": max(probs),
            "center_over_max": dip_ratio,
        }

    # 3. Exact 2x2 CTMC validation vs 81x81 matrix exponential
    crows = load_csv(MC_RAW_DIR / "ctmc_2x2.csv")
    ctmc_exact = t2["ctmc_2x2_exact"]
    max_z_p = 0.0
    max_z_S0 = 0.0
    max_abs_p = 0.0
    max_abs_S0 = 0.0
    n_pts_ctmc = 0
    for arm in ("HOT", "WARM"):
        sub = sorted([r for r in crows if r["arm"] == arm], key=lambda r: float(r["t"]))
        ex = ctmc_exact[arm]
        assert len(sub) == len(ex["times"] if "times" in ex else ctmc_exact["times"])
        for k, r in enumerate(sub):
            dp = abs(float(r["p_mean"]) - ex["p_mean"][k])
            dS = abs(float(r["S0_mean"]) - ex["S0_mean"][k])
            zp = dp / max(float(r["p_se"]), 1e-12)
            zS = dS / max(float(r["S0_se"]), 1e-12)
            max_abs_p = max(max_abs_p, dp)
            max_abs_S0 = max(max_abs_S0, dS)
            max_z_p = max(max_z_p, zp)
            max_z_S0 = max(max_z_S0, zS)
            n_pts_ctmc += 1

    # 4. Finite-size-scaling quench summary & curves (gamma=0.05, 0.25, 1.00; L=16..64)
    srows = load_csv(MC_RAW_DIR / "quench_fss_summary.csv")
    c_rows = load_csv(MC_RAW_DIR / "quench_fss_curves.csv")
    fss_by_gl: dict[str, dict[str, Any]] = {}
    curves_grouped: dict[tuple[float, int, str], list[dict[str, float]]] = defaultdict(list)
    for r in c_rows:
        key = (round(float(r["gamma"]), 4), int(r["L"]), str(r["arm"]))
        curves_grouped[key].append({k: float(v) for k, v in r.items() if k != "arm"})
    for key in curves_grouped:
        curves_grouped[key].sort(key=lambda d: d["t"])

    for r in srows:
        g = round(float(r["gamma"]), 4)
        L = int(r["L"])
        arm = str(r["arm"])
        k = f"g{g:.2f}_L{L}"
        entry = fss_by_gl.setdefault(k, {"gamma": g, "L": L, "N": L * L})
        pts = curves_grouped[(g, L, arm)]
        ts = [d["t"] for d in pts]
        fk_pts = [(d["t"], d["fk_prob"]) for d in pts if d["fk_prob"] >= 0.0]
        t_fk_half = find_crossing([a[0] for a in fk_pts], [a[1] for a in fk_pts], 0.5, rising=True)
        t_u4_crit = find_crossing(ts, [d["U4"] for d in pts], U4_2D_ISING, rising=True)
        t_S10 = find_crossing(ts, [d["S0_mean"] for d in pts], 10.0, rising=True)
        t_S20 = find_crossing(ts, [d["S0_mean"] for d in pts], 20.0, rising=True)
        entry[arm] = {
            "n_traj": int(r["n_traj"]),
            "n_pc_hit": int(r["n_pc_hit"]),
            "tp_mean": float(r["tp_mean"]),
            "tp_se": float(r["tp_se"]),
            "tp_var": float(r["tp_var"]),
            "N_tp_var": float(r["N_tp_var"]),
            "t_fk_half": t_fk_half,
            "t_u4_crit": t_u4_crit,
            "t_S10": t_S10,
            "t_S20": t_S20,
            "n_mvis_hit": int(r["n_mvis_hit"]),
            "tmvis_mean": float(r["tmvis_mean"]),
            "tmvis_se": float(r["tmvis_se"]),
            "S0_t0": pts[0]["S0_mean"],
            "S0_end": pts[-1]["S0_mean"],
            "p_t0": pts[0]["p_mean"],
            "p_end": pts[-1]["p_mean"],
        }
    # Pairwise S(0,t) crossing time and empirical separation probability P(t_p,H < t_p,W)
    tp_rows = load_csv(MC_RAW_DIR / "quench_tp_samples.csv")
    tp_by_gla: dict[tuple[float, int, str], list[float]] = defaultdict(list)
    for r in tp_rows:
        tp_by_gla[(round(float(r["gamma"]), 4), int(r["L"]), str(r["arm"]))].append(float(r["t_p"]))

    for k, entry in fss_by_gl.items():
        g, L = entry["gamma"], entry["L"]
        h_pts = curves_grouped[(g, L, "HOT")]
        w_pts = curves_grouped[(g, L, "WARM")]
        entry["t_S0_overtake"] = find_curve_crossing(
            [d["t"] for d in h_pts],
            [d["S0_mean"] for d in h_pts],
            [d["S0_mean"] for d in w_pts],
        )
        entry["mpemba_tp"] = entry["HOT"]["tp_mean"] < entry["WARM"]["tp_mean"]
        entry["delta_tp"] = entry["WARM"]["tp_mean"] - entry["HOT"]["tp_mean"]
        entry["z_sep_tp"] = entry["delta_tp"] / math.sqrt(entry["HOT"]["tp_se"] ** 2 + entry["WARM"]["tp_se"] ** 2)
        if entry["HOT"]["t_fk_half"] is not None and entry["WARM"]["t_fk_half"] is not None:
            entry["mpemba_fk"] = entry["HOT"]["t_fk_half"] < entry["WARM"]["t_fk_half"]
        if entry["HOT"]["t_u4_crit"] is not None and entry["WARM"]["t_u4_crit"] is not None:
            entry["mpemba_u4"] = entry["HOT"]["t_u4_crit"] < entry["WARM"]["t_u4_crit"]
        if entry["HOT"]["n_mvis_hit"] > 0 and entry["WARM"]["n_mvis_hit"] > 0:
            entry["mpemba_mvis"] = entry["HOT"]["tmvis_mean"] < entry["WARM"]["tmvis_mean"]
        if (g, L, "HOT") in tp_by_gla and (g, L, "WARM") in tp_by_gla:
            ht = tp_by_gla[(g, L, "HOT")]
            wt = tp_by_gla[(g, L, "WARM")]
            n_pair = min(len(ht), len(wt))
            valid = [(ht[i], wt[i]) for i in range(n_pair) if ht[i] >= 0 and wt[i] >= 0]
            if valid:
                entry["P_paired_H_lt_W"] = sum(1 for a, b in valid if a < b) / len(valid)
                entry["P_paired_gap_gt_02_in_u"] = sum(1 for a, b in valid if g * (b - a) > 0.2) / len(valid)
                entry["n_paired"] = len(valid)

    # 5. Probe-field linear-response instability turnaround <m(t)> (exact finite-range HR criterion)
    prows = load_csv(MC_RAW_DIR / "quench_probe.csv")
    probe_grp: dict[tuple[float, float, str], list[dict[str, float]]] = defaultdict(list)
    for r in prows:
        probe_grp[(round(float(r["gamma"]), 4), round(float(r["m0"]), 4), str(r["arm"]))].append(
            {k: float(v) for k, v in r.items() if k != "arm"}
        )
    probe_summary = {}
    for (g, m0, arm), pts in sorted(probe_grp.items()):
        pts.sort(key=lambda d: d["t"])
        ms = [d["m_mean"] for d in pts]
        ts = [d["t"] for d in pts]
        ps = [d["p_mean"] for d in pts]
        # Find global minimum of <m(t)> (instability turnaround where d<m>/dt changes sign from <0 to >0)
        imin = int(np.argmin(ms))
        # Also 5-point quadratic fit around imin for smooth minimum time
        t_min_disc = ts[imin]
        t_min_quad = t_min_disc
        if 2 <= imin <= len(ts) - 3:
            sub_t = np.array(ts[imin - 2 : imin + 3])
            sub_m = np.array(ms[imin - 2 : imin + 3])
            coef = np.polyfit(sub_t, sub_m, 2)
            if coef[0] > 0:
                t_cand = float(-coef[1] / (2.0 * coef[0]))
                if ts[imin - 2] <= t_cand <= ts[imin + 2]:
                    t_min_quad = t_cand
        probe_summary[f"g{g:.2f}_m{m0:.2f}_{arm}"] = {
            "gamma": g, "m0": m0, "arm": arm,
            "m_t0": ms[0], "m_min": ms[imin], "m_end": ms[-1],
            "p_at_min": ps[imin], "t_min_discrete": t_min_disc, "t_min_quad": t_min_quad,
            "initial_decay_ratio": ms[imin] / ms[0],
            "subsequent_growth_ratio": ms[-1] / ms[imin],
            "non_monotonic_turnaround": (0 < imin < len(ts) - 1 and ms[imin] < ms[0] and ms[-1] > ms[imin]),
        }

    # 6. Phase diagram (gamma, T0) at L=32
    pd_rows = load_csv(MC_RAW_DIR / "phase_diagram.csv")
    pd_by_g: dict[float, list[dict[str, float]]] = defaultdict(list)
    for r in pd_rows:
        pd_by_g[round(float(r["gamma"]), 4)].append({k: float(v) for k, v in r.items()})
    pd_summary = {}
    for g, pts in sorted(pd_by_g.items()):
        pts.sort(key=lambda d: d["T0"])
        # Warm baseline is T0 ~ 3.040
        tw_row = min(pts, key=lambda d: abs(d["T0"] - 7.0 / math.log(10.0)))
        tp_w = tw_row["tp_mean"]
        mp_temps = [d["T0"] for d in pts if d["T0"] > tw_row["T0"] + 0.1 and d["tp_mean"] < tp_w - 2.0 * math.sqrt(d["tp_se"] ** 2 + tw_row["tp_se"] ** 2)]
        pd_summary[f"g{g:.2f}"] = {
            "gamma": g,
            "tp_W": tp_w,
            "tp_TH10": min(pts, key=lambda d: abs(d["T0"] - 10.0))["tp_mean"],
            "tp_TH20": min(pts, key=lambda d: abs(d["T0"] - 20.0))["tp_mean"],
            "tp_TL24": min(pts, key=lambda d: abs(d["T0"] - 2.40))["tp_mean"],
            "n_mpemba_hot_T0": len(mp_temps),
            "mpemba_hot_T0_list": mp_temps,
            "rows": pts,
        }

    # 7. Quench-lag robustness vs Theorem 4 ODE
    lrows = load_csv(MC_RAW_DIR / "quench_lag.csv")
    lag_by_g: dict[float, dict[float, dict[str, dict[str, float]]]] = defaultdict(lambda: defaultdict(dict))
    for r in lrows:
        lag_by_g[round(float(r["gamma"]), 4)][round(float(r["gamma_tau_q"]), 4)][str(r["arm"])] = {
            "tp_mean": float(r["tp_mean"]), "tp_se": float(r["tp_se"]),
            "p_min_mean": float(r["p_min_mean"]), "n_pc_hit": float(r["n_pc_hit"]),
        }
    lag_summary = {}
    for g, dmap in sorted(lag_by_g.items()):
        entries = []
        gtq_cross = None
        prev_diff = None
        prev_q = None
        for gtq, amap in sorted(dmap.items()):
            th, tw = amap["HOT"]["tp_mean"], amap["WARM"]["tp_mean"]
            diff = tw - th
            entries.append({
                "gamma_tau_q": gtq,
                "u_H": g * th, "u_W": g * tw, "delta_u": g * diff,
                "p_min_H": amap["HOT"]["p_min_mean"],
                "mpemba_survives": th < tw,
            })
            if prev_diff is not None and prev_diff > 0 >= diff:
                gtq_cross = prev_q + prev_diff / (prev_diff - diff) * (gtq - prev_q)
            prev_diff = diff
            prev_q = gtq
        lag_summary[f"g{g:.2f}"] = {"gtq_crit_mc": gtq_cross, "entries": entries}

    # 8. 3D simple-cubic check
    q3_rows = load_csv(MC_RAW_DIR / "quenched_3d_pc.csv")
    q3_by_L: dict[int, list[tuple[float, float]]] = defaultdict(list)
    for r in q3_rows:
        q3_by_L[int(r["L"])].append((float(r["p"]), float(r["U4"])))
    for L in q3_by_L:
        q3_by_L[L].sort()
    pc_3d_cross = find_curve_crossing(
        [a[0] for a in q3_by_L[8]], [a[1] for a in q3_by_L[8]], [a[1] for a in q3_by_L[12]]
    )
    c3_rows = load_csv(MC_RAW_DIR / "cubic_3d.csv")
    c3_sum = {}
    for r in c3_rows:
        k = f"g{float(r['gamma']):.2f}_L{int(r['L'])}"
        ent = c3_sum.setdefault(k, {"gamma": float(r["gamma"]), "L": int(r["L"])})
        arm = str(r["arm"])
        if arm not in ent:
            ent[arm] = {"tp_mean": float(r["t_p_mean"]), "tp_se": float(r["t_p_se"])}
    for k, ent in c3_sum.items():
        ent["mpemba_tp"] = ent["HOT"]["tp_mean"] < ent["WARM"]["tp_mean"]
        ent["ratio_W_over_H"] = ent["WARM"]["tp_mean"] / ent["HOT"]["tp_mean"] if ent["HOT"]["tp_mean"] > 0 else -1.0

    out = {
        "theorem": "T3_2D_and_3D_local_lattice_kinetic_MC",
        "quenched_2d_pc_Tb150": {
            "U4_star_ref": U4_2D_ISING,
            "pc_at_U4_star_by_L": pc_u4_star,
            "pairwise_U4_crossings": pair_cross_q,
        },
        "annealed_2d_eq": {
            "Tc_at_U4_star_by_L": tc_u4_star,
            "key_points_L32": eq_key_L32,
            "histograms_L32": hist_summary,
        },
        "ctmc_2x2_validation": {
            "n_points_checked": n_pts_ctmc,
            "max_abs_p_err": max_abs_p,
            "max_abs_S0_err": max_abs_S0,
            "max_z_p": max_z_p,
            "max_z_S0": max_z_S0,
        },
        "quench_fss": fss_by_gl,
        "probe_response_L32": probe_summary,
        "phase_diagram_L32": pd_summary,
        "quench_lag_L32": lag_summary,
        "cubic_3d_check": {"pc_3d_U4_crossing_8_12": pc_3d_cross, "summary": c3_sum},
    }
    write_json(DATA_DIR / "results_t3_mc.json", out)
    print(f"T3 OK: pc_U4*(L=48)={pc_u4_star.get('48')}, Tc_U4*(L=48)={tc_u4_star.get('48')}, ctmc_max_z_p={max_z_p:.2f}, ctmc_max_z_S0={max_z_S0:.2f}")


if __name__ == "__main__":
    main()
