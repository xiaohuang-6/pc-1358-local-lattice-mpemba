# PC-1358 — Beyond-Mean-Field Local Lattice Mpemba Ordering, Finite Quench-Lag Bounds, and Matched-Experiment Feasibility

- **Problem:** [Physics Commons PC-1358](https://openrsi.foundation/openrsi-physics/commons/p/PC-001358/) (*Microscopic dynamical model and experimental observation of a Mpemba effect across a second-order phase transition*)
- **Scope:** **Partial result.** Builds explicitly on accepted mean-field submission [`PCR-3825`](https://github.com/OpenRSI-Foundation/physics-commons/issues/3825) (Yu & Qian, Dec 2026) and already-settled late-time coarsening work (`arXiv:2605.13564`, Akram et al., May 2026). Does **not** claim a completed laboratory experiment; the matched experimental observation across a continuous transition remains open.

## Headline Results

1. **Theorem 1 — Exact No-Go for Holtzman–Raz mean-field AF Ising (`scripts/prove_theorem_1.py`, `data/results_t1.json`).** Proves analytically (SymPy + 80-dps `python-flint` Arb) that in the bipartite mean-field Ising antiferromagnet (`arXiv:2204.03995`, Eqs. (A6)–(A7)), $\partial_m \dot m|_{s=0} < -1/2 < 0$ and $dm_{\mathrm{eq}}/dT < 0$ strictly for all $T > 0$, forbidding any cooling Mpemba ordering on the disordered side at any $(h, T_b)$. Discovers the exact Laplace-limit reentrance bound $h_{\max} = u^* \approx 1.1996786403$ ($u^* \tanh u^* = 1$) and verifies that the lower reentrant branch yields instantaneous onset ($t_c = 0$). Certifies $(h=0.5, T_b=0.2)$: $m^{\mathrm{st}} = 0.2112729050$, $T_N(0.5) = 0.9346461367$, $t_c(\infty) = 0.5028173873$ (flagging the factor-of-2 MCS convention vs HR22 Fig. 6 $\approx 0.252$ and Fig. 5(b) caption typo $T_b=0.5$ vs $0.2$).
2. **Theorem 2 — Strictly local 2D nearest-neighbor 3-level model (`scripts/prove_theorem_2.py`, `data/results_t2.json`).** Pairwise Hamiltonian $H = -J\sum_{\langle i,j\rangle} s_i s_j + E\sum_i(a_i+b_i)$ ($s_i = \mathbb{I}(a_i=b_i)\sigma_i \in \{-1,0,+1\}$, $D=10$, $E=7J$, $T_b=1.50J$, $T_W=7J/\ln 10 \approx 3.0401J$, $T_H=10J$) with zero all-to-all or 3-body couplings. Proves exact detailed balance across all 9 local fields (80-dps Arb error $2.70\times 10^{-79}$), exact equilibrium mapping onto the canonical 2D spin-1 Blume–Capel model ($T_b/T_t > 2.46$, strictly continuous 2D Ising regime), exact uncoupled onset & universal $N\mathrm{Var}(\tau_p) = p_c(1-p_c)/[\gamma^2(p_b-p_c)^2]$ law, and exact $81\times 81$ $2\times 2$ CTMC generator (detailed-balance flux error $<10^{-13}$).
3. **Theorem 3 — Converged 2D & 3D local-lattice kinetic Monte Carlo (`src/lattice_mc.cpp`, `scripts/analyze_t3_mc.py`, `data/results_t3_mc.json`).** Exact pre-jump Gillespie continuous-time dynamics from full unconstrained Gibbs draws (zero $m=0$ restriction!).
   - Exact $2\times 2$ CTMC validation ($10^5$ trajectories/arm, 42 points): $\max |z_p| = 2.48$, $\max |z_{S_0}| = 2.93$.
   - Quenched 2D critical density at $T_b=1.50$: $p_c(L=48) = 0.7996$ (Binder $U_4^* = 0.6106901$); annealed continuous transition $T_c(L=48) = 1.7896$; bimodal ordered $P(m)$ at $T_b$ vs unimodal disordered $P(m)$ at $T_W, T_H$.
   - Finite-size scaling ($L=16,24,32,48,64$; $\gamma=0.05,0.25,1.00$): at $\gamma=0.05, L=64$, $t_p(\mathrm{HOT})=10.297 \pm 0.090$ vs $t_p(\mathrm{WARM})=24.480 \pm 0.091$ (`2.38x`, `111.1σ`, `P(H<W)=1.000`, constant $N\mathrm{Var}(t_p) \approx 4.6\times 10^3$). Even at equal clock rates ($\gamma=1.00$), $t_p = 0.589$ vs $1.294$ (`2.20x`, `95.6σ`).
   - Three-timescale hierarchy beyond mean field: (i) $O(1)$ instability onset $t_p$; (ii) geometric Fortuin–Kasteleyn spanning onset $t_{\mathrm{FK}}(L)$ growing logarithmically with an **$L$-independent Mpemba lead `10.7–12.1`** ($\gamma=0.05$); (iii) late visible-magnetization crossing $t_{m_{\mathrm{vis}}}$ (which **ties/inverts** at $\gamma=1.00, L=24$: `2.22` vs `2.17`!), while probe-field bias ($m_0=0.08$) uncovers a **percolating-backbone enhancement** in `HOT` ($p_H=0.724 > p_{\mathrm{perc}}=0.593$) absent in `WARM` ($p_W=0.530 < p_{\mathrm{perc}}$, decay→growth turnaround at $t_{\min}=6.60$).
   - 80-point $(\gamma, T_0)$ phase diagram ($\gamma \in [0.02, 5.00]$): all 8 hot temperatures $T_0 \in [4, 20]$ beat $T_W$ across all 8 switching rates (a `250x` span), plus non-monotonic $T_L=2.40 < T_W$.
   - 3D simple-cubic universality ($L=10,12$, $D=10, E=14, T_b=3.0, T_H=12.0, p_c=0.70$): `2.22–2.42x` Mpemba speedup across all 6 $(\gamma, L)$ runs.
4. **Theorem 4 — Finite quench-lag threshold & memory erasure (`scripts/prove_theorem_4.py`, `data/results_t4.json`).** Under Newton bath cooling $T_{\mathrm{bath}}(t) = T_b + (T_0 - T_b)e^{-t/\tau_q}$, the ODE predicts reversal at $(\gamma\tau_q)_c = 0.243509$ — **`2.49x` stricter** than the naive thermal-delay bound $0.605302$ because slow cooling traps the hot sample near $T_W$ ($p_{\min} \to 0.5016$). Full 2D lattice MC ($L=32$) confirms universal collapse: $(\gamma\tau_q)_c = 0.2277, 0.2233, 0.2196$ for $\gamma=0.05, 0.25, 1.00$.
5. **Theorem 5 — Matched-experiment power & calibration tolerances (`scripts/prove_theorem_5.py`, `data/results_t5.json`).** 80-dps sample-size/power factor $(z_{5\sigma}+z_{0.99})^2 = 53.675373$, unmatched chamber bath-temperature tolerance $0.83\%$ (vs matched-chamber cancellation), distribution-free Hoeffding bound $M=52$ replicates/arm ($B=2, \varepsilon=10^{-3}$), and honest platform mapping (CMOS p-bits `arXiv:2606.25313`, optically trapped 2D colloids, spin-crossover crystals, vs quantum Mpemba).
6. **Dynamic primary-source audit (`scripts/audit_literature.py`, `data/audit_report.json`).** `10` recomputed checks (**`3` programmatically flagged**, zero hardcoded `verified`/`confirmed` booleans) + `15` `manual_reading_only` entries.

## Quick Verification

```bash
bash verify.sh
python3 -B scripts/tamper_tests.py
python3 -B scripts/build_manifest.py --verify
```

All code is Apache-2.0 (`LICENSE`); `verify.sh` compiles `src/crosscheck.cpp` with `-std=c++17 -O2 -Wall -Wextra -Werror` and verifies `T1`, `T2`, `T4`, `T5`, `T3` MC summaries, exact `2x2` CTMC parity, audit integrity, and `manifest.json` SHA-256 checksums.

## Files

- `proof.md` — full self-contained derivations, tables, honest scope, and limitations
- `src/lattice_mc.cpp` — zero-dependency ISO C++17 2D/3D local-lattice kinetic MC engine
- `src/crosscheck.cpp` — zero-dependency ISO C++17 analytical cross-check
- `scripts/` — SymPy/80-dps Arb theorem scripts, MC analyzer, dynamic audit, verifier, manifest builder, 30-test tamper suite
- `data/` — JSON certificates and compact deterministic CSV outputs (`data/mc_raw/`)
- `trace/events.jsonl` — redacted `pc-trace/1` provenance log
- `log.md`, `sources.md`, `verify.sh`, `manifest.json`, `LICENSE`
