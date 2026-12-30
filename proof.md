# Proof and Computational Analysis — PC-1358

**Problem:** [PC-1358](https://openrsi.foundation/openrsi-physics/commons/p/PC-001358/) — *Microscopic dynamical model and experimental observation of a Mpemba effect across a second-order phase transition*.

**Honest scope.** This is a **partial result** addressing the two principal open directions left after accepted community result [`PCR-3825`](https://github.com/OpenRSI-Foundation/physics-commons/issues/3825) (Yu & Qian, Dec 2026; all-to-all mean-field spin-slot Hamiltonian with 3-body coupling) and `arXiv:2502.01758v3` (Teza et al., Sec. 3.2–3.3): (A) **beyond-mean-field, strictly local, pairwise nearest-neighbor lattice dynamics** (2D square $z=4$ and 3D simple cubic $z=6$) with unconstrained Gibbs initial states (contrasting with already-settled late-time coarsening in `arXiv:2605.13564`); and (B) **quantitative finite quench-lag and matched-experiment feasibility bounds**. No new laboratory physical experiment was performed; experimental observation remains open.

---

## Theorem 1 — Exact No-Go for the Holtzman–Raz Mean-Field Antiferromagnetic Ising Model

In Holtzman & Raz (`arXiv:2204.03995v1`, Eqs. (A6)–(A7)), the bipartite mean-field Ising antiferromagnet in uniform field $h > 0$ ($J = -1$, $k_B = 1$) obeys:

$$\dot s = \tfrac{1}{4}\!\left[\tanh\!\tfrac{h-m+s}{T_b} - \tanh\!\tfrac{h-m-s}{T_b}\right] - \tfrac{s}{2}, \qquad \dot m = \tfrac{1}{4}\!\left[\tanh\!\tfrac{h-m-s}{T_b} + \tanh\!\tfrac{h-m+s}{T_b}\right] - \tfrac{m}{2}.$$

**Proof (verified symbolically in `scripts/prove_theorem_1.py`):**
1. **Invariance and stability boundary:** $\dot s|_{s=0} \equiv 0$. Differentiating in $s$ at $s=0$ yields $\partial_s \dot s|_{s=0,m} = \tfrac{1}{2}\!\left[T_b^{-1}\operatorname{sech}^2\!\left(\tfrac{h-m}{T_b}\right) - 1\right]$. For $0 < T_b < 1$, instability ($\partial_s \dot s|_{s=0} > 0$) holds iff $|h - m| < T_b \operatorname{arcosh}(T_b^{-1/2})$; the lower boundary is $m^{\mathrm{st}}(T_b, h) = h - T_b \operatorname{arcosh}(T_b^{-1/2})$.
2. **Strict monotonicity of flow on $s=0$:** $\dot m(0, m) = \tfrac{1}{2}[\tanh((h-m)/T_b) - m]$ satisfies
   $$\frac{\partial \dot m}{\partial m}\bigg|_{s=0} = -\tfrac{1}{2}\!\left[\frac{1}{T_b\cosh^2((h-m)/T_b)} + 1\right] < -\tfrac{1}{2} < 0$$
   unconditionally.
3. **Strict monotonicity of disordered equilibrium $m_{\mathrm{eq}}(T)$:** From $F(m, T) = \tanh((h-m)/T) - m = 0$, implicit differentiation gives
   $$\frac{dm_{\mathrm{eq}}}{dT} = -\frac{h - m_{\mathrm{eq}}}{T^2 \cosh^2((h-m_{\mathrm{eq}})/T)\left[1 + T^{-1}\cosh^{-2}((h-m_{\mathrm{eq}})/T)\right]} < 0$$
   for all $T > 0$ and $h > 0$ (since $m_{\mathrm{eq}} = \tanh((h-m_{\mathrm{eq}})/T) > 0$ implies $h > m_{\mathrm{eq}}$).
4. **Conclusion (cooling no-go):** For any two disordered temperatures $T_H > T_W > T_N(h)$ with $m_{\mathrm{eq}}(T_W) < m^{\mathrm{st}}(T_b, h)$, we have $0 < m_{\mathrm{eq}}(T_H) < m_{\mathrm{eq}}(T_W) < m^{\mathrm{st}}(T_b, h) < m_{\mathrm{eq}}(T_b)$. Because the 1D flow $\dot m(0, m) > 0$ on $[0, m^{\mathrm{st}}]$ is strictly order-preserving, the onset time
   $$t_c(T_0) = \int_{m_{\mathrm{eq}}(T_0)}^{m^{\mathrm{st}}(T_b, h)} \frac{dm}{\tfrac{1}{2}[\tanh((h-m)/T_b) - m]}$$
   satisfies $t_c(T_H) > t_c(T_W) > 0$ strictly. Thus no cooling Mpemba ordering can occur anywhere in $(h, T_b, T_H, T_W)$.
5. **Exact Laplace-limit reentrance bound:** Setting $m_{\mathrm{eq}}(T_N) = m^{\mathrm{st}}(T_N, h) = \sqrt{1 - T_N}$ gives $g(T) = \sqrt{1-T} + T\operatorname{arcosh}(T^{-1/2}) = h$. Its derivative $g'(T) = u - \coth u$ ($u = \operatorname{arcosh}(T^{-1/2})$) vanishes uniquely at $u^* \tanh u^* = 1$, where $T_{\max} = \operatorname{sech}^2 u^*$ and $h_{\max} = \tanh u^* + u^* \operatorname{sech}^2 u^* = u^* \approx 1.1996786403$ (residual $< 10^{-75}$). For $1 < h < h_{\max}$ there is a small lower reentrant root $T_{\mathrm{re,lo}}(h)$ (e.g., at $h=1.05$, checked across 5 bath temperatures in $(T_{\mathrm{re,lo}}, T_{\mathrm{re,hi}})$), where $m_{\mathrm{eq}}(0.9\, T_{\mathrm{re,lo}}) > m^{\mathrm{st}}(T_b, h)$ — hence heating starts already inside the unstable strip ($t_c = 0$).

**80-dps Arb certified benchmark $(h=0.5, T_b=0.2)$** (matching ISO C++17 `crosscheck.cpp` to $< 10^{-11}$):
- $m^{\mathrm{st}}(0.5, 0.2) = 0.2112729050$, $T_N(0.5) = 0.9346461367$ (identity residual $< 10^{-75}$), $m_{\mathrm{eq}}(0.2) > m^{\mathrm{st}}$.
- $t_c(\infty) = 0.5028173873 > t_c(2.0) = 0.1258574666 > t_c(1.6) = 0.0581194617 > t_c(1.4) = 0.0136633293 > 0$ (and $t_c(1.0) = 0$).
- Audit flags: `t_c(inf)/2 = 0.2514` matches HR22 Fig. 6 (`~0.252` MCS, factor-of-2 Glauber prefactor convention); HR22 Fig. 5(b) caption reads `Tb=0.5` ($m^{\mathrm{st}} = 0.0593$) while its rendered green line sits at $m^{\mathrm{st}} = 0.211$ ($T_b=0.2$).

---

## Theorem 2 — Strictly Local Nearest-Neighbor 2D Model, Exact Blume–Capel Mapping, and Onset Variance Law

On a periodic $L \times L$ square lattice ($z=4$; and simple cubic $z=6$ in Theorem 3), assign each site $i$ an Ising spin $\sigma_i \in \{-1, +1\}$ and two local binary conformational gates $(a_i, b_i)$, each closed ($0$, energy $0$, multiplicity $1$) or open ($1$, energy $E$, multiplicity $D$). Define the active indicator $g_i = \mathbb{I}(a_i = b_i)$ and effective spin $s_i = g_i \sigma_i \in \{-1, 0, +1\}$. The strictly local, translation-invariant, temperature-independent, pairwise Hamiltonian ($k_B = 1, J = 1$) is:

$$H = -J \sum_{\langle i, j \rangle} s_i s_j + E \sum_i (a_i + b_i).$$

No all-to-all couplings and no three-body interactions appear (in contrast to `PCR-3825`).

**Proof (`scripts/prove_theorem_2.py`):**
1. **Exact marginalization and Blume–Capel equivalence:** Summing over gate colors at fixed $s_i$ yields single-site Boltzmann weights conditioned on local neighbor sum $h_i = \sum_{j \in \mathcal{N}(i)} s_j$:
   $$W(0|h_i) = 4w, \qquad W(\pm 1|h_i) = (1 + w^2)e^{\pm \beta h_i}, \qquad w = D e^{-\beta E}.$$
   In equilibrium at inverse temperature $\beta$, this maps **identically** onto the canonical 2D spin-1 Blume–Capel model $H_{\mathrm{eff}} = -J\sum_{\langle i,j\rangle} s_i s_j + \Delta_{\mathrm{eff}}(\beta)\sum_i s_i^2$ with
   $$\Delta_{\mathrm{eff}}(\beta) = -\frac{1}{\beta}\ln\frac{1 + w^2}{4w}.$$
   SymPy verifies $W(\pm 1)/W(0) = e^{\beta(\pm h_i - \Delta_{\mathrm{eff}})}$ and $W(+1)/W(-1) = e^{2\beta h_i}$ identically.
2. **Exact detailed balance:** Under local Poisson clocks of rate $1$ (spin-only heat-bath flip on active sites) and rate $\gamma$ (full gate+spin heat-bath redraw), every single-site transition satisfies $\pi(s_i|h_i) P(s_i'|h_i) = \pi(s_i'|h_i) P(s_i|h_i)$ across all 9 local fields $h_i \in \{-4,\dots,4\}$ (80-dps Arb max residual $2.70\times 10^{-79}$; C++17 `2.84e-14`; exact $81\times 81$ $2\times 2$ CTMC generator flux error $< 10^{-13}$).
3. **Non-monotonic active fraction and second-order bath regime:** At $J=0$, $p_0(w) = (1+w^2)/(1+w)^2$ has derivative $2(w-1)/(1+w)^3$ and second derivative $1/4 > 0$ at $w=1$ ($p_0^{\min} = 1/2$, $T_W = E/\ln D$). Choosing $D=10, E=7, T_b=1.50, T_H=10.0$ gives $T_W = 7/\ln 10 \approx 3.040061$, $p_W^{(0)} = 0.500000$, $p_H^{(0)} = 0.720952$, $p_b^{(0)} = 0.842870$, $\Delta_{\mathrm{eff}}(T_b) = -1.479887$. Because $T_b = 1.50 > 2.46\, T_t$ (2D Blume–Capel tricritical point at $\Delta_t/J \approx 1.966, T_t/J \approx 0.608$, Beale 1986; Kwak et al. 2015), the bath isotherm lies deep in the pure second-order 2D Ising regime.
4. **Uncoupled density-threshold crossing, universal variance law, and exact $J=0$ null bounds:** At $J=0$, $\mu(t) = p_b + (p_0 - p_b)e^{-\gamma t}$ crosses the density threshold $p_c$ at $t_p = \gamma^{-1}\ln[(p_b - p_0)/(p_b - p_c)]$, with exact binomial variance $\mathrm{Var}(p(t)) = \mu(t)(1-\mu(t))/N$. By the delta method,
   $$N\,\mathrm{Var}(\tau_p) \longrightarrow \frac{p_c(1 - p_c)}{\gamma^2 (p_b - p_c)^2},$$
   independent of $p_0$. At $p_c = 0.800, \gamma = 0.05$: $t_p(\mathrm{HOT}) = 20.9036 < t_p(\mathrm{WARM}) = 41.5836$ — demonstrating that **`t_p` alone is a density-threshold crossing, not a phase-sensitive stability criterion**, since the same ranking holds with zero spin coupling. By contrast, at $J=0$ SymPy + 80-dps Arb prove three exact null bounds:
   - **No Fortuin–Kasteleyn wrapping:** spins are i.i.d. Bernoulli($1/2$), so the effective FK edge-occupation probability obeys $p_{\mathrm{FK,eff}}(p, \beta_b) = \tfrac{1}{2} p^2 (1 - e^{-2\beta_b}) \le \tfrac{1}{2} p_b^{(0)2}(1 - e^{-4/3}) = 0.261581 < \tfrac{1}{2} = p_{c,\mathrm{bond}}^{\mathrm{2D\,sq}}$ (and even at $p=1$, $0.368201 < \tfrac{1}{2}$), while same-spin active-site density obeys $p/2 \le \tfrac{1}{2} < p_{c,\mathrm{site}}^{\mathrm{2D\,sq}} = 0.592746$. Hence $P_{\mathrm{FK}}(t) \to 0$ in 2D at $J=0$.
   - **Bounded structure factor:** $S(0, t) = N\langle m^2\rangle = p(t) \le p_b^{(0)} = 0.842870 < 1$ for all $L$ and $t$.
   - **Monotone probe decay:** under an initial uniform bias $m_0$, $\dot m = -(1 + \gamma) m$, so $m(t) = m_0 e^{-(1+\gamma)t} \to 0$ with zero growth or turnaround.
5. **Mean-field/pair-approx overestimate flag:** Bethe–Peierls ($z=4$) gives pure 2D Ising $T_c^{\mathrm{BP}} = 2/\ln 2 \approx 2.8854$ (`+27.2%` above Onsager $2/\ln(1+\sqrt{2}) \approx 2.2692$), motivating full 2D lattice kinetic Monte Carlo.

---

## Theorem 3 — Converged 2D and 3D Local-Lattice Kinetic Monte Carlo

All simulations (`src/lattice_mc.cpp`, ISO C++17 `-O3 -Wall -Wextra -Werror`, exact pre-jump Gillespie recording, deterministic SplitMix64 seeds per trajectory, fixed-order reductions) start from **unconstrained** equilibrium Gibbs draws (Wolff cluster + local heat-bath warm-up; zero $m=0$ restriction).

1. **Exact $2\times 2$ CTMC validation:** Comparing 100,000 trajectories/arm ($\gamma=0.25$, 42 time points across HOT and WARM) against `scipy.linalg.expm` of the exact $81\times 81$ generator yields $\max |p_{\mathrm{MC}} - p_{\mathrm{ex}}| = 1.64\times 10^{-3}$ ($\max|z_p| = 2.48$) and $\max |S_{0,\mathrm{MC}} - S_{0,\mathrm{ex}}| = 1.31\times 10^{-2}$ ($\max|z_{S_0}| = 2.93$). (Note: this exact check caught and eliminated a classic post-jump Gillespie overshoot bug before production; see `log.md`.)
2. **Equilibrium phase characterization:**
   - Quenched 2D site-diluted Ising critical density at $T_b=1.50$ ($U_4^* = 0.6106901$, Kamieniarz & Blöte 1993): $p_c = 0.8015$ ($L=16$), $0.7987$ ($L=24$), $0.7981$ ($L=32$), $0.7996$ ($L=48$). We fix the reference threshold $p_c = 0.800$.
   - Annealed 2D continuous transition: $T_c(U_4^*) = 1.7871$ ($L=16$), $1.7886$ ($L=24$), $1.7882$ ($L=32$), $1.7896$ ($L=48$). At $L=32$, $T_b=1.50$ gives $p_{\mathrm{eq}} = 0.9696 \pm 0.0002$, $U_4 = 0.6665$, bimodal $P(m)$ peaks at $\pm 0.95$; $T_W=3.0401$ gives $p_{\mathrm{eq}} = 0.5302 \pm 0.0006$, $U_4 = 0.0066$, unimodal peak at $0$; $T_H=10.00$ gives $p_{\mathrm{eq}} = 0.7237 \pm 0.0005$, $U_4 = 0.0020$, unimodal peak at $0$.
3. **Finite-size scaling ($L = 16, 24, 32, 48, 64$, $N \le 4096$):**

| $\gamma$ | $L$ | $t_p(\mathrm{HOT})$ | $t_p(\mathrm{WARM})$ | $z$-sep | $N\mathrm{Var}(t_p)$ (H / W) | $t_{\mathrm{FK}}(1/2)$ (H / W) | $t_{m_{\mathrm{vis}}}$ (H / W) |
|---|---|---|---|---|---|---|---|
| 0.05 | 16 | $10.026 \pm 0.143$ | $24.063 \pm 0.145$ | 69.0 | 4162 / 4326 | 19.49 / 31.56 | 20.22 / 25.46 |
| 0.05 | 24 | $10.173 \pm 0.116$ | $24.288 \pm 0.115$ | 86.2 | 4658 / 4609 | 25.24 / 35.95 | 28.07 / 34.49 |
| 0.05 | 32 | $10.435 \pm 0.114$ | $24.336 \pm 0.098$ | 92.5 | 5349 / 3898 | 29.20 / 40.53 | 31.28 / 38.43 |
| 0.05 | 48 | $10.456 \pm 0.092$ | $24.449 \pm 0.091$ | 108.2 | 4722 / 4534 | 34.44 / 45.98 | 39.55 / 45.90 |
| 0.05 | 64 | $10.297 \pm 0.090$ | $24.480 \pm 0.091$ | 111.1 | 4628 / 4719 | 40.46 / 51.20 | 45.92 / 48.49 |
| 0.25 | 64 | $2.223 \pm 0.018$ | $5.051 \pm 0.017$ | 111.7 | 194 / 173 | — / — | — / — |
| 1.00 | 24 | $0.576 \pm 0.007$ | $1.297 \pm 0.006$ | 78.3 | 15.2 / 14.1 | — / — | **2.22 / 2.17** |
| 1.00 | 64 | $0.589 \pm 0.006$ | $1.294 \pm 0.005$ | 95.6 | 17.9 / 13.2 | — / — | — / — |

   Key beyond-mean-field findings (explicitly separating the **density-threshold crossing $t_p$** from **phase-sensitive ordering evidence**):
   - **Honest scope of $t_p$ (density-threshold crossing, NOT annealed stability change):** $t_p$ is the first-passage time across the static quenched-reference threshold $p = 0.800$ ($10.30$ vs $24.48$ at $\gamma=0.05, L=64$; $P(t_{p,H} < t_{p,W}) = 1.000$ on all paired trajectories at $L=32, 64$ and $\gamma \in \{0.05, 0.25, 1.00\}$). Because the same ranking occurs at $J=0$ (Theorem 2 item 4) and the annealed probe magnetization $\langle m(t)\rangle$ does **not** switch from decaying to growing at $t_p$, we explicitly treat $t_p$ as a **density-threshold crossing** rather than an annealed stability-change time. Its variance satisfies $\gamma^2 N\mathrm{Var}(t_p) \approx 11.6\text{–}14.5$, roughly $2.1\text{–}2.6\times$ above the coupled-equilibrium i.i.d. estimate $p_c(1-p_c)/(p_b^{\mathrm{eq}}-p_c)^2 = 5.56$, reflecting short-range clustering of active sites.
   - **Exact $J=0$ null-control MC (`data/mc_raw/j0_control.csv`, `data/mc_raw/j0_probe.csv`, $\gamma=0.05$):** Running the identical Gillespie engine at $J=0$ confirms both sides of this distinction:
     - Density crossing $t_p$ **still** orders `HOT < WARM`: $18.244 \pm 0.462$ vs $37.685 \pm 0.372$ ($L=16$), $20.028 \pm 0.363$ vs $41.108 \pm 0.345$ ($L=32$), $20.666 \pm 0.241$ vs $41.079 \pm 0.247$ ($L=64$, converging to exact $20.9036$ / $41.5836$).
     - Every **phase-sensitive** observable vanishes: `max fk_prob = 0.0000` across all $L \in \{16, 32, 64\}$ and both arms; `max S(0, t) <= 1.0188` (matching $p_b^{(0)} = 0.8429$); and probe $\langle m(t)\rangle$ ($m_0 = 0.08, L=32$) decays straight to $0$ matching $m_0 e^{-(1+\gamma)t}$ (`max |err| = 0.00322 / 0.00361`, `m(6.0) = -0.00033 / 0.00089`).
   - **Separate phase-sensitive evidence — Fortuin–Kasteleyn wrapping onset $t_{\mathrm{FK}}(1/2, L)$ & $t_{S(0)=20}$ (`data/mc_raw/fk_phase_sensitive.csv`, independent replication at $\gamma=0.05$):** Unlike $t_p$, both $t_{\mathrm{FK}}(1/2, L)$ and $t_{S(0)=20}$ do not exist at $J=0$. Across $L = 16, 24, 32, 48, 64$, `HOT` leads `WARM` at every size with an **$L$-independent FK lead**:

| $L$ | $n_{\mathrm{traj}}$ | $t_{\mathrm{FK}}(1/2)$ (H / W, 20-chunk JK SE) | Lead ($z$-sep) | $t_{S(0)=20}$ (H / W, JK SE) | Lead ($z$-sep) |
|---|---|---|---|---|---|
| 16 | 400 | $19.80 \pm 0.55$ / $30.74 \pm 0.82$ | 10.94 (11.1) | $16.18 \pm 1.66$ / $22.66 \pm 1.34$ | 6.48 (3.0) |
| 24 | 320 | $24.23 \pm 0.77$ / $37.43 \pm 3.47$ | 13.21 (3.7) | $14.98 \pm 0.99$ / $23.68 \pm 1.36$ | 8.70 (5.2) |
| 32 | 240 | $28.11 \pm 0.35$ / $41.13 \pm 2.48$ | 13.03 (5.2) | $15.55 \pm 0.87$ / $24.80 \pm 1.42$ | 9.25 (5.6) |
| 48 | 160 | $34.58 \pm 0.36$ / $45.60 \pm 0.38$ | 11.02 (21.0) | $13.10 \pm 1.34$ / $22.46 \pm 1.28$ | 9.36 (5.1) |
| 64 | 120 | $39.15 \pm 0.55$ / $52.70 \pm 4.98$ | 13.55 (2.7) | $14.29 \pm 1.36$ / $25.21 \pm 1.67$ | 10.92 (5.1) |

     *(The larger delete-$d$ JK SE at `L=64 WARM` reflects `fk_prob` fluctuating near `0.49 → 0.41 → 0.51` across `t=50.4–52.8` with $n_{\mathrm{traj}}=120$; the independent `quench_fss` dataset gives `10.71–12.07` lead across `L=16–64` with binomial-delta SE `0.23–0.68`, $z \approx 13.2\text{–}19.4$.)*
   - **Visible magnetization and Binder cumulant caveat:** $t_{m_{\mathrm{vis}}}$ ($|m|\ge 0.30$) **ties/inverts** at $\gamma=1.00, L=24$ (`2.22` vs `2.17`), confirming in 2D short-range dynamics that late-threshold observables can scramble the ranking. Zero-field $U_4(t)$ stays below $0.6107$ throughout $[0, 3/\gamma]$ due to multi-domain coarsening ($O(L^2)$ timescale).
   - **Probe-field response & frozen-gate stability audit (`data/mc_raw/quench_probe.csv`, `frozen_stability.csv`, `frozen_probe_t0.csv`):**
     - In the **annealed** probe test ($m_0 = 0.08, L=32$), `WARM` decays from $0.0806$ to $0.0677$ and turns upward at $t_{\min} = 6.60$ ($p=0.631$, $\gamma=0.05$; $0.12$ at $\gamma=0.25$; monotonic rise at $\gamma=1.00$), whereas `HOT` ($p_H=0.724$) rises monotonically from $t=0$ — **not** at $t_p \approx 10.3$ and $24.4$.
     - **Why — frozen-gate ($\gamma_{\mathrm{test}} = 0$) probe test (`L=32, m_0=0.08, T_b=1.50`):** Freezing the active-site geometry $\{g_i(t)\}$ at snapshot times $t_s$ resolves the mechanism directly. At $t_s=0$: `WARM` ($p=0.531$) decays monotonically $0.0796 \to 0.0257$ (keep: $0.0252$) by $\Delta t = 30.0$; `WARM` at $t_s=10.2$ ($p=0.677$) rises transiently to $0.0941$ ($\Delta t=6.0$) then turns over and decays to $0.0824$ ($\Delta t=30.0$); `HOT` at $t_s=0$ ($p=0.727$) exhibits transient short-range cluster alignment rising to $0.1184$ ($\Delta t=11.4$) before rolling over to $0.1150$ ($\Delta t=30.0$, keep: $0.1101$ at $\Delta t=29.4 \to 0.1079$), which annealed gate recruitment ($\gamma=0.05$) overtakes before it can decay. At $t_s=10.2$ (`HOT`, $p=0.801$) and $t_s=24.6$ (`WARM`, $p=0.801$), frozen-gate magnetization grows continuously to $0.1863$ and $0.1715$ ($\Delta t=30.0$; `HOT` $t_s=24.6, p=0.867$ reaches $0.2175$).
     - **Frozen-gate equilibrium spin-subsystem stability crossing ($U_4^{\mathrm{frozen}}(t) = U_4^* = 0.6106901$):** Equilibrating fresh spins with Wolff moves at $T_b=1.50$ on the frozen instantaneous gate configurations $\{g_i(t)\}$ along the $J=1, \gamma=0.05$ quench locates the spin-subsystem paramagnetic→ferromagnetic boundary at $t_{\mathrm{stab}}^{\mathrm{frozen}} = 9.74$ ($p=0.7997$) vs $24.34$ ($p=0.7985$) at $L=16$, and $10.08$ ($p=0.7977$) vs $24.13$ ($p=0.7975$) at $L=32$ — matching $p_c = 0.800$ to $\le 0.0025$ (showing that short-range gate clustering only mildly shifts the static spin-subsystem threshold while the **annealed** probe $\langle m(t)\rangle$ still differs due to transient alignment + ongoing gate recruitment).
4. **80-point $(\gamma, T_0)$ phase diagram ($L=32$):** Across all 8 rates $\gamma \in \{0.02, 0.05, 0.10, 0.25, 0.50, 1.00, 2.00, 5.00\}$, all 8 hot temperatures $T_0 \in \{4,5,6,8,10,12,16,20\}$ beat $T_W$ in $t_p$ at $>2\sigma$ (and $T_L=2.40 < T_W$ also beats $T_W$, confirming the non-monotonic U-shape around $T_W$).
5. **3D simple-cubic density-threshold & $S(0,t)$ check ($D=10, E=14, T_b=3.0, T_H=12.0, p_c=0.70$):** Quenched 3D Binder crossing lies near $0.698$; $p_W^{(0)} = 0.511 < p_H^{(0)} = 0.632 < 0.70 < p_b$. At $L=10,12$ and $\gamma \in \{0.05, 0.25, 1.00\}$, `HOT` crosses the density threshold $p=0.70$ `2.22x–2.42x` faster than `WARM` in all 6 runs (e.g., $\gamma=0.05, L=12$: $6.319 \pm 0.095$ vs $14.789 \pm 0.092$), and the phase-sensitive structure factor $S(0, t)$ at $t=32$ reaches $141.92$ (`HOT`) vs $75.51$ (`WARM`).

---

## Theorem 4 — Finite Quench-Lag Robustness and Warm-Trap Memory Erasure

Under Newton bath cooling $T_{\mathrm{bath}}(t) = T_b + (T_0 - T_b)e^{-t/\tau_q}$, a sample starting at $T_0 > T_c$ reaches $T_c$ at $t_{\mathrm{hit}} = \tau_q \ln[(T_0-T_b)/(T_c-T_b)]$, so the hot-vs-warm cooling-delay difference is

$$\Delta t_{\mathrm{hit}} = \tau_q \ln\frac{T_H - T_b}{T_W - T_b} = 1.708244\,\tau_q,$$

independent of $T_c$ (verified symbolically). In the uncoupled ODE $dp/du = p_0(T_{\mathrm{bath}}(u)) - p$ ($u = \gamma t$), naive delay addition predicts reversal at $(\gamma\tau_q)_{\mathrm{naive}} = (u_W(0) - u_H(0))/1.708244 = 0.605302$. **However**, as $T_{\mathrm{bath}}(u)$ sweeps past the minimum $T_W$, the hot sample loses memory into the $p=1/2$ warm trap ($p_{\min} \to 0.5016$ at $\gamma\tau_q = 10$). Exact RK4 bisection (cross-checked in C++17 to $<10^{-11}$) gives

$$(\gamma\tau_q)_c^{\mathrm{ODE}} = 0.243509 \quad (2.49\times \text{ stricter than naive } 0.605302).$$

Full 2D lattice MC ($L=32$, `data/mc_raw/quench_lag.csv`) confirms near-universal collapse of the **density-threshold crossing $t_p$** across a `20x` span of switching rates: $(\gamma\tau_q)_c^{\mathrm{MC}} = 0.22765$ ($\gamma=0.05$), $0.22327$ ($\gamma=0.25$), and $0.21962$ ($\gamma=1.00$), with $p_{\min}(\mathrm{HOT})$ dropping from $0.724$ ($\gamma\tau_q=0$) to $0.532$ ($\gamma\tau_q=3.0$). Crucially, `data/mc_raw/lag_fk_check.csv` ($L=32, \gamma=0.05$, $n_{\mathrm{traj}}=160$) confirms that the **phase-sensitive Fortuin–Kasteleyn wrapping time $t_{\mathrm{FK}}(1/2)$** reverses across essentially the same threshold: $(\gamma\tau_q)_c^{\mathrm{FK}} = 0.1845$ (vs $(\gamma\tau_q)_c^{t_p} = 0.2278$ in the same run), flipping from a $+11.45$ `HOT` lead at $\gamma\tau_q = 0$ (`28.15 ± 1.81` vs `39.60 ± 4.01`) and $+5.29$ at $0.10$ (`39.23 ± 3.13` vs `44.52 ± 0.42`) to a $-0.97$ tie/reversal at $0.20$ (`47.64 ± 0.63` vs `46.67 ± 0.95`), $-9.30$ at $0.40$ (`62.29 ± 0.57` vs `52.99 ± 0.44`), and $-24.26$ at $0.80$ (`93.06 ± 0.37` vs `68.80 ± 1.07`). This quantifies why slow ramps (e.g., DSC) erase both the density lead and the phase-sensitive spanning lead while fast quenches ($\gamma\tau_q \ll 0.18$) preserve them.

---

## Theorem 5 — Matched-Experiment Power, Calibration Tolerances, and Platform Feasibility

1. **Two-arm sample-size certificate (80-dps Arb):** For one-sided $5\sigma$ discovery ($\alpha = 2.8665\times 10^{-7}$) at $99\%$ power, $(z_{5\sigma} + z_{0.99})^2 = 53.675373$ (C++17 parity $<10^{-11}$). With readout jitter $\sigma_r = 0.05/\gamma$ and $10\%$ systematic gap margin, $M$ replicates per arm scales as $2(z_{5\sigma}+z_{0.99})^2(\sigma_u^2 + \sigma_r^2)/(0.9\,\Delta u)^2$. Distribution-free Hoeffding certification ($D_k \in [-2,2], \varepsilon = 10^{-3}$) requires $M = 52$ pairs.
2. **Calibration sensitivities (uncoupled $p_c=0.800$):** Because $T_W$ sits at the minimum of $p_0(T)$, $\partial p_0/\partial T|_{T_W} \equiv 0$ (first-order insensitivity!). Keeping unmatched bath-temperature drift between two separate chambers below $10\%$ of $\Delta u = 1.0340$ requires $|\Delta T_b|/T_b \le 0.83\%$ (matched-chamber common drift cancels at leading order).
3. **Platform mapping (strictly design estimates, not completed experiments):**
   - **Programmable CMOS p-bit arrays** (`arXiv:2606.25313`, $10^6$ p-bits, $10^{12}$ updates/s): exact hardware emulation of $L=64$ (`4,096` sites) with instant digital quench ($\gamma\tau_q < 10^{-3}$).
   - **Optically trapped 2D colloidal arrays:** microscopy-resolved $S(0,t)$ and $t_{\mathrm{FK}}$; requires electronic/laser potential switch faster than $0.2/\gamma$ (extending Kumar & Bechhoefer 2020's double-well colloid, which had no phase transition).
   - **Fe(II) spin-crossover molecular magnets:** naturally possess competing magnetic/nonmagnetic crystal-field degeneracies; requires ps–ns optical/laser T-jump (slow DSC fails Theorem 4).
   - **Quantum spin platforms** (`arXiv:2509.13451`, `10.1103/physrevlett.133.010402`, `arXiv:2401.15951`): observe quantum symmetry restoration / strong QME, distinct from classical second-order instability onset.

---

## Dynamic Primary-Source Audit & Limitations

`scripts/audit_literature.py` evaluates `10` recomputed checks (zero hardcoded `verified`/`confirmed` booleans), programmatically flagging **3 real items**: `AUD-02` (HR22 Eqs. (A6)–(A7) vs Fig. 6 factor-of-2 MCS convention), `AUD-03` (HR22 Fig. 5(b) caption `Tb=0.5` vs rendered green line `Tb=0.2`), and `AUD-10` ($z=4$ Bethe–Peierls `Tc=2.8854` vs Onsager `2.2692`, `+27.2%`), plus `15` `manual_reading_only` entries.

**Limitations:** No physical laboratory experiment was performed; finite-size 2D dynamics ran up to $L=64$ ($N=4096$) and 3D up to $L=12$ ($N=1728$); **$t_p$ is strictly a quenched-reference density-threshold crossing** ($p=0.800$ in 2D, $0.700$ in 3D) whose ordering already occurs at $J=0$ (confirmed analytically and by MC), NOT an annealed probe stability-change time; the annealed probe $\langle m(t)\rangle$ rises from $t=0$ for `HOT` and turns at $t=6.60$ for `WARM` ($\gamma=0.05$) due to transient short-range alignment plus annealed gate recruitment (while frozen-gate $U_4^{\mathrm{frozen}}(t)$ crosses $U_4^*$ at $p\approx 0.798\text{–}0.800$ and phase-sensitive $t_{\mathrm{FK}}(1/2, L)$ and $t_{S(0)=20}$ provide separate evidence absent at $J=0$); and zero-field $U_4(t)$ crossing requires $O(L^2)$ coarsening times beyond $[0, 3/\gamma]$.
