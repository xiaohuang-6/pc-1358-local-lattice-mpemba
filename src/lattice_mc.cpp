// Zero-dependency ISO C++17 kinetic Monte Carlo engine for PC-1358:
// Strictly local, translation-invariant, pairwise nearest-neighbor 2D square-lattice
// (and 3D simple-cubic) 3-level annealed site-diluted Ising model.
//
// Microscopic Hamiltonian (k_B = 1, J = 1):
//   At each lattice site i: Ising spin sigma_i in {-1, +1} and two binary conformational
//   gates (a_i, b_i), each closed (0, energy 0, mult 1) or open (1, energy E, mult D).
//   Active indicator g_i = 1_{a_i == b_i}, effective spin s_i = g_i * sigma_i in {-1, 0, +1}.
//   H = -J * sum_<i,j> s_i s_j + E * sum_i (a_i + b_i).
//
// Marginalized over gate colors at fixed s_i, the exact Boltzmann weights for a site
// given local neighbor sum h_i = sum_{j in N(i)} s_j are:
//   s_i =  0: 4 * w,                 where w = D * exp(-beta * E)
//   s_i = +1: (1 + w^2) * exp(+beta * h_i)
//   s_i = -1: (1 + w^2) * exp(-beta * h_i)
//
// Heat-bath local dynamics (rate 1 per spin, rate gamma per full gate+spin site):
//   Satisfies exact detailed balance for every (beta, E, D, gamma).
//   Time t is measured in spin-clock units (1 unit = N spin-clock rings on average).
//
// Determinism: every trajectory uses an independent SplitMix64 seed derived solely
// from (experiment_tag, param_id, L, arm_id, traj_id), and reductions accumulate in
// fixed traj_id order, guaranteeing bit-for-bit reproducibility across thread counts.

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

namespace {

constexpr double kD = 10.0;
constexpr double kE = 7.0;
constexpr double kTb = 1.50;
constexpr double kTh = 10.0;
constexpr double kTw = kE / 2.3025850929940456840179914546843642076;  // 7 / ln(10)
constexpr double kU4Crit2D = 0.6106901;

struct Rng {
    uint64_t s;
    explicit Rng(uint64_t seed) : s(seed ? seed : 0x9e3779b97f4a7c15ULL) {}
    uint64_t next() {
        uint64_t z = (s += 0x9e3779b97f4a7c15ULL);
        z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
        z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
        return z ^ (z >> 31);
    }
    double u() { return static_cast<double>(next() >> 11) * (1.0 / 9007199254740992.0); }
    uint64_t idx(uint64_t n) { return next() % n; }
};

uint64_t make_seed(uint64_t tag, uint64_t p1, uint64_t p2, uint64_t p3, uint64_t traj) {
    uint64_t x = 0xD1B54A32D192ED03ULL ^ (tag * 0x9E3779B97F4A7C15ULL);
    x ^= (p1 + 0xBF58476D1CE4E5B9ULL) * 0x94D049BB133111EBULL;
    x ^= (p2 + 0x2545F4914F6CDD1DULL) * 0x6A09E667F3BCC909ULL;
    x ^= (p3 + 0xBB67AE8584CAA73BULL) * 0x3C6EF372FE94F82BULL;
    x ^= (traj + 0xA54FF53A5F1D36F1ULL) * 0x510E527FADE682D1ULL;
    Rng r(x);
    return r.next();
}

struct Lattice2D {
    int L, N;
    std::vector<int> nb;  // 4 neighbors per site
    explicit Lattice2D(int L_) : L(L_), N(L_ * L_), nb(4 * L_ * L_) {
        for (int y = 0; y < L; ++y) {
            for (int x = 0; x < L; ++x) {
                int i = y * L + x;
                nb[4 * i + 0] = y * L + ((x + 1) % L);
                nb[4 * i + 1] = y * L + ((x + L - 1) % L);
                nb[4 * i + 2] = ((y + 1) % L) * L + x;
                nb[4 * i + 3] = ((y + L - 1) % L) * L + x;
            }
        }
    }
    int hsum(const std::vector<int8_t>& s, int i) const {
        return s[nb[4 * i]] + s[nb[4 * i + 1]] + s[nb[4 * i + 2]] + s[nb[4 * i + 3]];
    }
};

struct Lattice3D {
    int L, N;
    std::vector<int> nb;  // 6 neighbors per site
    explicit Lattice3D(int L_) : L(L_), N(L_ * L_ * L_), nb(6 * L_ * L_ * L_) {
        for (int z = 0; z < L; ++z) {
            for (int y = 0; y < L; ++y) {
                for (int x = 0; x < L; ++x) {
                    int i = (z * L + y) * L + x;
                    nb[6 * i + 0] = (z * L + y) * L + ((x + 1) % L);
                    nb[6 * i + 1] = (z * L + y) * L + ((x + L - 1) % L);
                    nb[6 * i + 2] = (z * L + ((y + 1) % L)) * L + x;
                    nb[6 * i + 3] = (z * L + ((y + L - 1) % L)) * L + x;
                    nb[6 * i + 4] = (((z + 1) % L) * L + y) * L + x;
                    nb[6 * i + 5] = (((z + L - 1) % L) * L + y) * L + x;
                }
            }
        }
    }
    int hsum(const std::vector<int8_t>& s, int i) const {
        return s[nb[6 * i]] + s[nb[6 * i + 1]] + s[nb[6 * i + 2]] +
               s[nb[6 * i + 3]] + s[nb[6 * i + 4]] + s[nb[6 * i + 5]];
    }
};

struct HeatBathTab {
    double p_spin[9];   // index h + 4, P(s=+1 | h, active)
    double p_zero[9];   // index h + 4, P(s=0 | h)
    double p_plus[9];   // index h + 4, P(s=+1 | h)
    double p_add;       // Wolff bond probability 1 - exp(-2*beta)
    double p0;          // uncoupled active fraction (1+w^2)/(1+w)^2
    double beta, w;
    void init(double T, double D = kD, double E = kE) {
        beta = 1.0 / T;
        w = D * std::exp(-beta * E);
        double w2 = w * w;
        p0 = (1.0 + w2) / ((1.0 + w) * (1.0 + w));
        p_add = 1.0 - std::exp(-2.0 * beta);
        double W0 = 4.0 * w;
        for (int h = -4; h <= 4; ++h) {
            p_spin[h + 4] = 1.0 / (1.0 + std::exp(-2.0 * beta * h));
            double Wp = (1.0 + w2) * std::exp(beta * h);
            double Wm = (1.0 + w2) * std::exp(-beta * h);
            double Z = W0 + Wp + Wm;
            p_zero[h + 4] = W0 / Z;
            p_plus[h + 4] = (W0 + Wp) / Z;
        }
    }
};

struct HeatBathTab3D {
    double p_spin[13];
    double p_zero[13];
    double p_plus[13];
    double p_add;
    double p0;
    void init(double T, double D, double E) {
        double beta = 1.0 / T;
        double w = D * std::exp(-beta * E);
        double w2 = w * w;
        p0 = (1.0 + w2) / ((1.0 + w) * (1.0 + w));
        p_add = 1.0 - std::exp(-2.0 * beta);
        double W0 = 4.0 * w;
        for (int h = -6; h <= 6; ++h) {
            p_spin[h + 6] = 1.0 / (1.0 + std::exp(-2.0 * beta * h));
            double Wp = (1.0 + w2) * std::exp(beta * h);
            double Wm = (1.0 + w2) * std::exp(-beta * h);
            double Z = W0 + Wp + Wm;
            p_zero[h + 6] = W0 / Z;
            p_plus[h + 6] = (W0 + Wp) / Z;
        }
    }
};

void wolff_2d(const Lattice2D& lat, std::vector<int8_t>& s, double p_add, Rng& rng, std::vector<int>& stk) {
    int seed = static_cast<int>(rng.idx(static_cast<uint64_t>(lat.N)));
    int8_t old_s = s[seed];
    if (old_s == 0) return;
    s[seed] = static_cast<int8_t>(-old_s);
    stk.clear();
    stk.push_back(seed);
    while (!stk.empty()) {
        int i = stk.back();
        stk.pop_back();
        for (int k = 0; k < 4; ++k) {
            int j = lat.nb[4 * i + k];
            if (s[j] == old_s && rng.u() < p_add) {
                s[j] = static_cast<int8_t>(-old_s);
                stk.push_back(j);
            }
        }
    }
}

void wolff_3d(const Lattice3D& lat, std::vector<int8_t>& s, double p_add, Rng& rng, std::vector<int>& stk) {
    int seed = static_cast<int>(rng.idx(static_cast<uint64_t>(lat.N)));
    int8_t old_s = s[seed];
    if (old_s == 0) return;
    s[seed] = static_cast<int8_t>(-old_s);
    stk.clear();
    stk.push_back(seed);
    while (!stk.empty()) {
        int i = stk.back();
        stk.pop_back();
        for (int k = 0; k < 6; ++k) {
            int j = lat.nb[6 * i + k];
            if (s[j] == old_s && rng.u() < p_add) {
                s[j] = static_cast<int8_t>(-old_s);
                stk.push_back(j);
            }
        }
    }
}

void eq_sweep_2d(const Lattice2D& lat, std::vector<int8_t>& s, const HeatBathTab& tab, Rng& rng,
                 std::vector<int>& stk, int n_wolff = 2) {
    for (int k = 0; k < lat.N; ++k) {
        int i = static_cast<int>(rng.idx(static_cast<uint64_t>(lat.N)));
        int h = lat.hsum(s, i) + 4;
        double r = rng.u();
        s[i] = (r < tab.p_zero[h]) ? 0 : ((r < tab.p_plus[h]) ? 1 : -1);
    }
    for (int c = 0; c < n_wolff; ++c) wolff_2d(lat, s, tab.p_add, rng, stk);
}

void eq_sweep_3d(const Lattice3D& lat, std::vector<int8_t>& s, const HeatBathTab3D& tab, Rng& rng,
                 std::vector<int>& stk, int n_wolff = 2) {
    for (int k = 0; k < lat.N; ++k) {
        int i = static_cast<int>(rng.idx(static_cast<uint64_t>(lat.N)));
        int h = lat.hsum(s, i) + 6;
        double r = rng.u();
        s[i] = (r < tab.p_zero[h]) ? 0 : ((r < tab.p_plus[h]) ? 1 : -1);
    }
    for (int c = 0; c < n_wolff; ++c) wolff_3d(lat, s, tab.p_add, rng, stk);
}

// Fortuin-Kasteleyn periodic-wrapping check on 2D square lattice (x or y wrap).
// Two adjacent active sites with equal spin are bonded with probability p_bond = 1 - exp(-2*beta).
bool fk_wraps_2d(const Lattice2D& lat, const std::vector<int8_t>& s, double p_bond, Rng& rng,
                 std::vector<int>& par, std::vector<int>& wx, std::vector<int>& wy,
                 std::vector<int>& rnk) {
    const int L = lat.L;
    const int N = lat.N;
    par.resize(N);
    rnk.assign(N, 0);
    wx.assign(N, 0);
    wy.assign(N, 0);
    for (int i = 0; i < N; ++i) par[i] = i;

    auto find = [&](int a, int& ox, int& oy) {
        int cx = 0, cy = 0;
        int r = a;
        while (par[r] != r) {
            cx += wx[r];
            cy += wy[r];
            r = par[r];
        }
        // Path compression
        int u = a;
        int ax = 0, ay = 0;
        while (par[u] != r) {
            int p = par[u];
            int nx = wx[u], ny = wy[u];
            wx[u] = cx - ax;
            wy[u] = cy - ay;
            par[u] = r;
            ax += nx;
            ay += ny;
            u = p;
        }
        ox = cx;
        oy = cy;
        return r;
    };

    for (int y = 0; y < L; ++y) {
        for (int x = 0; x < L; ++x) {
            int i = y * L + x;
            int8_t si = s[i];
            if (si == 0) continue;
            // +x bond
            int jx = y * L + ((x + 1) % L);
            if (s[jx] == si && rng.u() < p_bond) {
                int oix, oiy, ojx, ojy;
                int ri = find(i, oix, oiy);
                int rj = find(jx, ojx, ojy);
                if (ri == rj) {
                    if (oix + 1 != ojx || oiy != ojy) return true;
                } else {
                    if (rnk[ri] < rnk[rj]) {
                        par[ri] = rj;
                        wx[ri] = ojx - oix - 1;
                        wy[ri] = ojy - oiy;
                    } else {
                        par[rj] = ri;
                        wx[rj] = oix + 1 - ojx;
                        wy[rj] = oiy - ojy;
                        if (rnk[ri] == rnk[rj]) ++rnk[ri];
                    }
                }
            }
            // +y bond
            int jy = ((y + 1) % L) * L + x;
            if (s[jy] == si && rng.u() < p_bond) {
                int oix, oiy, ojx, ojy;
                int ri = find(i, oix, oiy);
                int rj = find(jy, ojx, ojy);
                if (ri == rj) {
                    if (oix != ojx || oiy + 1 != ojy) return true;
                } else {
                    if (rnk[ri] < rnk[rj]) {
                        par[ri] = rj;
                        wx[ri] = ojx - oix;
                        wy[ri] = ojy - oiy - 1;
                    } else {
                        par[rj] = ri;
                        wx[rj] = oix - ojx;
                        wy[rj] = oiy + 1 - ojy;
                        if (rnk[ri] == rnk[rj]) ++rnk[ri];
                    }
                }
            }
        }
    }
    return false;
}

template <typename Fn>
void parallel_for_deterministic(int n, int nthreads, Fn&& fn) {
    if (nthreads <= 1 || n <= 1) {
        for (int i = 0; i < n; ++i) fn(i);
        return;
    }
    int nt = std::min(nthreads, n);
    std::vector<std::thread> ths;
    ths.reserve(nt);
    for (int t = 0; t < nt; ++t) {
        int lo = (t * n) / nt;
        int hi = ((t + 1) * n) / nt;
        ths.emplace_back([lo, hi, &fn]() {
            for (int i = lo; i < hi; ++i) fn(i);
        });
    }
    for (auto& th : ths) th.join();
}

// 1) Quenched 2D site-diluted Ising critical density pc(Tb)
void run_quenched_pc(const std::string& out_dir, int nthreads) {
    std::vector<int> Ls = {16, 24, 32, 48};
    std::vector<int> n_dis_map = {400, 240, 160, 100};
    std::vector<double> ps;
    for (int k = 0; k <= 14; ++k) ps.push_back(0.76 + 0.005 * k);  // 0.760 .. 0.830

    double p_add = 1.0 - std::exp(-2.0 / kTb);
    std::ofstream out(out_dir + "/quenched_pc.csv");
    out << std::setprecision(12);
    out << "L,p,n_dis,m2,m4,S0,U4,U4_se,chi_abs\n";

    for (size_t li = 0; li < Ls.size(); ++li) {
        int L = Ls[li];
        int nd = n_dis_map[li];
        Lattice2D lat(L);
        int n_eq = (L >= 48) ? 200 : 140;
        int n_meas = 100;
        for (size_t pi = 0; pi < ps.size(); ++pi) {
            double p = ps[pi];
            std::vector<double> d_m2(nd, 0.0), d_m4(nd, 0.0), d_ma(nd, 0.0);
            parallel_for_deterministic(nd, nthreads, [&](int d) {
                Rng rng(make_seed(1, static_cast<uint64_t>(L), pi, 0, static_cast<uint64_t>(d)));
                std::vector<int8_t> s(lat.N, 0);
                for (int i = 0; i < lat.N; ++i)
                    if (rng.u() < p) s[i] = (rng.u() < 0.5) ? 1 : -1;
                std::vector<int> stk;
                stk.reserve(lat.N);
                double sm2 = 0.0, sm4 = 0.0, sma = 0.0;
                for (int sw = 0; sw < n_eq + n_meas; ++sw) {
                    for (int c = 0; c < 4; ++c) wolff_2d(lat, s, p_add, rng, stk);
                    if (sw >= n_eq) {
                        int m = 0;
                        for (int i = 0; i < lat.N; ++i) m += s[i];
                        double md = static_cast<double>(m) / lat.N;
                        double md2 = md * md;
                        sm2 += md2;
                        sm4 += md2 * md2;
                        sma += std::fabs(md);
                    }
                }
                d_m2[d] = sm2 / n_meas;
                d_m4[d] = sm4 / n_meas;
                d_ma[d] = sma / n_meas;
            });
            double m2 = 0.0, m4 = 0.0, ma = 0.0;
            for (int d = 0; d < nd; ++d) { m2 += d_m2[d]; m4 += d_m4[d]; ma += d_ma[d]; }
            m2 /= nd; m4 /= nd; ma /= nd;
            double U4 = 1.0 - m4 / (3.0 * m2 * m2);
            // Jackknife SE for U4 across disorder realizations
            double jk_var = 0.0;
            double jk_mean = 0.0;
            std::vector<double> ujk(nd);
            for (int d = 0; d < nd; ++d) {
                double m2j = (m2 * nd - d_m2[d]) / (nd - 1);
                double m4j = (m4 * nd - d_m4[d]) / (nd - 1);
                ujk[d] = 1.0 - m4j / (3.0 * m2j * m2j);
                jk_mean += ujk[d];
            }
            jk_mean /= nd;
            for (int d = 0; d < nd; ++d) {
                double diff = ujk[d] - jk_mean;
                jk_var += diff * diff;
            }
            double U4_se = std::sqrt(((nd - 1.0) / nd) * jk_var);
            out << L << "," << p << "," << nd << "," << m2 << "," << m4 << ","
                << (lat.N * m2) << "," << U4 << "," << U4_se << ","
                << (lat.N * (m2 - ma * ma)) << "\n";
        }
    }
    std::fprintf(stderr, "Wrote quenched_pc.csv\n");
}

// 2) Full annealed 2D equilibrium curve & continuous-transition check + P(m) histogram
void run_annealed_eq(const std::string& out_dir, int nthreads) {
    std::vector<double> Ts = {
        1.50, 1.70, 1.76, 1.78, 1.787, 1.80, 1.82, 1.84, 1.86, 1.88, 1.90, 1.92,
        1.95, 2.00, 2.10, 2.25, 2.40, 2.60, kTw, 4.0, 5.0, 6.0, 8.0, 10.0, 12.0, 16.0, 20.0
    };
    std::vector<int> Ls = {16, 24, 32, 48};
    std::ofstream out(out_dir + "/annealed_eq.csv");
    out << std::setprecision(12);
    out << "L,T,p_eq,p_se,m2,m4,S0,U4,U4_se,abs_m,e_per_site,c_v\n";

    std::ofstream hout(out_dir + "/eq_hist.csv");
    hout << std::setprecision(12);
    hout << "L,T,bin_idx,m_center,prob\n";

    for (int L : Ls) {
        Lattice2D lat(L);
        int n_reps = (L == 32) ? 24 : ((L <= 24) ? 16 : 12);
        int n_eq = (L >= 48) ? 200 : 150;
        int n_meas = 200;
        for (size_t ti = 0; ti < Ts.size(); ++ti) {
            double T = Ts[ti];
            HeatBathTab tab;
            tab.init(T);
            std::vector<double> rp(n_reps), rm2(n_reps), rm4(n_reps), rma(n_reps), re(n_reps), re2(n_reps);
            bool save_hist = (L == 32 && (std::fabs(T - 1.50) < 1e-6 || std::fabs(T - 1.84) < 1e-6 ||
                                          std::fabs(T - kTw) < 1e-4 || std::fabs(T - 10.0) < 1e-6));
            constexpr int nbins = 41;
            std::vector<std::vector<uint64_t>> rhists(n_reps, std::vector<uint64_t>(nbins, 0));

            parallel_for_deterministic(n_reps, nthreads, [&](int r) {
                Rng rng(make_seed(2, static_cast<uint64_t>(L), ti, 0, static_cast<uint64_t>(r)));
                std::vector<int8_t> s(lat.N, 1);
                if (r % 2 == 1) {
                    for (int i = 0; i < lat.N; ++i)
                        s[i] = (rng.u() < tab.p0) ? ((rng.u() < 0.5) ? 1 : -1) : 0;
                }
                std::vector<int> stk;
                stk.reserve(lat.N);
                double sp = 0, sm2 = 0, sm4 = 0, sma = 0, se = 0, se2 = 0;
                for (int sw = 0; sw < n_eq + n_meas; ++sw) {
                    eq_sweep_2d(lat, s, tab, rng, stk, 3);
                    if (sw >= n_eq) {
                        int m = 0, act = 0, bond = 0;
                        for (int y = 0; y < L; ++y) {
                            for (int x = 0; x < L; ++x) {
                                int i = y * L + x;
                                int8_t si = s[i];
                                m += si;
                                act += (si != 0);
                                bond += si * (s[y * L + ((x + 1) % L)] + s[((y + 1) % L) * L + x]);
                            }
                        }
                        double md = static_cast<double>(m) / lat.N;
                        double md2 = md * md;
                        double ed = -static_cast<double>(bond) / lat.N;
                        sp += static_cast<double>(act) / lat.N;
                        sm2 += md2;
                        sm4 += md2 * md2;
                        sma += std::fabs(md);
                        se += ed;
                        se2 += ed * ed;
                        if (save_hist) {
                            int b = static_cast<int>(std::floor((md + 1.0) * 0.5 * (nbins - 1) + 0.5));
                            b = std::clamp(b, 0, nbins - 1);
                            rhists[r][b]++;
                        }
                    }
                }
                rp[r] = sp / n_meas;
                rm2[r] = sm2 / n_meas;
                rm4[r] = sm4 / n_meas;
                rma[r] = sma / n_meas;
                re[r] = se / n_meas;
                re2[r] = se2 / n_meas;
            });
            double p = 0, m2 = 0, m4 = 0, ma = 0, e = 0, e2 = 0;
            for (int r = 0; r < n_reps; ++r) {
                p += rp[r]; m2 += rm2[r]; m4 += rm4[r]; ma += rma[r]; e += re[r]; e2 += re2[r];
            }
            p /= n_reps; m2 /= n_reps; m4 /= n_reps; ma /= n_reps; e /= n_reps; e2 /= n_reps;
            double pvar = 0;
            for (int r = 0; r < n_reps; ++r) pvar += (rp[r] - p) * (rp[r] - p);
            double p_se = std::sqrt(pvar / (n_reps * (n_reps - 1.0)));
            double U4 = 1.0 - m4 / (3.0 * m2 * m2);
            double jk_mean = 0, jk_var = 0;
            std::vector<double> ujk(n_reps);
            for (int r = 0; r < n_reps; ++r) {
                double m2j = (m2 * n_reps - rm2[r]) / (n_reps - 1);
                double m4j = (m4 * n_reps - rm4[r]) / (n_reps - 1);
                ujk[r] = 1.0 - m4j / (3.0 * m2j * m2j);
                jk_mean += ujk[r];
            }
            jk_mean /= n_reps;
            for (int r = 0; r < n_reps; ++r) jk_var += (ujk[r] - jk_mean) * (ujk[r] - jk_mean);
            double U4_se = std::sqrt(((n_reps - 1.0) / n_reps) * jk_var);
            double cv = lat.N * (e2 - e * e) / (T * T);
            out << L << "," << T << "," << p << "," << p_se << "," << m2 << "," << m4 << ","
                << (lat.N * m2) << "," << U4 << "," << U4_se << "," << ma << "," << e << "," << cv << "\n";
            if (save_hist) {
                uint64_t tot = 0;
                std::vector<uint64_t> htot(nbins, 0);
                for (int r = 0; r < n_reps; ++r)
                    for (int b = 0; b < nbins; ++b) { htot[b] += rhists[r][b]; tot += rhists[r][b]; }
                for (int b = 0; b < nbins; ++b) {
                    double mc = -1.0 + 2.0 * b / (nbins - 1);
                    hout << L << "," << T << "," << b << "," << mc << ","
                         << (static_cast<double>(htot[b]) / tot) << "\n";
                }
            }
        }
    }
    std::fprintf(stderr, "Wrote annealed_eq.csv and eq_hist.csv\n");
}

struct TrajRecord {
    std::vector<double> p, S0, m4, abs_m, fk, m_signed;
    double t_p_cross;
    double t_m_vis;
};

TrajRecord run_single_quench_2d(const Lattice2D& lat, double T0, double gamma, double tmax,
                                int ngrid, int fk_stride, double pc_thresh, double m_vis_thresh,
                                double m0_bias, double tau_q, uint64_t seed) {
    Rng rng(seed);
    HeatBathTab tab0, tabb;
    tab0.init(T0);
    tabb.init(kTb);

    // Exact unconstrained equilibrium Gibbs preparation at T0
    std::vector<int8_t> s(lat.N, 0);
    for (int i = 0; i < lat.N; ++i)
        s[i] = (rng.u() < tab0.p0) ? ((rng.u() < 0.5) ? 1 : -1) : 0;
    std::vector<int> stk;
    stk.reserve(lat.N);
    int n_eq = (lat.L >= 48) ? 60 : 40;
    for (int sw = 0; sw < n_eq; ++sw) eq_sweep_2d(lat, s, tab0, rng, stk, 2);

    // Optional small probe-field magnetization bias m0_bias at t=0 (for linear-response instability test)
    if (m0_bias > 0.0) {
        int m_cur = 0;
        for (int i = 0; i < lat.N; ++i) m_cur += s[i];
        int target = static_cast<int>(std::llround(m0_bias * lat.N));
        while (m_cur < target) {
            int i = static_cast<int>(rng.idx(static_cast<uint64_t>(lat.N)));
            if (s[i] == -1) { s[i] = 1; m_cur += 2; }
        }
    }

    int m = 0, act = 0;
    for (int i = 0; i < lat.N; ++i) { m += s[i]; act += (s[i] != 0); }

    TrajRecord rec;
    rec.p.assign(ngrid + 1, 0.0);
    rec.S0.assign(ngrid + 1, 0.0);
    rec.m4.assign(ngrid + 1, 0.0);
    rec.abs_m.assign(ngrid + 1, 0.0);
    rec.fk.assign(ngrid + 1, 0.0);
    rec.m_signed.assign(ngrid + 1, 0.0);
    rec.t_p_cross = -1.0;
    rec.t_m_vis = -1.0;

    std::vector<int> par, rnk, wx_buf, wy_buf;

    const double p_gate = gamma / (1.0 + gamma);
    const double total_rate = static_cast<double>(lat.N) * (1.0 + gamma);
    const double inv_rate = 1.0 / total_rate;
    const double dt_grid = tmax / ngrid;
    const double p_bond_b = 1.0 - std::exp(-2.0 / kTb);

    double t = 0.0;
    int next_g = 0;
    double prev_p = static_cast<double>(act) / lat.N;
    double prev_t = 0.0;

    if (prev_p >= pc_thresh) rec.t_p_cross = 0.0;
    if (std::fabs(static_cast<double>(m) / lat.N) >= m_vis_thresh) rec.t_m_vis = 0.0;

    // For Newton bath cooling (tau_q > 0), update heat-bath table every grid slice
    HeatBathTab cur_tab = tabb;
    double cur_pbond = p_bond_b;
    int last_tab_g = -1;

    while (next_g <= ngrid) {
        if (tau_q > 0.0 && next_g != last_tab_g) {
            double Tcur = kTb + (T0 - kTb) * std::exp(-t / tau_q);
            cur_tab.init(Tcur);
            cur_pbond = 1.0 - std::exp(-2.0 / Tcur);
            last_tab_g = next_g;
        }

        // Exact Poisson waiting time for continuous-time Markov chain
        double u = rng.u();
        if (u < 1e-300) u = 1e-300;
        double t_next = t - std::log(u) * inv_rate;

        // Record pre-jump state s(t) at every grid point in [t, t_next)
        while (next_g <= ngrid && next_g * dt_grid <= t_next + 1e-12) {
            double pd = static_cast<double>(act) / lat.N;
            double md = static_cast<double>(m) / lat.N;
            double md2 = md * md;
            rec.p[next_g] = pd;
            rec.S0[next_g] = lat.N * md2;
            rec.m4[next_g] = md2 * md2;
            rec.abs_m[next_g] = std::fabs(md);
            rec.m_signed[next_g] = md;
            if (fk_stride > 0 && (next_g % fk_stride == 0)) {
                double pb = (tau_q > 0.0) ? cur_pbond : p_bond_b;
                rec.fk[next_g] = fk_wraps_2d(lat, s, pb, rng, par, wx_buf, wy_buf, rnk) ? 1.0 : 0.0;
            }
            ++next_g;
        }
        t = t_next;
        if (next_g > ngrid) break;

        int i = static_cast<int>(rng.idx(static_cast<uint64_t>(lat.N)));
        int h = lat.hsum(s, i) + 4;
        int8_t old_s = s[i];
        int8_t new_s = old_s;
        if (rng.u() < p_gate) {
            double r = rng.u();
            new_s = (r < cur_tab.p_zero[h]) ? 0 : ((r < cur_tab.p_plus[h]) ? 1 : -1);
        } else if (old_s != 0) {
            new_s = (rng.u() < cur_tab.p_spin[h]) ? 1 : -1;
        }
        if (new_s != old_s) {
            m += (new_s - old_s);
            act += ((new_s != 0) ? 1 : 0) - ((old_s != 0) ? 1 : 0);
            s[i] = new_s;
            double cur_p = static_cast<double>(act) / lat.N;
            if (rec.t_p_cross < 0.0 && prev_p < pc_thresh && cur_p >= pc_thresh) {
                double frac = (pc_thresh - prev_p) / (cur_p - prev_p);
                rec.t_p_cross = prev_t + frac * (t - prev_t);
            }
            if (rec.t_m_vis < 0.0 && std::fabs(static_cast<double>(m) / lat.N) >= m_vis_thresh) {
                rec.t_m_vis = t;
            }
            prev_p = cur_p;
            prev_t = t;
        }
    }
    return rec;
}

// 3) Finite-size-scaling quench runs (gamma = 0.05, 0.25, 1.00; L = 16, 24, 32, 48, 64)
void run_quench_fss(const std::string& out_dir, double pc_thresh, int nthreads) {
    std::vector<double> gammas = {0.05, 0.25, 1.00};
    std::vector<int> Ls = {16, 24, 32, 48, 64};
    std::vector<int> ntraj_map = {800, 600, 400, 240, 140};
    constexpr int ngrid = 100;
    constexpr int fk_stride = 2;  // 51 FK points
    constexpr double m_vis = 0.30;

    std::ofstream tout(out_dir + "/quench_fss_curves.csv");
    tout << std::setprecision(10);
    tout << "gamma,L,arm,T0,t,p_mean,p_var,S0_mean,m4_mean,U4,abs_m_mean,fk_prob\n";

    std::ofstream sout(out_dir + "/quench_fss_summary.csv");
    sout << std::setprecision(12);
    sout << "gamma,L,arm,T0,n_traj,n_pc_hit,tp_mean,tp_se,tp_var,N_tp_var,n_mvis_hit,tmvis_mean,tmvis_se,pc_thresh,m_vis\n";

    std::ofstream pout(out_dir + "/quench_tp_samples.csv");
    pout << std::setprecision(10);
    pout << "gamma,L,arm,traj_id,t_p,t_mvis\n";

    for (size_t gi = 0; gi < gammas.size(); ++gi) {
        double gamma = gammas[gi];
        double tmax = 3.0 / gamma;
        double dt = tmax / ngrid;
        for (size_t li = 0; li < Ls.size(); ++li) {
            int L = Ls[li];
            int ntraj = ntraj_map[li];
            Lattice2D lat(L);
            for (int arm = 0; arm < 2; ++arm) {
                double T0 = (arm == 0) ? kTh : kTw;
                std::string aname = (arm == 0) ? "HOT" : "WARM";
                std::vector<TrajRecord> recs(ntraj);
                parallel_for_deterministic(ntraj, nthreads, [&](int tr) {
                    uint64_t seed = make_seed(3, gi, static_cast<uint64_t>(L),
                                              static_cast<uint64_t>(arm), static_cast<uint64_t>(tr));
                    recs[tr] = run_single_quench_2d(lat, T0, gamma, tmax, ngrid, fk_stride,
                                                    pc_thresh, m_vis, 0.0, 0.0, seed);
                });
                // Fixed-order reduction
                for (int g = 0; g <= ngrid; ++g) {
                    double sp = 0, sp2 = 0, sS0 = 0, sm4 = 0, sma = 0, sfk = 0;
                    for (int tr = 0; tr < ntraj; ++tr) {
                        double pv = recs[tr].p[g];
                        sp += pv; sp2 += pv * pv;
                        sS0 += recs[tr].S0[g];
                        sm4 += recs[tr].m4[g];
                        sma += recs[tr].abs_m[g];
                        sfk += recs[tr].fk[g];
                    }
                    double pm = sp / ntraj;
                    double pvar = std::max(0.0, sp2 / ntraj - pm * pm);
                    double S0m = sS0 / ntraj;
                    double m2m = S0m / lat.N;
                    double m4m = sm4 / ntraj;
                    double U4 = (m2m > 0.0) ? (1.0 - m4m / (3.0 * m2m * m2m)) : 0.0;
                    double fk = (g % fk_stride == 0) ? (sfk / ntraj) : -1.0;
                    tout << gamma << "," << L << "," << aname << "," << T0 << "," << (g * dt) << ","
                         << pm << "," << pvar << "," << S0m << "," << m4m << "," << U4 << ","
                         << (sma / ntraj) << "," << fk << "\n";
                }
                double tp_sum = 0, tp_sq = 0, mv_sum = 0, mv_sq = 0;
                int nhit = 0, nmv = 0;
                for (int tr = 0; tr < ntraj; ++tr) {
                    double tp = recs[tr].t_p_cross;
                    double mv = recs[tr].t_m_vis;
                    if (L == 32 || L == 64) {
                        pout << gamma << "," << L << "," << aname << "," << tr << "," << tp << "," << mv << "\n";
                    }
                    if (tp >= 0.0) { tp_sum += tp; tp_sq += tp * tp; ++nhit; }
                    if (mv >= 0.0) { mv_sum += mv; mv_sq += mv * mv; ++nmv; }
                }
                double tp_m = (nhit > 0) ? tp_sum / nhit : -1.0;
                double tp_v = (nhit > 1) ? std::max(0.0, (tp_sq - nhit * tp_m * tp_m) / (nhit - 1.0)) : 0.0;
                double tp_se = (nhit > 1) ? std::sqrt(tp_v / nhit) : 0.0;
                double mv_m = (nmv > 0) ? mv_sum / nmv : -1.0;
                double mv_v = (nmv > 1) ? std::max(0.0, (mv_sq - nmv * mv_m * mv_m) / (nmv - 1.0)) : 0.0;
                double mv_se = (nmv > 1) ? std::sqrt(mv_v / nmv) : 0.0;
                sout << gamma << "," << L << "," << aname << "," << T0 << "," << ntraj << ","
                     << nhit << "," << tp_m << "," << tp_se << "," << tp_v << "," << (lat.N * tp_v) << ","
                     << nmv << "," << mv_m << "," << mv_se << "," << pc_thresh << "," << m_vis << "\n";
            }
        }
    }
    std::fprintf(stderr, "Wrote quench_fss_*.csv\n");
}

// 4) Probe-field linear-response instability turnaround <m(t)> at L=32 (exact finite-range HR criterion)
void run_probe_response(const std::string& out_dir, int nthreads) {
    const int L = 32;
    Lattice2D lat(L);
    std::vector<double> gammas = {0.05, 0.25, 1.00};
    std::vector<double> m0s = {0.08, 0.14};
    constexpr int ngrid = 100;
    constexpr int ntraj = 480;

    std::ofstream out(out_dir + "/quench_probe.csv");
    out << std::setprecision(10);
    out << "gamma,m0,arm,T0,t,p_mean,m_mean,m_se\n";

    for (size_t gi = 0; gi < gammas.size(); ++gi) {
        double gamma = gammas[gi];
        double tmax = 3.0 / gamma;
        double dt = tmax / ngrid;
        for (size_t mi = 0; mi < m0s.size(); ++mi) {
            double m0 = m0s[mi];
            if (mi == 1 && std::fabs(gamma - 0.05) > 1e-9) continue;  // check linearity at gamma=0.05
            for (int arm = 0; arm < 2; ++arm) {
                double T0 = (arm == 0) ? kTh : kTw;
                std::string aname = (arm == 0) ? "HOT" : "WARM";
                std::vector<TrajRecord> recs(ntraj);
                parallel_for_deterministic(ntraj, nthreads, [&](int tr) {
                    uint64_t seed = make_seed(4, gi * 10 + mi, static_cast<uint64_t>(L),
                                              static_cast<uint64_t>(arm), static_cast<uint64_t>(tr));
                    recs[tr] = run_single_quench_2d(lat, T0, gamma, tmax, ngrid, 0,
                                                    0.80, 0.30, m0, 0.0, seed);
                });
                for (int g = 0; g <= ngrid; ++g) {
                    double sp = 0, sm = 0, sm2 = 0;
                    for (int tr = 0; tr < ntraj; ++tr) {
                        sp += recs[tr].p[g];
                        double mv = recs[tr].m_signed[g];
                        sm += mv; sm2 += mv * mv;
                    }
                    double mm = sm / ntraj;
                    double mv = std::max(0.0, (sm2 - ntraj * mm * mm) / (ntraj - 1.0));
                    out << gamma << "," << m0 << "," << aname << "," << T0 << "," << (g * dt) << ","
                        << (sp / ntraj) << "," << mm << "," << std::sqrt(mv / ntraj) << "\n";
                }
            }
        }
    }
    std::fprintf(stderr, "Wrote quench_probe.csv\n");
}

// 5) Certified 2D (gamma, T0) Mpemba phase diagram at L = 32
void run_phase_diagram(const std::string& out_dir, double pc_thresh, int nthreads) {
    const int L = 32;
    Lattice2D lat(L);
    std::vector<double> gammas = {0.02, 0.05, 0.10, 0.25, 0.50, 1.00, 2.00, 5.00};
    std::vector<double> T0s = {2.40, kTw, 4.0, 5.0, 6.0, 8.0, 10.0, 12.0, 16.0, 20.0};
    constexpr int ngrid = 80;
    constexpr int fk_stride = 4;  // 21 FK points
    constexpr int ntraj = 160;

    std::ofstream out(out_dir + "/phase_diagram.csv");
    out << std::setprecision(10);
    out << "gamma,T0,p0_mean,n_traj,n_pc_hit,tp_mean,tp_se,t_fk_half,t_u4_crit,t_S_cross10\n";

    for (size_t gi = 0; gi < gammas.size(); ++gi) {
        double gamma = gammas[gi];
        double tmax = 3.0 / gamma;
        double dt = tmax / ngrid;
        for (size_t ti = 0; ti < T0s.size(); ++ti) {
            double T0 = T0s[ti];
            std::vector<TrajRecord> recs(ntraj);
            parallel_for_deterministic(ntraj, nthreads, [&](int tr) {
                uint64_t seed = make_seed(5, gi, ti, static_cast<uint64_t>(L), static_cast<uint64_t>(tr));
                recs[tr] = run_single_quench_2d(lat, T0, gamma, tmax, ngrid, fk_stride,
                                                pc_thresh, 0.30, 0.0, 0.0, seed);
            });
            double p0 = 0, tp_s = 0, tp_q = 0;
            int nh = 0;
            std::vector<double> fk_m(ngrid + 1, 0.0), u4_m(ngrid + 1, 0.0), s0_m(ngrid + 1, 0.0);
            for (int tr = 0; tr < ntraj; ++tr) {
                p0 += recs[tr].p[0];
                if (recs[tr].t_p_cross >= 0.0) {
                    tp_s += recs[tr].t_p_cross;
                    tp_q += recs[tr].t_p_cross * recs[tr].t_p_cross;
                    ++nh;
                }
                for (int g = 0; g <= ngrid; ++g) {
                    fk_m[g] += recs[tr].fk[g];
                    s0_m[g] += recs[tr].S0[g];
                    u4_m[g] += recs[tr].m4[g];
                }
            }
            p0 /= ntraj;
            double tp_m = (nh > 0) ? tp_s / nh : -1.0;
            double tp_v = (nh > 1) ? std::max(0.0, (tp_q - nh * tp_m * tp_m) / (nh - 1.0)) : 0.0;
            double tp_se = (nh > 1) ? std::sqrt(tp_v / nh) : 0.0;
            double t_fk = -1.0, t_u4 = -1.0, t_s10 = -1.0;
            for (int g = fk_stride; g <= ngrid; g += fk_stride) {
                double f0 = fk_m[g - fk_stride] / ntraj, f1 = fk_m[g] / ntraj;
                if (t_fk < 0.0 && f0 < 0.5 && f1 >= 0.5)
                    t_fk = (g - fk_stride) * dt + (0.5 - f0) / (f1 - f0) * fk_stride * dt;
            }
            for (int g = 1; g <= ngrid; ++g) {
                double Sprev = s0_m[g - 1] / ntraj, Scur = s0_m[g] / ntraj;
                double m2p = Sprev / lat.N, m2c = Scur / lat.N;
                double u0 = 1.0 - (u4_m[g - 1] / ntraj) / (3.0 * m2p * m2p);
                double u1 = 1.0 - (u4_m[g] / ntraj) / (3.0 * m2c * m2c);
                if (t_u4 < 0.0 && u0 < kU4Crit2D && u1 >= kU4Crit2D)
                    t_u4 = (g - 1) * dt + (kU4Crit2D - u0) / (u1 - u0) * dt;
                if (t_s10 < 0.0 && Sprev < 10.0 && Scur >= 10.0)
                    t_s10 = (g - 1) * dt + (10.0 - Sprev) / (Scur - Sprev) * dt;
            }
            out << gamma << "," << T0 << "," << p0 << "," << ntraj << "," << nh << ","
                << tp_m << "," << tp_se << "," << t_fk << "," << t_u4 << "," << t_s10 << "\n";
        }
    }
    std::fprintf(stderr, "Wrote phase_diagram.csv\n");
}

// 6) Finite quench-lag robustness: Newton bath cooling T_b(t) = Tb + (T0 - Tb) exp(-t/tau_q)
void run_quench_lag(const std::string& out_dir, double pc_thresh, int nthreads) {
    const int L = 32;
    Lattice2D lat(L);
    std::vector<double> gammas = {0.05, 0.25, 1.00};
    std::vector<double> gtq_list = {0.0, 0.02, 0.05, 0.10, 0.20, 0.40, 0.80, 1.50, 3.00};
    constexpr int ngrid = 120;
    constexpr int ntraj = 200;

    std::ofstream out(out_dir + "/quench_lag.csv");
    out << std::setprecision(10);
    out << "gamma,gamma_tau_q,tau_q,arm,n_traj,n_pc_hit,tp_mean,tp_se,p_min_mean\n";

    for (size_t gi = 0; gi < gammas.size(); ++gi) {
        double gamma = gammas[gi];
        for (size_t qi = 0; qi < gtq_list.size(); ++qi) {
            double gtq = gtq_list[qi];
            double tau_q = gtq / gamma;
            double tmax = (2.5 + 4.0 * gtq) / gamma;
            for (int arm = 0; arm < 2; ++arm) {
                double T0 = (arm == 0) ? kTh : kTw;
                std::string aname = (arm == 0) ? "HOT" : "WARM";
                std::vector<TrajRecord> recs(ntraj);
                parallel_for_deterministic(ntraj, nthreads, [&](int tr) {
                    uint64_t seed = make_seed(6, gi * 20 + qi, static_cast<uint64_t>(L),
                                              static_cast<uint64_t>(arm), static_cast<uint64_t>(tr));
                    recs[tr] = run_single_quench_2d(lat, T0, gamma, tmax, ngrid, 0,
                                                    pc_thresh, 0.30, 0.0, tau_q, seed);
                });
                double tp_s = 0, tp_q = 0, pmin_s = 0;
                int nh = 0;
                for (int tr = 0; tr < ntraj; ++tr) {
                    double pm = 1.0;
                    for (double pv : recs[tr].p) pm = std::min(pm, pv);
                    pmin_s += pm;
                    if (recs[tr].t_p_cross >= 0.0) {
                        tp_s += recs[tr].t_p_cross;
                        tp_q += recs[tr].t_p_cross * recs[tr].t_p_cross;
                        ++nh;
                    }
                }
                double tp_m = (nh > 0) ? tp_s / nh : -1.0;
                double tp_v = (nh > 1) ? std::max(0.0, (tp_q - nh * tp_m * tp_m) / (nh - 1.0)) : 0.0;
                double tp_se = (nh > 1) ? std::sqrt(tp_v / nh) : 0.0;
                out << gamma << "," << gtq << "," << tau_q << "," << aname << ","
                    << ntraj << "," << nh << "," << tp_m << "," << tp_se << ","
                    << (pmin_s / ntraj) << "\n";
            }
        }
    }
    std::fprintf(stderr, "Wrote quench_lag.csv\n");
}

// 7) 3D simple-cubic lattice check (dimensional universality: D=10, E=14, Tb=3.0, Tw=14/ln10, TH=20)
void run_cubic_3d(const std::string& out_dir, int nthreads) {
    const double D3 = 10.0, E3 = 14.0, Tb3 = 3.0;
    const double Tw3 = E3 / std::log(D3);
    const double Th3 = 12.0;
    std::vector<int> Ls = {10, 12};  // N = 1000, 1728
    std::vector<double> gammas = {0.05, 0.25, 1.00};
    constexpr int ngrid = 80;
    constexpr int ntraj = 160;
    constexpr double pc3 = 0.70;  // matches quenched 3D Binder crossing ~0.698 at Tb=3.0

    // First pin quenched 3D pc at Tb=3.0
    std::ofstream qout(out_dir + "/quenched_3d_pc.csv");
    qout << std::setprecision(10);
    qout << "L,p,U4\n";
    double p_add3 = 1.0 - std::exp(-2.0 / Tb3);
    for (int L : {8, 12}) {
        Lattice3D lat(L);
        for (int pi = 0; pi <= 10; ++pi) {
            double p = 0.62 + 0.02 * pi;
            int nd = 40;
            std::vector<double> dm2(nd), dm4(nd);
            parallel_for_deterministic(nd, nthreads, [&](int d) {
                Rng rng(make_seed(70, static_cast<uint64_t>(L), pi, 0, static_cast<uint64_t>(d)));
                std::vector<int8_t> s(lat.N, 0);
                for (int i = 0; i < lat.N; ++i)
                    if (rng.u() < p) s[i] = (rng.u() < 0.5) ? 1 : -1;
                std::vector<int> stk;
                double s2 = 0, s4 = 0;
                for (int sw = 0; sw < 140; ++sw) {
                    for (int c = 0; c < 4; ++c) wolff_3d(lat, s, p_add3, rng, stk);
                    if (sw >= 80) {
                        int m = 0;
                        for (int i = 0; i < lat.N; ++i) m += s[i];
                        double md = static_cast<double>(m) / lat.N;
                        s2 += md * md; s4 += md * md * md * md;
                    }
                }
                dm2[d] = s2 / 60.0; dm4[d] = s4 / 60.0;
            });
            double m2 = 0, m4 = 0;
            for (int d = 0; d < nd; ++d) { m2 += dm2[d]; m4 += dm4[d]; }
            m2 /= nd; m4 /= nd;
            qout << L << "," << p << "," << (1.0 - m4 / (3.0 * m2 * m2)) << "\n";
        }
    }

    std::ofstream out(out_dir + "/cubic_3d.csv");
    out << std::setprecision(10);
    out << "gamma,L,arm,T0,t,p_mean,S0_mean,U4,t_p_mean,t_p_se,pc_ref\n";

    HeatBathTab3D tabb;
    tabb.init(Tb3, D3, E3);
    for (size_t gi = 0; gi < gammas.size(); ++gi) {
        double gamma = gammas[gi];
        double tmax = 1.6 / gamma;
        double dt = tmax / ngrid;
        double p_gate = gamma / (1.0 + gamma);
        for (int L : Ls) {
            Lattice3D lat(L);
            double inv_rate = 1.0 / (lat.N * (1.0 + gamma));
            for (int arm = 0; arm < 2; ++arm) {
                double T0 = (arm == 0) ? Th3 : Tw3;
                std::string aname = (arm == 0) ? "HOT" : "WARM";
                HeatBathTab3D tab0;
                tab0.init(T0, D3, E3);
                std::vector<std::vector<double>> ps(ntraj, std::vector<double>(ngrid + 1));
                std::vector<std::vector<double>> S0s(ntraj, std::vector<double>(ngrid + 1));
                std::vector<std::vector<double>> m4s(ntraj, std::vector<double>(ngrid + 1));
                std::vector<double> tps(ntraj, -1.0);
                parallel_for_deterministic(ntraj, nthreads, [&](int tr) {
                    Rng rng(make_seed(7, gi, static_cast<uint64_t>(L), static_cast<uint64_t>(arm),
                                      static_cast<uint64_t>(tr)));
                    std::vector<int8_t> s(lat.N, 0);
                    for (int i = 0; i < lat.N; ++i)
                        s[i] = (rng.u() < tab0.p0) ? ((rng.u() < 0.5) ? 1 : -1) : 0;
                    std::vector<int> stk;
                    for (int sw = 0; sw < 30; ++sw) eq_sweep_3d(lat, s, tab0, rng, stk, 2);
                    int m = 0, act = 0;
                    for (int i = 0; i < lat.N; ++i) { m += s[i]; act += (s[i] != 0); }
                    double t = 0.0, prev_p = static_cast<double>(act) / lat.N, prev_t = 0.0;
                    if (prev_p >= pc3) tps[tr] = 0.0;
                    int next_g = 0;
                    while (next_g <= ngrid) {
                        double u = std::max(rng.u(), 1e-300);
                        double t_next = t - std::log(u) * inv_rate;
                        while (next_g <= ngrid && next_g * dt <= t_next + 1e-12) {
                            double md = static_cast<double>(m) / lat.N;
                            ps[tr][next_g] = static_cast<double>(act) / lat.N;
                            S0s[tr][next_g] = lat.N * md * md;
                            m4s[tr][next_g] = md * md * md * md;
                            ++next_g;
                        }
                        t = t_next;
                        if (next_g > ngrid) break;
                        int i = static_cast<int>(rng.idx(static_cast<uint64_t>(lat.N)));
                        int h = lat.hsum(s, i) + 6;
                        int8_t old_s = s[i], new_s = old_s;
                        if (rng.u() < p_gate) {
                            double r = rng.u();
                            new_s = (r < tabb.p_zero[h]) ? 0 : ((r < tabb.p_plus[h]) ? 1 : -1);
                        } else if (old_s != 0) {
                            new_s = (rng.u() < tabb.p_spin[h]) ? 1 : -1;
                        }
                        if (new_s != old_s) {
                            m += (new_s - old_s);
                            act += ((new_s != 0) ? 1 : 0) - ((old_s != 0) ? 1 : 0);
                            s[i] = new_s;
                            double cp = static_cast<double>(act) / lat.N;
                            if (tps[tr] < 0.0 && prev_p < pc3 && cp >= pc3)
                                tps[tr] = prev_t + (pc3 - prev_p) / (cp - prev_p) * (t - prev_t);
                            prev_p = cp;
                            prev_t = t;
                        }
                    }
                });
                double tpm = 0, tpq = 0;
                int nh = 0;
                for (int tr = 0; tr < ntraj; ++tr)
                    if (tps[tr] >= 0.0) { tpm += tps[tr]; tpq += tps[tr] * tps[tr]; ++nh; }
                tpm = (nh > 0) ? tpm / nh : -1.0;
                double tpse = (nh > 1) ? std::sqrt(std::max(0.0, (tpq - nh * tpm * tpm) / (nh - 1.0)) / nh) : 0.0;
                for (int g = 0; g <= ngrid; g += 5) {
                    double sp = 0, sS0 = 0, sm4 = 0;
                    for (int tr = 0; tr < ntraj; ++tr) { sp += ps[tr][g]; sS0 += S0s[tr][g]; sm4 += m4s[tr][g]; }
                    double S0m = sS0 / ntraj, m2m = S0m / lat.N;
                    double U4 = (m2m > 0.0) ? (1.0 - (sm4 / ntraj) / (3.0 * m2m * m2m)) : 0.0;
                    out << gamma << "," << L << "," << aname << "," << T0 << "," << (g * dt) << ","
                        << (sp / ntraj) << "," << S0m << "," << U4 << "," << tpm << "," << tpse << "," << pc3 << "\n";
                }
            }
        }
    }
    std::fprintf(stderr, "Wrote quenched_3d_pc.csv and cubic_3d.csv\n");
}

// 8) Exact 2x2 lattice (N=4, 3^4=81 states) CTMC validation vs Python matrix exponential
void run_ctmc_2x2(const std::string& out_dir, int nthreads) {
    Lattice2D lat(2);  // note: periodic 2x2 has 4 bonds per site (two double-bonds along x and y)
    const double gamma = 0.25;
    const double tmax = 4.0;
    constexpr int ngrid = 20;
    constexpr int ntraj = 100000;
    HeatBathTab tabb;
    tabb.init(kTb);

    std::ofstream out(out_dir + "/ctmc_2x2.csv");
    out << std::setprecision(10);
    out << "arm,T0,t,p_mean,p_se,S0_mean,S0_se,m4_mean\n";

    const double p_gate = gamma / (1.0 + gamma);
    const double inv_rate = 1.0 / (lat.N * (1.0 + gamma));
    const double dt = tmax / ngrid;

    for (int arm = 0; arm < 2; ++arm) {
        double T0 = (arm == 0) ? kTh : kTw;
        std::string aname = (arm == 0) ? "HOT" : "WARM";
        HeatBathTab tab0;
        tab0.init(T0);
        // Split across fixed chunks for deterministic summation
        int nchunks = std::max(1, nthreads);
        int per = ntraj / nchunks;
        std::vector<std::vector<double>> cp(nchunks, std::vector<double>(ngrid + 1, 0.0));
        std::vector<std::vector<double>> cp2(nchunks, std::vector<double>(ngrid + 1, 0.0));
        std::vector<std::vector<double>> cS(nchunks, std::vector<double>(ngrid + 1, 0.0));
        std::vector<std::vector<double>> cS2(nchunks, std::vector<double>(ngrid + 1, 0.0));
        std::vector<std::vector<double>> cm4(nchunks, std::vector<double>(ngrid + 1, 0.0));

        parallel_for_deterministic(nchunks, nchunks, [&](int ch) {
            Rng rng(make_seed(8, static_cast<uint64_t>(arm), static_cast<uint64_t>(ch), 0, 0));
            std::vector<int8_t> s(4, 0);
            std::vector<int> stk;
            // Exact enumeration of 81 states' Boltzmann weights at T0 for i.i.d. exact initial draw
            std::vector<double> cdf(81, 0.0);
            double Z0 = 0.0;
            for (int st = 0; st < 81; ++st) {
                int tmp = st;
                int8_t cfg[4];
                int nact = 0;
                for (int i = 0; i < 4; ++i) { cfg[i] = static_cast<int8_t>((tmp % 3) - 1); tmp /= 3; nact += (cfg[i] != 0); }
                // Pairwise energy: each site has 4 neighbors in nb[] (sum s_i s_j / 2)
                int e2 = 0;
                for (int i = 0; i < 4; ++i)
                    for (int k = 0; k < 4; ++k) e2 += cfg[i] * cfg[lat.nb[4 * i + k]];
                double energy = -0.5 * e2;
                double wdeg = std::pow(1.0 + tab0.w * tab0.w, nact) * std::pow(4.0 * tab0.w, 4 - nact);
                Z0 += wdeg * std::exp(-tab0.beta * energy);
                cdf[st] = Z0;
            }
            for (int st = 0; st < 81; ++st) cdf[st] /= Z0;

            for (int tr = 0; tr < per; ++tr) {
                double r0 = rng.u();
                int st = static_cast<int>(std::lower_bound(cdf.begin(), cdf.end(), r0) - cdf.begin());
                if (st >= 81) st = 80;
                int tmp = st, m = 0, act = 0;
                for (int i = 0; i < 4; ++i) { s[i] = static_cast<int8_t>((tmp % 3) - 1); tmp /= 3; m += s[i]; act += (s[i] != 0); }
                double t = 0.0;
                int next_g = 0;
                while (next_g <= ngrid) {
                    double u = std::max(rng.u(), 1e-300);
                    double t_next = t - std::log(u) * inv_rate;
                    while (next_g <= ngrid && next_g * dt <= t_next + 1e-12) {
                        double pd = act * 0.25;
                        double md = m * 0.25;
                        double S0 = 4.0 * md * md;
                        cp[ch][next_g] += pd;
                        cp2[ch][next_g] += pd * pd;
                        cS[ch][next_g] += S0;
                        cS2[ch][next_g] += S0 * S0;
                        cm4[ch][next_g] += md * md * md * md;
                        ++next_g;
                    }
                    t = t_next;
                    if (next_g > ngrid) break;
                    int i = static_cast<int>(rng.idx(4));
                    int h = lat.hsum(s, i) + 4;
                    int8_t old_s = s[i], new_s = old_s;
                    if (rng.u() < p_gate) {
                        double r = rng.u();
                        new_s = (r < tabb.p_zero[h]) ? 0 : ((r < tabb.p_plus[h]) ? 1 : -1);
                    } else if (old_s != 0) {
                        new_s = (rng.u() < tabb.p_spin[h]) ? 1 : -1;
                    }
                    if (new_s != old_s) {
                        m += (new_s - old_s);
                        act += ((new_s != 0) ? 1 : 0) - ((old_s != 0) ? 1 : 0);
                        s[i] = new_s;
                    }
                }
            }
        });
        int tot = per * nchunks;
        for (int g = 0; g <= ngrid; ++g) {
            double sp = 0, sp2 = 0, sS = 0, sS2 = 0, sm4 = 0;
            for (int ch = 0; ch < nchunks; ++ch) {
                sp += cp[ch][g]; sp2 += cp2[ch][g];
                sS += cS[ch][g]; sS2 += cS2[ch][g];
                sm4 += cm4[ch][g];
            }
            double pm = sp / tot, Sm = sS / tot;
            double pv = std::max(0.0, sp2 / tot - pm * pm);
            double Sv = std::max(0.0, sS2 / tot - Sm * Sm);
            out << aname << "," << T0 << "," << (g * dt) << ","
                << pm << "," << std::sqrt(pv / tot) << ","
                << Sm << "," << std::sqrt(Sv / tot) << "," << (sm4 / tot) << "\n";
        }
    }
    std::fprintf(stderr, "Wrote ctmc_2x2.csv\n");
}

// 9) Revision-1 reviewer checks:
//    (a) Exact J=0 null control (density crossing t_p still orders, FK wrapping/S0/probe vanish!)
//    (b) Separate phase-sensitive FK wrapping onset t_FK(1/2, L) & t_S20 with chunk-jackknife SE
//    (c) Frozen-gate (gamma=0) equilibrium U4_frozen(t) stability audit along J=1 quench
//    (d) Frozen-gate (gamma=0) probe magnetization m(dt) separating local alignment vs gate recruitment
//    (e) Finite quench-lag check for phase-sensitive t_FK(1/2, L=32) reversal under slow cooling

TrajRecord run_single_quench_2d_j0(const Lattice2D& lat, double T0, double gamma, double tmax,
                                   int ngrid, int fk_stride, double pc_thresh, double m0_bias,
                                   uint64_t seed) {
    Rng rng(seed);
    HeatBathTab tab0, tabb;
    tab0.init(T0);
    tabb.init(kTb);

    // Exact J=0 equilibrium draw: i.i.d. active prob p0, symmetric spin +-1
    std::vector<int8_t> s(lat.N, 0);
    for (int i = 0; i < lat.N; ++i)
        s[i] = (rng.u() < tab0.p0) ? ((rng.u() < 0.5) ? 1 : -1) : 0;

    if (m0_bias > 0.0) {
        int m_cur = 0;
        for (int i = 0; i < lat.N; ++i) m_cur += s[i];
        int target = static_cast<int>(std::llround(m0_bias * lat.N));
        while (m_cur < target) {
            int i = static_cast<int>(rng.idx(static_cast<uint64_t>(lat.N)));
            if (s[i] == -1) { s[i] = 1; m_cur += 2; }
        }
        while (m_cur > target) {
            int i = static_cast<int>(rng.idx(static_cast<uint64_t>(lat.N)));
            if (s[i] == 1) { s[i] = -1; m_cur -= 2; }
        }
    }

    int m = 0, act = 0;
    for (int i = 0; i < lat.N; ++i) { m += s[i]; act += (s[i] != 0); }

    TrajRecord rec;
    rec.p.assign(ngrid + 1, 0.0);
    rec.S0.assign(ngrid + 1, 0.0);
    rec.m4.assign(ngrid + 1, 0.0);
    rec.abs_m.assign(ngrid + 1, 0.0);
    rec.fk.assign(ngrid + 1, 0.0);
    rec.m_signed.assign(ngrid + 1, 0.0);
    rec.t_p_cross = -1.0;
    rec.t_m_vis = -1.0;

    std::vector<int> par, rnk, wx_buf, wy_buf;
    const double p_gate = gamma / (1.0 + gamma);
    const double inv_rate = 1.0 / (static_cast<double>(lat.N) * (1.0 + gamma));
    const double dt_grid = tmax / ngrid;
    const double p_bond_b = 1.0 - std::exp(-2.0 / kTb);  // identical FK test bond prob as J=1
    const double p0_b = tabb.p0;
    const double p_zero_b = 1.0 - p0_b;
    const double p_plus_b = p_zero_b + 0.5 * p0_b;

    double t = 0.0, prev_p = static_cast<double>(act) / lat.N, prev_t = 0.0;
    if (prev_p >= pc_thresh) rec.t_p_cross = 0.0;
    int next_g = 0;
    while (next_g <= ngrid) {
        double u = std::max(rng.u(), 1e-300);
        double t_next = t - std::log(u) * inv_rate;
        while (next_g <= ngrid && next_g * dt_grid <= t_next + 1e-12) {
            double pd = static_cast<double>(act) / lat.N;
            double md = static_cast<double>(m) / lat.N;
            double md2 = md * md;
            rec.p[next_g] = pd;
            rec.S0[next_g] = lat.N * md2;
            rec.m4[next_g] = md2 * md2;
            rec.abs_m[next_g] = std::fabs(md);
            rec.m_signed[next_g] = md;
            if (fk_stride > 0 && (next_g % fk_stride == 0)) {
                rec.fk[next_g] = fk_wraps_2d(lat, s, p_bond_b, rng, par, wx_buf, wy_buf, rnk) ? 1.0 : 0.0;
            }
            ++next_g;
        }
        t = t_next;
        if (next_g > ngrid) break;

        int i = static_cast<int>(rng.idx(static_cast<uint64_t>(lat.N)));
        int8_t old_s = s[i], new_s = old_s;
        if (rng.u() < p_gate) {
            double r = rng.u();
            new_s = (r < p_zero_b) ? 0 : ((r < p_plus_b) ? 1 : -1);
        } else if (old_s != 0) {
            new_s = (rng.u() < 0.5) ? 1 : -1;
        }
        if (new_s != old_s) {
            m += (new_s - old_s);
            act += ((new_s != 0) ? 1 : 0) - ((old_s != 0) ? 1 : 0);
            s[i] = new_s;
            double cur_p = static_cast<double>(act) / lat.N;
            if (rec.t_p_cross < 0.0 && prev_p < pc_thresh && cur_p >= pc_thresh) {
                rec.t_p_cross = prev_t + (pc_thresh - prev_p) / (cur_p - prev_p) * (t - prev_t);
            }
            prev_p = cur_p;
            prev_t = t;
        }
    }
    return rec;
}

double find_crossing_vec(const std::vector<double>& ts, const std::vector<double>& ys, double target) {
    for (size_t k = 1; k < ts.size(); ++k) {
        if (ys[k - 1] < target && ys[k] >= target) {
            return ts[k - 1] + (target - ys[k - 1]) / (ys[k] - ys[k - 1]) * (ts[k] - ts[k - 1]);
        }
    }
    return -1.0;
}

void run_j0_control(const std::string& out_dir, double pc_thresh, int nthreads) {
    const double gamma = 0.05;
    const double tmax = 3.0 / gamma;
    constexpr int ngrid = 100;
    constexpr int fk_stride = 5;
    const double dt = tmax / ngrid;
    std::vector<int> Ls = {16, 32, 64};
    std::vector<int> ntraj_map = {400, 240, 140};

    std::ofstream out(out_dir + "/j0_control.csv");
    out << std::setprecision(10);
    out << "L,arm,T0,t,p_mean,p_var,S0_mean,m4_mean,U4,fk_prob,t_p_mean,t_p_se,n_traj,n_pc_hit\n";

    for (size_t li = 0; li < Ls.size(); ++li) {
        int L = Ls[li];
        int ntraj = ntraj_map[li];
        Lattice2D lat(L);
        for (int arm = 0; arm < 2; ++arm) {
            double T0 = (arm == 0) ? kTh : kTw;
            std::string aname = (arm == 0) ? "HOT" : "WARM";
            std::vector<TrajRecord> recs(ntraj);
            parallel_for_deterministic(ntraj, nthreads, [&](int tr) {
                uint64_t seed = make_seed(90, static_cast<uint64_t>(L), 0, static_cast<uint64_t>(arm), static_cast<uint64_t>(tr));
                recs[tr] = run_single_quench_2d_j0(lat, T0, gamma, tmax, ngrid, fk_stride, pc_thresh, 0.0, seed);
            });
            double tp_s = 0.0, tp_q = 0.0;
            int nh = 0;
            for (int tr = 0; tr < ntraj; ++tr) {
                if (recs[tr].t_p_cross >= 0.0) {
                    tp_s += recs[tr].t_p_cross;
                    tp_q += recs[tr].t_p_cross * recs[tr].t_p_cross;
                    ++nh;
                }
            }
            double tp_m = (nh > 0) ? tp_s / nh : -1.0;
            double tp_v = (nh > 1) ? std::max(0.0, (tp_q - nh * tp_m * tp_m) / (nh - 1.0)) : 0.0;
            double tp_se = (nh > 1) ? std::sqrt(tp_v / nh) : 0.0;
            for (int g = 0; g <= ngrid; g += fk_stride) {
                double sp = 0.0, sp2 = 0.0, sS0 = 0.0, sm4 = 0.0, sfk = 0.0;
                for (int tr = 0; tr < ntraj; ++tr) {
                    double pv = recs[tr].p[g];
                    sp += pv; sp2 += pv * pv;
                    sS0 += recs[tr].S0[g];
                    sm4 += recs[tr].m4[g];
                    sfk += recs[tr].fk[g];
                }
                double pm = sp / ntraj;
                double pvar = std::max(0.0, sp2 / ntraj - pm * pm);
                double S0m = sS0 / ntraj;
                double m2m = S0m / lat.N;
                double m4m = sm4 / ntraj;
                double U4 = (m2m > 0.0) ? (1.0 - m4m / (3.0 * m2m * m2m)) : 0.0;
                out << L << "," << aname << "," << T0 << "," << (g * dt) << ","
                    << pm << "," << pvar << "," << S0m << "," << m4m << "," << U4 << ","
                    << (sfk / ntraj) << "," << tp_m << "," << tp_se << "," << ntraj << "," << nh << "\n";
            }
        }
    }
    std::fprintf(stderr, "Wrote j0_control.csv\n");

    // J=0 probe test at L=32, gamma=0.05, m0=0.08
    Lattice2D lat32(32);
    constexpr int ntraj_p = 400;
    constexpr double m0 = 0.08;
    std::ofstream pout(out_dir + "/j0_probe.csv");
    pout << std::setprecision(10);
    pout << "gamma,m0,arm,T0,t,p_mean,m_mean,m_se,m_exact_j0\n";
    for (int arm = 0; arm < 2; ++arm) {
        double T0 = (arm == 0) ? kTh : kTw;
        std::string aname = (arm == 0) ? "HOT" : "WARM";
        std::vector<TrajRecord> recs(ntraj_p);
        parallel_for_deterministic(ntraj_p, nthreads, [&](int tr) {
            uint64_t seed = make_seed(91, 32, 1, static_cast<uint64_t>(arm), static_cast<uint64_t>(tr));
            recs[tr] = run_single_quench_2d_j0(lat32, T0, gamma, tmax, ngrid, 0, pc_thresh, m0, seed);
        });
        for (int g = 0; g <= ngrid; g += 2) {
            double sp = 0.0, sm = 0.0, sm2 = 0.0;
            for (int tr = 0; tr < ntraj_p; ++tr) {
                sp += recs[tr].p[g];
                double mv = recs[tr].m_signed[g];
                sm += mv; sm2 += mv * mv;
            }
            double mm = sm / ntraj_p;
            double mv = std::max(0.0, (sm2 - ntraj_p * mm * mm) / (ntraj_p - 1.0));
            double t = g * dt;
            double m_ex = m0 * std::exp(-(1.0 + gamma) * t);
            pout << gamma << "," << m0 << "," << aname << "," << T0 << "," << t << ","
                 << (sp / ntraj_p) << "," << mm << "," << std::sqrt(mv / ntraj_p) << "," << m_ex << "\n";
        }
    }
    std::fprintf(stderr, "Wrote j0_probe.csv\n");
}

void run_fk_phase_sensitive(const std::string& out_dir, double pc_thresh, int nthreads) {
    const double gamma = 0.05;
    const double tmax = 3.0 / gamma;
    constexpr int ngrid = 100;
    constexpr int fk_stride = 2;
    const double dt = tmax / ngrid;
    constexpr int nchunks = 20;
    std::vector<int> Ls = {16, 24, 32, 48, 64};
    std::vector<int> ntraj_map = {400, 320, 240, 160, 120};

    std::ofstream out(out_dir + "/fk_phase_sensitive.csv");
    out << std::setprecision(10);
    out << "L,arm,T0,t,p_mean,fk_prob,fk_se,S0_mean,S0_se,t_fk_half,t_fk_half_se,t_S20,t_S20_se,t_p_mean,t_p_se,n_traj\n";

    for (size_t li = 0; li < Ls.size(); ++li) {
        int L = Ls[li];
        int ntraj = ntraj_map[li];
        Lattice2D lat(L);
        for (int arm = 0; arm < 2; ++arm) {
            double T0 = (arm == 0) ? kTh : kTw;
            std::string aname = (arm == 0) ? "HOT" : "WARM";
            std::vector<TrajRecord> recs(ntraj);
            parallel_for_deterministic(ntraj, nthreads, [&](int tr) {
                uint64_t seed = make_seed(92, static_cast<uint64_t>(L), 0, static_cast<uint64_t>(arm), static_cast<uint64_t>(tr));
                recs[tr] = run_single_quench_2d(lat, T0, gamma, tmax, ngrid, fk_stride, pc_thresh, 0.30, 0.0, 0.0, seed);
            });
            std::vector<double> ts_fk, fk_all, S0_all, fk_se_all, S0_se_all, p_all;
            std::vector<int> g_idx;
            for (int g = 0; g <= ngrid; g += fk_stride) {
                g_idx.push_back(g);
                ts_fk.push_back(g * dt);
                double sp = 0.0, sfk = 0.0, sS0 = 0.0, sS02 = 0.0;
                for (int tr = 0; tr < ntraj; ++tr) {
                    sp += recs[tr].p[g];
                    sfk += recs[tr].fk[g];
                    double sv = recs[tr].S0[g];
                    sS0 += sv; sS02 += sv * sv;
                }
                double fm = sfk / ntraj;
                double sm = sS0 / ntraj;
                double sv = std::max(0.0, (sS02 - ntraj * sm * sm) / (ntraj - 1.0));
                p_all.push_back(sp / ntraj);
                fk_all.push_back(fm);
                fk_se_all.push_back(std::sqrt(std::max(0.0, fm * (1.0 - fm)) / ntraj));
                S0_all.push_back(sm);
                S0_se_all.push_back(std::sqrt(sv / ntraj));
            }
            double t_fk = find_crossing_vec(ts_fk, fk_all, 0.5);
            double t_s20 = find_crossing_vec(ts_fk, S0_all, 20.0);
            // Leave-one-chunk-out jackknife over nchunks chunks
            std::vector<double> j_fk, j_s20;
            for (int c = 0; c < nchunks; ++c) {
                int lo = (c * ntraj) / nchunks;
                int hi = ((c + 1) * ntraj) / nchunks;
                int cnt = ntraj - (hi - lo);
                std::vector<double> fk_c(g_idx.size(), 0.0), s0_c(g_idx.size(), 0.0);
                for (size_t ki = 0; ki < g_idx.size(); ++ki) {
                    int g = g_idx[ki];
                    double sf = 0.0, sS = 0.0;
                    for (int tr = 0; tr < ntraj; ++tr) {
                        if (tr >= lo && tr < hi) continue;
                        sf += recs[tr].fk[g];
                        sS += recs[tr].S0[g];
                    }
                    fk_c[ki] = sf / cnt;
                    s0_c[ki] = sS / cnt;
                }
                double cf = find_crossing_vec(ts_fk, fk_c, 0.5);
                double cs = find_crossing_vec(ts_fk, s0_c, 20.0);
                if (cf >= 0.0) j_fk.push_back(cf);
                if (cs >= 0.0) j_s20.push_back(cs);
            }
            auto jk_se = [](const std::vector<double>& vals) -> double {
                if (vals.size() < 2) return -1.0;
                double m = 0.0;
                for (double v : vals) m += v;
                m /= static_cast<double>(vals.size());
                double ss = 0.0;
                for (double v : vals) ss += (v - m) * (v - m);
                return std::sqrt((static_cast<double>(vals.size() - 1) / vals.size()) * ss);
            };
            double t_fk_se = (t_fk >= 0.0 && j_fk.size() == nchunks) ? jk_se(j_fk) : -1.0;
            double t_s20_se = (t_s20 >= 0.0 && j_s20.size() == nchunks) ? jk_se(j_s20) : -1.0;

            double tp_s = 0.0, tp_q = 0.0;
            int nh = 0;
            for (int tr = 0; tr < ntraj; ++tr) {
                if (recs[tr].t_p_cross >= 0.0) {
                    tp_s += recs[tr].t_p_cross;
                    tp_q += recs[tr].t_p_cross * recs[tr].t_p_cross;
                    ++nh;
                }
            }
            double tp_m = (nh > 0) ? tp_s / nh : -1.0;
            double tp_v = (nh > 1) ? std::max(0.0, (tp_q - nh * tp_m * tp_m) / (nh - 1.0)) : 0.0;
            double tp_se = (nh > 1) ? std::sqrt(tp_v / nh) : 0.0;

            for (size_t ki = 0; ki < g_idx.size(); ++ki) {
                out << L << "," << aname << "," << T0 << "," << ts_fk[ki] << ","
                    << p_all[ki] << "," << fk_all[ki] << "," << fk_se_all[ki] << ","
                    << S0_all[ki] << "," << S0_se_all[ki] << ","
                    << t_fk << "," << t_fk_se << "," << t_s20 << "," << t_s20_se << ","
                    << tp_m << "," << tp_se << "," << ntraj << "\n";
            }
        }
    }
    std::fprintf(stderr, "Wrote fk_phase_sensitive.csv\n");
}

// Capture gate snapshots {g_i(t_k)} along exact J=1, gamma=0.05 quench and equilibrate
// frozen-gate spin subsystem at Tb=1.50 to locate the exact instantaneous stability crossing.
void run_frozen_stability(const std::string& out_dir, int nthreads) {
    const double gamma = 0.05;
    const double p_add_b = 1.0 - std::exp(-2.0 / kTb);
    const double p_gate = gamma / (1.0 + gamma);
    std::vector<double> t_snaps = {0.0, 3.0, 6.0, 8.0, 10.2, 12.0, 15.0, 18.0, 21.0, 24.6, 27.0, 30.0, 36.0};
    std::vector<int> Ls = {16, 32};
    constexpr int ntraj = 120;

    std::ofstream out(out_dir + "/frozen_stability.csv");
    out << std::setprecision(10);
    out << "L,arm,T0,t_snap,p_mean,p_se,U4_frozen,U4_frozen_se,S0_frozen,S0_frozen_se,n_traj\n";

    for (int L : Ls) {
        Lattice2D lat(L);
        const double inv_rate = 1.0 / (static_cast<double>(lat.N) * (1.0 + gamma));
        HeatBathTab tabb;
        tabb.init(kTb);
        for (int arm = 0; arm < 2; ++arm) {
            double T0 = (arm == 0) ? kTh : kTw;
            std::string aname = (arm == 0) ? "HOT" : "WARM";
            HeatBathTab tab0;
            tab0.init(T0);
            const size_t ns = t_snaps.size();
            std::vector<std::vector<double>> dm2(ns, std::vector<double>(ntraj, 0.0));
            std::vector<std::vector<double>> dm4(ns, std::vector<double>(ntraj, 0.0));
            std::vector<std::vector<double>> dp(ns, std::vector<double>(ntraj, 0.0));

            parallel_for_deterministic(ntraj, nthreads, [&](int tr) {
                Rng rng(make_seed(93, static_cast<uint64_t>(L), 0, static_cast<uint64_t>(arm), static_cast<uint64_t>(tr)));
                std::vector<int8_t> s(lat.N, 0);
                for (int i = 0; i < lat.N; ++i)
                    s[i] = (rng.u() < tab0.p0) ? ((rng.u() < 0.5) ? 1 : -1) : 0;
                std::vector<int> stk;
                stk.reserve(lat.N);
                for (int sw = 0; sw < 40; ++sw) eq_sweep_2d(lat, s, tab0, rng, stk, 2);

                double t = 0.0;
                size_t si = 0;
                std::vector<int8_t> sf(lat.N, 0);
                while (si < ns) {
                    double u = std::max(rng.u(), 1e-300);
                    double t_next = t - std::log(u) * inv_rate;
                    while (si < ns && t_snaps[si] <= t_next + 1e-12) {
                        // Freeze active-site mask g_i = (s_i != 0), equilibrate fresh spins with Wolff at Tb=1.50
                        int act = 0;
                        for (int i = 0; i < lat.N; ++i) {
                            if (s[i] != 0) {
                                sf[i] = (rng.u() < 0.5) ? 1 : -1;
                                ++act;
                            } else {
                                sf[i] = 0;
                            }
                        }
                        dp[si][tr] = static_cast<double>(act) / lat.N;
                        int n_eq_f = (L >= 32) ? 100 : 80;
                        int n_meas_f = 80;
                        int n_wf = (act < 0.78 * lat.N) ? 20 : 4;
                        double sm2 = 0.0, sm4 = 0.0;
                        Rng frng(make_seed(94, static_cast<uint64_t>(L), static_cast<uint64_t>(si),
                                           static_cast<uint64_t>(arm), static_cast<uint64_t>(tr)));
                        for (int sw = 0; sw < n_eq_f + n_meas_f; ++sw) {
                            for (int c = 0; c < n_wf; ++c) wolff_2d(lat, sf, p_add_b, frng, stk);
                            if (sw >= n_eq_f) {
                                int msum = 0;
                                for (int i = 0; i < lat.N; ++i) msum += sf[i];
                                double md = static_cast<double>(msum) / lat.N;
                                double md2 = md * md;
                                sm2 += md2;
                                sm4 += md2 * md2;
                            }
                        }
                        dm2[si][tr] = sm2 / n_meas_f;
                        dm4[si][tr] = sm4 / n_meas_f;
                        ++si;
                    }
                    t = t_next;
                    if (si >= ns) break;
                    int i = static_cast<int>(rng.idx(static_cast<uint64_t>(lat.N)));
                    int h = lat.hsum(s, i) + 4;
                    int8_t old_s = s[i], new_s = old_s;
                    if (rng.u() < p_gate) {
                        double r = rng.u();
                        new_s = (r < tabb.p_zero[h]) ? 0 : ((r < tabb.p_plus[h]) ? 1 : -1);
                    } else if (old_s != 0) {
                        new_s = (rng.u() < tabb.p_spin[h]) ? 1 : -1;
                    }
                    s[i] = new_s;
                }
            });

            for (size_t si = 0; si < ns; ++si) {
                double pm = 0.0, m2 = 0.0, m4 = 0.0;
                for (int tr = 0; tr < ntraj; ++tr) {
                    pm += dp[si][tr]; m2 += dm2[si][tr]; m4 += dm4[si][tr];
                }
                pm /= ntraj; m2 /= ntraj; m4 /= ntraj;
                double pv = 0.0, s0v = 0.0, jk_mean = 0.0, jk_var = 0.0;
                std::vector<double> ujk(ntraj);
                for (int tr = 0; tr < ntraj; ++tr) {
                    pv += (dp[si][tr] - pm) * (dp[si][tr] - pm);
                    s0v += (lat.N * dm2[si][tr] - lat.N * m2) * (lat.N * dm2[si][tr] - lat.N * m2);
                    double m2j = (m2 * ntraj - dm2[si][tr]) / (ntraj - 1.0);
                    double m4j = (m4 * ntraj - dm4[si][tr]) / (ntraj - 1.0);
                    ujk[tr] = 1.0 - m4j / (3.0 * m2j * m2j);
                    jk_mean += ujk[tr];
                }
                jk_mean /= ntraj;
                for (int tr = 0; tr < ntraj; ++tr) jk_var += (ujk[tr] - jk_mean) * (ujk[tr] - jk_mean);
                double U4 = 1.0 - m4 / (3.0 * m2 * m2);
                double U4_se = std::sqrt(((ntraj - 1.0) / ntraj) * jk_var);
                double p_se = std::sqrt(pv / (ntraj * (ntraj - 1.0)));
                double S0_se = std::sqrt(s0v / (ntraj * (ntraj - 1.0)));
                out << L << "," << aname << "," << T0 << "," << t_snaps[si] << ","
                    << pm << "," << p_se << "," << U4 << "," << U4_se << ","
                    << (lat.N * m2) << "," << S0_se << "," << ntraj << "\n";
            }
        }
    }
    std::fprintf(stderr, "Wrote frozen_stability.csv\n");
}

// Pure spin-only (gamma=0) probe decay/growth on frozen active-site geometries captured
// at t=0, 10.2, 24.6 along the L=32, J=1, gamma=0.05 quench.
void run_frozen_probe_t0(const std::string& out_dir, int nthreads) {
    const int L = 32;
    Lattice2D lat(L);
    const double gamma = 0.05;
    const double p_gate = gamma / (1.0 + gamma);
    const double inv_rate_q = 1.0 / (static_cast<double>(lat.N) * (1.0 + gamma));
    const double inv_rate_spin = 1.0 / static_cast<double>(lat.N);
    const double dt_max = 30.0;
    constexpr int ngrid = 50;
    const double dt_grid = dt_max / ngrid;
    constexpr int ntraj = 320;
    constexpr double m0 = 0.08;
    std::vector<double> t_snaps = {0.0, 10.2, 24.6};
    HeatBathTab tabb;
    tabb.init(kTb);

    std::ofstream out(out_dir + "/frozen_probe_t0.csv");
    out << std::setprecision(10);
    out << "arm,t_snap,mode,p_mean,dt,m_mean,m_se,n_traj\n";

    auto tilt_to_m0 = [&](std::vector<int8_t>& sv, Rng& rng) {
        int m_cur = 0;
        for (int i = 0; i < lat.N; ++i) m_cur += sv[i];
        int target = static_cast<int>(std::llround(m0 * lat.N));
        while (m_cur < target) {
            int i = static_cast<int>(rng.idx(static_cast<uint64_t>(lat.N)));
            if (sv[i] == -1) { sv[i] = 1; m_cur += 2; }
        }
        while (m_cur > target) {
            int i = static_cast<int>(rng.idx(static_cast<uint64_t>(lat.N)));
            if (sv[i] == 1) { sv[i] = -1; m_cur -= 2; }
        }
    };

    for (int arm = 0; arm < 2; ++arm) {
        double T0 = (arm == 0) ? kTh : kTw;
        std::string aname = (arm == 0) ? "HOT" : "WARM";
        HeatBathTab tab0;
        tab0.init(T0);
        // Capture snapshots at t=0, 10.2, 24.6
        std::vector<std::vector<std::vector<int8_t>>> snaps(t_snaps.size(), std::vector<std::vector<int8_t>>(ntraj));
        parallel_for_deterministic(ntraj, nthreads, [&](int tr) {
            Rng rng(make_seed(95, 32, 0, static_cast<uint64_t>(arm), static_cast<uint64_t>(tr)));
            std::vector<int8_t> s(lat.N, 0);
            for (int i = 0; i < lat.N; ++i)
                s[i] = (rng.u() < tab0.p0) ? ((rng.u() < 0.5) ? 1 : -1) : 0;
            std::vector<int> stk;
            for (int sw = 0; sw < 40; ++sw) eq_sweep_2d(lat, s, tab0, rng, stk, 2);
            double t = 0.0;
            size_t si = 0;
            while (si < t_snaps.size()) {
                double u = std::max(rng.u(), 1e-300);
                double t_next = t - std::log(u) * inv_rate_q;
                while (si < t_snaps.size() && t_snaps[si] <= t_next + 1e-12) {
                    snaps[si][tr] = s;
                    ++si;
                }
                t = t_next;
                if (si >= t_snaps.size()) break;
                int i = static_cast<int>(rng.idx(static_cast<uint64_t>(lat.N)));
                int h = lat.hsum(s, i) + 4;
                int8_t old_s = s[i], new_s = old_s;
                if (rng.u() < p_gate) {
                    double r = rng.u();
                    new_s = (r < tabb.p_zero[h]) ? 0 : ((r < tabb.p_plus[h]) ? 1 : -1);
                } else if (old_s != 0) {
                    new_s = (rng.u() < tabb.p_spin[h]) ? 1 : -1;
                }
                s[i] = new_s;
            }
        });

        for (size_t si = 0; si < t_snaps.size(); ++si) {
            int nmodes = (si == 0) ? 2 : 1;  // fresh + keep at t=0, fresh at t=10.2, 24.6
            for (int md_i = 0; md_i < nmodes; ++md_i) {
                std::string mname = (md_i == 0) ? "frozen_g0_fresh" : "frozen_g0_keep";
                std::vector<std::vector<double>> mrec(ntraj, std::vector<double>(ngrid + 1, 0.0));
                std::vector<double> prec(ntraj, 0.0);
                parallel_for_deterministic(ntraj, nthreads, [&](int tr) {
                    Rng rng(make_seed(96, static_cast<uint64_t>(si), static_cast<uint64_t>(md_i),
                                      static_cast<uint64_t>(arm), static_cast<uint64_t>(tr)));
                    std::vector<int8_t> sf = snaps[si][tr];
                    int act = 0;
                    for (int i = 0; i < lat.N; ++i) {
                        if (sf[i] != 0) {
                            ++act;
                            if (md_i == 0) sf[i] = (rng.u() < 0.5) ? 1 : -1;
                        }
                    }
                    prec[tr] = static_cast<double>(act) / lat.N;
                    tilt_to_m0(sf, rng);
                    int msum = 0;
                    for (int i = 0; i < lat.N; ++i) msum += sf[i];
                    double t = 0.0;
                    int next_g = 0;
                    while (next_g <= ngrid) {
                        double u = std::max(rng.u(), 1e-300);
                        double t_next = t - std::log(u) * inv_rate_spin;
                        while (next_g <= ngrid && next_g * dt_grid <= t_next + 1e-12) {
                            mrec[tr][next_g] = static_cast<double>(msum) / lat.N;
                            ++next_g;
                        }
                        t = t_next;
                        if (next_g > ngrid) break;
                        int i = static_cast<int>(rng.idx(static_cast<uint64_t>(lat.N)));
                        if (sf[i] != 0) {
                            int h = lat.hsum(sf, i) + 4;
                            int8_t ns = (rng.u() < tabb.p_spin[h]) ? 1 : -1;
                            if (ns != sf[i]) {
                                msum += (ns - sf[i]);
                                sf[i] = ns;
                            }
                        }
                    }
                });
                double pm = 0.0;
                for (int tr = 0; tr < ntraj; ++tr) pm += prec[tr];
                pm /= ntraj;
                for (int g = 0; g <= ngrid; ++g) {
                    double sm = 0.0, sm2 = 0.0;
                    for (int tr = 0; tr < ntraj; ++tr) {
                        sm += mrec[tr][g]; sm2 += mrec[tr][g] * mrec[tr][g];
                    }
                    double mm = sm / ntraj;
                    double mv = std::max(0.0, (sm2 - ntraj * mm * mm) / (ntraj - 1.0));
                    out << aname << "," << t_snaps[si] << "," << mname << "," << pm << ","
                        << (g * dt_grid) << "," << mm << "," << std::sqrt(mv / ntraj) << "," << ntraj << "\n";
                }
            }
        }
    }
    std::fprintf(stderr, "Wrote frozen_probe_t0.csv\n");
}

void run_lag_fk_check(const std::string& out_dir, double pc_thresh, int nthreads) {
    const int L = 32;
    Lattice2D lat(L);
    const double gamma = 0.05;
    std::vector<double> gtq_list = {0.0, 0.10, 0.20, 0.40, 0.80};
    constexpr int ngrid = 100;
    constexpr int fk_stride = 2;
    constexpr int ntraj = 160;
    constexpr int nchunks = 16;

    std::ofstream out(out_dir + "/lag_fk_check.csv");
    out << std::setprecision(10);
    out << "gamma,gamma_tau_q,tau_q,arm,n_traj,t_p_mean,t_p_se,t_fk_half,t_fk_half_se,p_min_mean\n";

    for (size_t qi = 0; qi < gtq_list.size(); ++qi) {
        double gtq = gtq_list[qi];
        double tau_q = gtq / gamma;
        double tmax = (3.0 + 4.5 * gtq) / gamma;
        double dt = tmax / ngrid;
        for (int arm = 0; arm < 2; ++arm) {
            double T0 = (arm == 0) ? kTh : kTw;
            std::string aname = (arm == 0) ? "HOT" : "WARM";
            std::vector<TrajRecord> recs(ntraj);
            parallel_for_deterministic(ntraj, nthreads, [&](int tr) {
                uint64_t seed = make_seed(97, qi, static_cast<uint64_t>(L),
                                          static_cast<uint64_t>(arm), static_cast<uint64_t>(tr));
                recs[tr] = run_single_quench_2d(lat, T0, gamma, tmax, ngrid, fk_stride,
                                                pc_thresh, 0.30, 0.0, tau_q, seed);
            });
            std::vector<double> ts_fk, fk_all;
            std::vector<int> g_idx;
            for (int g = 0; g <= ngrid; g += fk_stride) {
                g_idx.push_back(g);
                ts_fk.push_back(g * dt);
                double sfk = 0.0;
                for (int tr = 0; tr < ntraj; ++tr) sfk += recs[tr].fk[g];
                fk_all.push_back(sfk / ntraj);
            }
            double t_fk = find_crossing_vec(ts_fk, fk_all, 0.5);
            std::vector<double> j_fk;
            for (int c = 0; c < nchunks; ++c) {
                int lo = (c * ntraj) / nchunks;
                int hi = ((c + 1) * ntraj) / nchunks;
                int cnt = ntraj - (hi - lo);
                std::vector<double> fk_c(g_idx.size(), 0.0);
                for (size_t ki = 0; ki < g_idx.size(); ++ki) {
                    int g = g_idx[ki];
                    double sf = 0.0;
                    for (int tr = 0; tr < ntraj; ++tr) {
                        if (tr >= lo && tr < hi) continue;
                        sf += recs[tr].fk[g];
                    }
                    fk_c[ki] = sf / cnt;
                }
                double cf = find_crossing_vec(ts_fk, fk_c, 0.5);
                if (cf >= 0.0) j_fk.push_back(cf);
            }
            double t_fk_se = -1.0;
            if (t_fk >= 0.0 && j_fk.size() == nchunks) {
                double m = 0.0;
                for (double v : j_fk) m += v;
                m /= nchunks;
                double ss = 0.0;
                for (double v : j_fk) ss += (v - m) * (v - m);
                t_fk_se = std::sqrt((static_cast<double>(nchunks - 1) / nchunks) * ss);
            }
            double tp_s = 0.0, tp_q = 0.0, pmin_s = 0.0;
            int nh = 0;
            for (int tr = 0; tr < ntraj; ++tr) {
                double pm = 1.0;
                for (double pv : recs[tr].p) pm = std::min(pm, pv);
                pmin_s += pm;
                if (recs[tr].t_p_cross >= 0.0) {
                    tp_s += recs[tr].t_p_cross;
                    tp_q += recs[tr].t_p_cross * recs[tr].t_p_cross;
                    ++nh;
                }
            }
            double tp_m = (nh > 0) ? tp_s / nh : -1.0;
            double tp_v = (nh > 1) ? std::max(0.0, (tp_q - nh * tp_m * tp_m) / (nh - 1.0)) : 0.0;
            double tp_se = (nh > 1) ? std::sqrt(tp_v / nh) : 0.0;
            out << gamma << "," << gtq << "," << tau_q << "," << aname << "," << ntraj << ","
                << tp_m << "," << tp_se << "," << t_fk << "," << t_fk_se << "," << (pmin_s / ntraj) << "\n";
        }
    }
    std::fprintf(stderr, "Wrote lag_fk_check.csv\n");
}

}  // namespace

int main(int argc, char** argv) {
    std::string mode = "all";
    std::string out_dir = "data/mc_raw";
    double pc_thresh = 0.800;
    int nthreads = 1;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--mode" && i + 1 < argc) mode = argv[++i];
        else if (a == "--out" && i + 1 < argc) out_dir = argv[++i];
        else if (a == "--pc" && i + 1 < argc) pc_thresh = std::atof(argv[++i]);
        else if (a == "--threads" && i + 1 < argc) nthreads = std::max(1, std::atoi(argv[++i]));
        else {
            std::cerr << "Unknown arg: " << a << "\n";
            return 1;
        }
    }

    if (mode == "quenched" || mode == "all") run_quenched_pc(out_dir, nthreads);
    if (mode == "eq" || mode == "all") run_annealed_eq(out_dir, nthreads);
    if (mode == "fss" || mode == "all") run_quench_fss(out_dir, pc_thresh, nthreads);
    if (mode == "probe" || mode == "all") run_probe_response(out_dir, nthreads);
    if (mode == "phase" || mode == "all") run_phase_diagram(out_dir, pc_thresh, nthreads);
    if (mode == "lag" || mode == "all") run_quench_lag(out_dir, pc_thresh, nthreads);
    if (mode == "3d" || mode == "all") run_cubic_3d(out_dir, nthreads);
    if (mode == "ctmc2x2" || mode == "all") run_ctmc_2x2(out_dir, nthreads);
    if (mode == "rev1" || mode == "all") {
        run_j0_control(out_dir, pc_thresh, nthreads);
        run_fk_phase_sensitive(out_dir, pc_thresh, nthreads);
        run_frozen_stability(out_dir, nthreads);
        run_frozen_probe_t0(out_dir, nthreads);
        run_lag_fk_check(out_dir, pc_thresh, nthreads);
    }
    return 0;
}
