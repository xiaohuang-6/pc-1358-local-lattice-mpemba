// Zero-dependency ISO C++17 analytical cross-check for PC-1358 Theorems 1, 2, 4, and 5.
// Compiled with: g++ -std=c++17 -O2 -Wall -Wextra -Werror src/crosscheck.cpp -o crosscheck

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <iomanip>
#include <iostream>
#include <limits>
#include <vector>

namespace {

// 64-point Gauss-Legendre rule on [-1, 1] constructed from scratch via Newton iteration on P_n(x).
void gauss_legendre(int n, std::vector<double>& x, std::vector<double>& w) {
    constexpr double kPi = 3.1415926535897932384626433832795;
    x.resize(n);
    w.resize(n);
    int m = (n + 1) / 2;
    for (int i = 0; i < m; ++i) {
        double z = std::cos(kPi * (i + 0.75) / (n + 0.5));
        double pp = 0.0;
        for (int iter = 0; iter < 50; ++iter) {
            double p1 = 1.0, p2 = 0.0;
            for (int j = 1; j <= n; ++j) {
                double p3 = p2;
                p2 = p1;
                p1 = ((2.0 * j - 1.0) * z * p2 - (j - 1.0) * p3) / j;
            }
            pp = n * (z * p1 - p2) / (z * z - 1.0);
            double z1 = z;
            z = z1 - p1 / pp;
            if (std::fabs(z - z1) < 1e-15) break;
        }
        x[i] = -z;
        x[n - 1 - i] = z;
        double wi = 2.0 / ((1.0 - z * z) * pp * pp);
        w[i] = wi;
        w[n - 1 - i] = wi;
    }
}

double hr22_meq(double h, double T) {
    double lo = 0.0, hi = (h < 1.0) ? h : 1.0;
    for (int i = 0; i < 120; ++i) {
        double mid = 0.5 * (lo + hi);
        if (std::tanh((h - mid) / T) - mid > 0.0) lo = mid;
        else hi = mid;
    }
    return 0.5 * (lo + hi);
}

double hr22_mst(double h, double Tb) {
    return h - Tb * std::acosh(1.0 / std::sqrt(Tb));
}

double hr22_tc_quad(double h, double Tb, double T0) {
    double m0 = (T0 <= 0.0) ? 0.0 : hr22_meq(h, T0);
    double mst = hr22_mst(h, Tb);
    if (m0 >= mst) return 0.0;
    std::vector<double> gx, gw;
    gauss_legendre(64, gx, gw);
    constexpr int kPanels = 16;
    double total = 0.0;
    for (int p = 0; p < kPanels; ++p) {
        double a = m0 + (mst - m0) * p / kPanels;
        double b = m0 + (mst - m0) * (p + 1) / kPanels;
        double hm = 0.5 * (b - a), cm = 0.5 * (a + b);
        for (int k = 0; k < 64; ++k) {
            double mv = cm + hm * gx[k];
            double f = 0.5 * (std::tanh((h - mv) / Tb) - mv);
            total += gw[k] * hm / f;
        }
    }
    return total;
}

double p0_uncoupled(double T, double D, double E) {
    double w = D * std::exp(-E / T);
    return (1.0 + w * w) / ((1.0 + w) * (1.0 + w));
}

// Theorem 4: RK4 integration of uncoupled occupation under Newton bath cooling
// dp/dt = gamma * (p0(Tb(t)) - p), Tb(t) = Tb + (T0 - Tb) * exp(-t / tau_q)
double solve_lag_tp(double T0, double Tb, double D, double E, double gamma, double gtq, double pc) {
    double p = p0_uncoupled(T0, D, E);
    if (p >= pc) return 0.0;
    if (gtq <= 0.0) {
        double pb = p0_uncoupled(Tb, D, E);
        return std::log((pb - p) / (pb - pc)) / gamma;
    }
    double tau_q = gtq / gamma;
    double dt = 1e-4 / gamma;
    double t = 0.0;
    auto rhs = [&](double tv, double pv) {
        double Tcur = Tb + (T0 - Tb) * std::exp(-tv / tau_q);
        return gamma * (p0_uncoupled(Tcur, D, E) - pv);
    };
    int max_steps = static_cast<int>((15.0 + 10.0 * gtq) * 1e4);
    for (int st = 0; st < max_steps; ++st) {
        double k1 = rhs(t, p);
        double k2 = rhs(t + 0.5 * dt, p + 0.5 * dt * k1);
        double k3 = rhs(t + 0.5 * dt, p + 0.5 * dt * k2);
        double k4 = rhs(t + dt, p + dt * k3);
        double p_next = p + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4);
        if (p_next >= pc && p < pc) {
            double frac = (pc - p) / (p_next - p);
            return t + frac * dt;
        }
        p = p_next;
        t += dt;
    }
    return -1.0;
}

// Normal survival inverse for quick 5-sigma power check (Abramowitz-Stegun/erfc bisection)
double norm_ppf(long double q) {
    long double lo = -10.0L, hi = 10.0L;
    const long double inv_s2 = 1.0L / std::sqrt(2.0L);
    for (int i = 0; i < 140; ++i) {
        long double mid = 0.5L * (lo + hi);
        long double cdf = 0.5L * std::erfc(-mid * inv_s2);
        if (cdf < q) lo = mid;
        else hi = mid;
    }
    return static_cast<double>(0.5L * (lo + hi));
}

}  // namespace

int main() {
    constexpr double D = 10.0, E = 7.0, Tb = 1.50, TH = 10.0;
    const double Tw = E / std::log(D);
    constexpr double pc = 0.80;

    // T1: HR22 exact benchmarks (h=0.5, Tb=0.2)
    double hr_mst = hr22_mst(0.5, 0.2);
    double hr_tc_inf = hr22_tc_quad(0.5, 0.2, 0.0);
    double hr_tc_T2 = hr22_tc_quad(0.5, 0.2, 2.0);
    double hr_tc_T16 = hr22_tc_quad(0.5, 0.2, 1.6);
    double hr_tc_T14 = hr22_tc_quad(0.5, 0.2, 1.4);
    // Exact MF T_N(0.5)
    double lo = 0.5, hi = 1.0;
    for (int i = 0; i < 120; ++i) {
        double mid = 0.5 * (lo + hi);
        if (hr22_meq(0.5, mid) > hr22_mst(0.5, mid)) lo = mid;
        else hi = mid;
    }
    double hr_TN = 0.5 * (lo + hi);

    // T2: Uncoupled exact model & detailed-balance max residual across all 9 local fields
    double pb = p0_uncoupled(Tb, D, E);
    double pW = p0_uncoupled(Tw, D, E);
    double pH = p0_uncoupled(TH, D, E);
    double gamma = 0.05;
    double tp_H = std::log((pb - pH) / (pb - pc)) / gamma;
    double tp_W = std::log((pb - pW) / (pb - pc)) / gamma;
    double db_max_err = 0.0;
    double beta_b = 1.0 / Tb;
    double wb = D * std::exp(-beta_b * E);
    for (int h = -4; h <= 4; ++h) {
        double W0 = 4.0 * wb;
        double Wp = (1.0 + wb * wb) * std::exp(beta_b * h);
        double Wm = (1.0 + wb * wb) * std::exp(-beta_b * h);
        double Z = W0 + Wp + Wm;
        double e1 = std::fabs((Wp / Z) / (W0 / Z) - ((1.0 + wb * wb) / (4.0 * wb)) * std::exp(beta_b * h));
        double e2 = std::fabs((Wm / Z) / (Wp / Z) - std::exp(-2.0 * beta_b * h));
        if (e1 > db_max_err) db_max_err = e1;
        if (e2 > db_max_err) db_max_err = e2;
    }
    // Effective Blume-Capel Delta_eff(Tb)
    double Deff_b = -Tb * std::log((1.0 + wb * wb) / (4.0 * wb));
    // Bethe-Peierls (z=4) critical line check: exact pure 2D Ising Tc = 2 / ln(1+sqrt(2))
    double tc_2d_exact = 2.0 / std::log(1.0 + std::sqrt(2.0));
    double tc_bp_z4 = 2.0 / std::log(2.0);  // z=4 BP: tanh(beta*J) = 1/(z-1) = 1/3 -> 2*beta*J = ln(2)

    // T2b: Exact J=0 FK bond upper bound (strictly < 1/2 = 2D sq bond percolation threshold)
    double p_bond_tb = 1.0 - std::exp(-2.0 * beta_b);
    double j0_p_fk_eff_pb = 0.5 * pb * pb * p_bond_tb;
    double j0_p_fk_eff_p1 = 0.5 * p_bond_tb;

    // T4: Quench lag crossing (find critical gamma*tau_q where tp_H == tp_W)
    double lag_lo = 0.01, lag_hi = 1.5;
    for (int i = 0; i < 40; ++i) {
        double mid = 0.5 * (lag_lo + lag_hi);
        double th = solve_lag_tp(TH, Tb, D, E, 1.0, mid, pc);
        double tw = solve_lag_tp(Tw, Tb, D, E, 1.0, mid, pc);
        if (th < tw) lag_lo = mid;
        else lag_hi = mid;
    }
    double gtq_crit = 0.5 * (lag_lo + lag_hi);
    double tp_H_02 = solve_lag_tp(TH, Tb, D, E, 1.0, 0.2, pc);
    double tp_W_02 = solve_lag_tp(Tw, Tb, D, E, 1.0, 0.2, pc);

    // T5: 5-sigma + 99% power sample-size factor (z_{1-alpha} + z_{1-beta})^2
    double z_5s = norm_ppf(1.0L - 2.8665157187919391167e-7L);  // one-sided 5 sigma
    double z_99 = norm_ppf(0.99L);
    double n_factor_5s_99 = (z_5s + z_99) * (z_5s + z_99);

    std::cout << std::setprecision(16);
    std::cout << "{\n"
              << "  \"t1_hr22_mst_05_02\": " << hr_mst << ",\n"
              << "  \"t1_hr22_TN_05\": " << hr_TN << ",\n"
              << "  \"t1_hr22_tc_inf\": " << hr_tc_inf << ",\n"
              << "  \"t1_hr22_tc_T2\": " << hr_tc_T2 << ",\n"
              << "  \"t1_hr22_tc_T16\": " << hr_tc_T16 << ",\n"
              << "  \"t1_hr22_tc_T14\": " << hr_tc_T14 << ",\n"
              << "  \"t2_pb_uncoupled\": " << pb << ",\n"
              << "  \"t2_pW_uncoupled\": " << pW << ",\n"
              << "  \"t2_pH_uncoupled\": " << pH << ",\n"
              << "  \"t2_Deff_b\": " << Deff_b << ",\n"
              << "  \"t2_tp_H_g005\": " << tp_H << ",\n"
              << "  \"t2_tp_W_g005\": " << tp_W << ",\n"
              << "  \"t2_db_max_err\": " << db_max_err << ",\n"
              << "  \"t2_tc_2d_exact\": " << tc_2d_exact << ",\n"
              << "  \"t2_tc_bp_z4\": " << tc_bp_z4 << ",\n"
              << "  \"t2_j0_p_fk_eff_pb\": " << j0_p_fk_eff_pb << ",\n"
              << "  \"t2_j0_p_fk_eff_p1\": " << j0_p_fk_eff_p1 << ",\n"
              << "  \"t4_gtq_crit_pc080\": " << gtq_crit << ",\n"
              << "  \"t4_tp_H_gtq02\": " << tp_H_02 << ",\n"
              << "  \"t4_tp_W_gtq02\": " << tp_W_02 << ",\n"
              << "  \"t5_z_5sigma\": " << z_5s << ",\n"
              << "  \"t5_z_99\": " << z_99 << ",\n"
              << "  \"t5_n_factor_5s_99\": " << n_factor_5s_99 << "\n"
              << "}\n";
    return 0;
}
