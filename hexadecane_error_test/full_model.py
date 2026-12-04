"""
Full free radical model for n-hexadecane cracking WITHOUT the long chain approximation.
Radicals are dynamic states, with explicit initiation (random C-C homolysis of every paraffin)
and second order termination. Used to test how the LCA error shrinks with chain length.
"""
import numpy as np
from scipy.integrate import solve_ivp
from lca_hexadecane import Kinetics, kelvin_from_F, integrate_lca


def run_full(kin, k_i, k_t, p16_0=0.959, tau_targets=(0.36, 0.72, 1.16)):
    N = kin.N
    nn = np.arange(N + 1)
    alpha, zc, zeta_n = kin.alpha, kin.zc, kin.zeta_n

    def unpack(y):
        p = np.zeros(N + 1); r = np.zeros(N + 1); q = np.zeros(N + 1)
        p[1:] = y[:N]; r[1:] = y[N:2 * N]; q[1:] = y[2 * N:]
        return p, r, q

    def rhs(t, y):
        p, r, q = unpack(y)
        R = r.sum()
        meta_r = alpha @ p            # sum_m alpha_nm p_m   (indexed by n)
        meta_p = alpha.T @ r          # sum_m alpha_mn r_m   (indexed by n)
        dp = r * meta_r - p * meta_p - k_i * (nn - 1) * p
        dp[0] = 0.0
        # initiation, P_n -> R_j + R_(n-j), each of the n-1 bonds with rate k_i
        tail = np.cumsum(p[::-1])[::-1]        # tail[j] = sum_{n>=j} p_n
        y_init = np.zeros(N + 1)
        y_init[1:N] = 2.0 * k_i * tail[2:N + 1]
        scis = np.zeros(N + 1)
        suffix = np.cumsum(r[::-1])[::-1]      # suffix[j] = sum_{m>=j} r_m
        for n in range(1, N + 1):
            if n + 2 <= N:
                scis[n] = zc * suffix[n + 2]
        dr = p * meta_p - r * meta_r + scis - zeta_n * r + y_init - k_t * r * R
        dr[0] = 0.0
        dq = np.zeros(N + 1)
        for n in range(2, N):
            dq[n] = zc * suffix[n + 1]
        return np.concatenate([dp[1:], dr[1:], dq[1:]])

    y0 = np.zeros(3 * N); y0[N - 1] = p16_0
    results = {}
    # horizon estimate from the LCA radical balance, R = sqrt(R_i/k_t), k16 = zeta16 r16/p16
    R_i0 = 2.0 * k_i * 15 * p16_0
    R_est = np.sqrt(R_i0 / k_t)
    k16_est = zeta_n[N] * R_est * 0.3 / p16_0
    t_hi = 0.3 / k16_est
    targets = sorted(tau_targets)
    events = []
    for tau in targets:
        def ev(t, y, tau=tau):
            return y[N - 1] - p16_0 * np.exp(-tau)
        ev.terminal = False; ev.direction = -1
        events.append(ev)
    # estimate time scale from LCA closure to choose horizon, then extend if needed
    for attempt in range(8):
        sol = solve_ivp(rhs, (0, t_hi), y0, method="LSODA", rtol=1e-7, atol=1e-22, events=events)
        if all(len(e) > 0 for e in sol.t_events):
            break
        t_hi *= 3.0
    for tau, te, ye in zip(targets, sol.t_events, sol.y_events):
        p, r, q = unpack(ye[0])
        results[tau] = (p, r, q, te[0])
    return results


def chain_length(kin, p, r, k_i):
    N = kin.N
    nn = np.arange(N + 1)
    prop = (kin.zeta_n * r).sum()
    Ri = 2.0 * k_i * ((nn[1:] - 1) * p[1:]).sum()
    return prop / Ri


if __name__ == "__main__":
    T = kelvin_from_F(1100.0)
    a_s = 0.275
    kin = Kinetics(T, 16, a_s)
    _, lca = integrate_lca(T, taus=(0.36, 0.72, 1.16), alpha_scale=a_s)
    k_t = 1.0e9
    print("   k_i       chain_len   max rel err paraffin(tau=.72)   max rel err olefin   max rel err (all tau)")
    for k_i in [1e-9, 1e-7, 1e-5, 1e-3, 1e-1, 1e1, 1e3]:
        res = run_full(kin, k_i, k_t)
        errs_p = []; errs_q = []
        for tau, (p, r, q, t) in res.items():
            # compare at the equal p16 (that is equal tau by construction)
            pl, ql = lca[tau]
            errs_p.append(np.abs(p[1:15] / pl[1:15] - 1).max())
            errs_q.append(np.abs(q[2:16] / ql[2:16] - 1).max())
        p, r, q, t = res[0.72]
        nu = chain_length(kin, p, r, k_i)
        print("%9.1e  %11.3g   %10.3e   %10.3e   %10.3e" % (k_i, nu, errs_p[1], errs_q[1], max(errs_p + errs_q)))
