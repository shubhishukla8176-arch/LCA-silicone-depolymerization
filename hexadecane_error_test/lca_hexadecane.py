"""
Long chain approximation (LCA) applied to the thermal cracking of n-hexadecane.
Reproduces the model of G. R. Gavalas, Chem. Eng. Sci. 21, 133 (1966).

Indexing follows the paper. Arrays are padded so that index n refers to carbon number n.
Units are mol, litre, second, cal, K.
"""
import numpy as np
from scipy.integrate import solve_ivp

R_GAS = 1.987  # cal/mol/K


def kelvin_from_F(TF):
    return (TF - 32.0) / 1.8 + 273.15


class Kinetics:
    """Rate constants of Eqs. (14) and (15) with the values quoted in the paper."""

    def __init__(self, T_K, N=16, alpha_scale=1.0):
        # alpha_scale multiplies every metathesis constant. 1.0 means constants exactly as printed.
        # 0.275 reproduces the curves of the paper's Figure 1 (see README and phase1 script).
        self.N = N
        self.T = T_K
        self.alpha_scale = alpha_scale
        RT = R_GAS * T_K
        n = np.arange(N + 1)
        # alpha_nm = h_n * m for the metathesis R_n + P_m -> P_n + R_m
        h = np.zeros(N + 1)
        h[1] = 0.25e11 * np.exp(-8300.0 / RT)
        h[2] = 0.25e11 * np.exp(-7000.0 / RT)
        for k in range(3, N + 1):
            h[k] = 0.1e11 * np.exp(-8000.0 / RT) / k
        h = h * alpha_scale
        self.h = h
        alpha = np.outer(h, n).astype(float)
        np.fill_diagonal(alpha, 0.0)   # self exchange cancels identically in all balances
        alpha[0, :] = 0.0
        alpha[:, 0] = 0.0
        self.alpha = alpha
        # beta scission R_n -> R_m + olefin(n-m), m = 1..n-2, constant zeta_c per channel
        self.zc = 1.0e13 * np.exp(-25000.0 / RT)
        zeta = np.zeros((N + 1, N + 1))
        for nn in range(3, N + 1):
            zeta[nn, 1:nn - 1] = self.zc
        self.zeta = zeta
        self.zeta_n = zeta.sum(axis=1)   # zeta_n = (n-2) zc


# ----------------------------------------------------------------------------------
# Radical balance, Eq. (16), solved in two independent ways
# ----------------------------------------------------------------------------------
def build_A(kin, p):
    """Matrix A(p) of Eq. (10) restricted to propagation. Row n is Eq. (16) for radical n."""
    N = kin.N
    A = (kin.alpha.T * p[:, None])[1:, 1:] + kin.zeta.T[1:, 1:]
    diag = -(kin.alpha[1:, 1:] @ p[1:]) - kin.zeta_n[1:]
    A[np.diag_indices(N)] = diag
    return A


def radicals_nullspace(kin, p):
    """Generic solution. A v = 0 with the last equation replaced by v_N = p_N."""
    N = kin.N
    A = build_A(kin, p)
    B = A.copy()
    B[-1, :] = 0.0
    B[-1, -1] = 1.0
    rhs = np.zeros(N)
    rhs[-1] = p[N]
    v = np.zeros(N + 1)
    v[1:] = np.linalg.solve(B, rhs)
    return v


def radicals_recursion(kin, p):
    """
    Closed form solution that exploits alpha_nm = h_n m.
    Sum over m of alpha_mn r_m = n S with S = sum h_m r_m, and sum over m of alpha_nm p_m = h_n M
    with M = sum m p_m. Eq. (16) then becomes triangular
        r_n = ( n p_n S + zc * sum_{m>=n+2} r_m ) / ( h_n M + zeta_n ).
    The normalisation v_N = p_N fixes S = (h_N M + zeta_N) / N.
    """
    N = kin.N
    nn = np.arange(N + 1)
    M = float(nn[1:] @ p[1:])
    den = kin.h * M + kin.zeta_n
    S = den[N] / N
    v = np.zeros(N + 1)
    for n in range(N, 0, -1):
        v[n] = (n * p[n] * S + kin.zc * v[n + 2:].sum()) / den[n]
    return v


# ----------------------------------------------------------------------------------
# Product rate expressions, Eqs. (17) and (18), written in dimensionless time tau = k16 t
# ----------------------------------------------------------------------------------
def rates_tau(kin, v):
    """Return dp/dtau (indices 1..N) and dq/dtau (indices 1..N) using r = (k16/zeta16) v."""
    N = kin.N
    z16 = kin.zeta_n[N]
    dp = np.zeros(N + 1)
    dq = np.zeros(N + 1)
    for n in range(1, N + 1):
        dp[n] = (-kin.zeta_n[n] * v[n] + kin.zc * v[n + 2:].sum()) / z16
    for n in range(2, N):
        dq[n] = kin.zc * v[n + 1:].sum() / z16
    return dp, dq


def integrate_lca(T_K, p16_0=0.959, taus=(0.36, 0.72, 1.16), N=16, solver="recursion",
                  rtol=1e-10, atol=1e-14, alpha_scale=1.0):
    kin = Kinetics(T_K, N, alpha_scale)
    get_v = radicals_recursion if solver == "recursion" else radicals_nullspace

    def rhs(t, y):
        p = np.zeros(N + 1)
        p[1:] = y[:N]
        v = get_v(kin, p)
        dp, dq = rates_tau(kin, v)
        return np.concatenate([dp[1:], dq[1:]])

    y0 = np.zeros(2 * N)
    y0[N - 1] = p16_0
    sol = solve_ivp(rhs, (0.0, max(taus)), y0, t_eval=sorted(taus), method="LSODA",
                    rtol=rtol, atol=atol)
    out = {}
    for i, t in enumerate(sol.t):
        p = np.zeros(N + 1)
        q = np.zeros(N + 1)
        p[1:] = sol.y[:N, i]
        q[1:] = sol.y[N:, i]
        out[float(t)] = (p, q)
    return kin, out


if __name__ == "__main__":
    kin, out = integrate_lca(kelvin_from_F(1100.0))
    for tau, (p, q) in out.items():
        print("tau", tau, "p16", p[16], "sum p", p[1:].sum(), "sum q", q[1:].sum())
