# # CHE 542 Phase 1
# ## Long chain approximation for n-hexadecane cracking (Gavalas 1966)
# ### Version with no fitting parameter
# 
# Run the cells from top to bottom with Shift and Enter. Each step has a short explanation above it. Nothing needs to be uploaded.
# 
# **Approach.** Every rate constant is used exactly as printed in the paper. No constant is scaled or fitted to the figure. The paper does not report every parameter that was fitted or scaled, so the computed curves are compared with the printed Fig. 1 and the differences are reported as they are.
# 
# **What you will get**
# 1. A table of every input with its source
# 2. The radical balance solved in two independent ways
# 3. Product distributions at tau = 0.36, 0.72 and 1.16 (Fig. 1 of the paper)
# 4. Numerical checks and a summary table against the paper
# 5. An Excel file of all tables

# ### Step 1. Import the tools
# numpy does the arrays, scipy solves the differential equations, matplotlib draws the plots and pandas makes the tables.

import numpy as np
try:
    from IPython.display import display
except ImportError:
    display = print

import pandas as pd
import matplotlib.pyplot as plt
from scipy.integrate import solve_ivp

pd.set_option("display.float_format", lambda x: "%.4g" % x)
pd.set_option("display.width", 200)
print("Tools loaded")

# ### Step 2. Inputs and where each one comes from
# Units are mol, litre, second, calorie and kelvin. Index n means carbon number n.
# 
# * Metathesis (hydrogen transfer) is R_n + P_m to P_n + R_m with constant alpha_nm = h_n times m.
# * Beta scission is R_n to R_m plus an olefin, with the same constant zeta_c for every channel.
# * The gas constant is not stated in the paper. The standard value 1.987 cal per mol per K is used because the activation energies are in calories.

R_GAS = 1.987          # cal per mol per K, standard value, not given in the paper
T_F = 1100.0           # temperature in F, from the paper
P16_0 = 0.959          # initial n-hexadecane in mol per litre, from the paper
TAUS = (0.36, 0.72, 1.16)

def kelvin_from_F(TF):
    return (TF - 32.0) / 1.8 + 273.15

T = kelvin_from_F(T_F)

inputs = pd.DataFrame([
    ["Temperature", "1100 F = %.2f K" % T, "Gavalas 1966, conditions of the calculation"],
    ["Initial p16(0)", "0.959 mol per litre", "Gavalas 1966, initial conditions"],
    ["Dimensionless time", "tau = k16 t, outputs at 0.36, 0.72 and 1.16", "Gavalas 1966, Fig. 1"],
    ["Metathesis alpha_1m = h1 m", "0.25e11 exp(-8300 / RT)", "Gavalas 1966, rate constants of Eqs. (14) and (15)"],
    ["Metathesis alpha_2m = h2 m", "0.25e11 exp(-7000 / RT)", "Gavalas 1966, rate constants of Eqs. (14) and (15)"],
    ["Metathesis alpha_nm = hn m, n = 3 to 16", "0.1e11 exp(-8000 / RT) / n", "Gavalas 1966, rate constants of Eqs. (14) and (15)"],
    ["Scission zeta per channel, n = 3 to 16", "1.0e13 exp(-25000 / RT), so zeta_n = (n - 2) times this", "Gavalas 1966, rate constants of Eqs. (14) and (15)"],
    ["Gas constant R", "1.987 cal per mol per K", "Standard value, chosen here because the paper does not state it"],
    ["Fitting parameters", "none", "No constant is scaled or fitted"],
], columns=["Input", "Value", "Source"])
inputs

# ### Step 3. Rate constant class
# This builds the metathesis matrix alpha (alpha_nm = h_n times m, with no self exchange) and the scission matrix zeta for the temperature chosen above.

class Kinetics:
    def __init__(self, T_K, N=16):
        self.N = N
        self.T = T_K
        RT = R_GAS * T_K
        n = np.arange(N + 1)
        # metathesis, alpha_nm = h_n * m
        h = np.zeros(N + 1)
        h[1] = 0.25e11 * np.exp(-8300.0 / RT)
        h[2] = 0.25e11 * np.exp(-7000.0 / RT)
        for k in range(3, N + 1):
            h[k] = 0.1e11 * np.exp(-8000.0 / RT) / k
        self.h = h
        alpha = np.outer(h, n).astype(float)
        np.fill_diagonal(alpha, 0.0)
        alpha[0, :] = 0.0
        alpha[:, 0] = 0.0
        self.alpha = alpha
        # beta scission, R_n to R_m plus olefin, m = 1 to n-2
        self.zc = 1.0e13 * np.exp(-25000.0 / RT)
        zeta = np.zeros((N + 1, N + 1))
        for nn in range(3, N + 1):
            zeta[nn, 1:nn - 1] = self.zc
        self.zeta = zeta
        self.zeta_n = zeta.sum(axis=1)

kin = Kinetics(T)
print("Temperature in K       ", round(T, 2))
print("h1, h2, h3             ", kin.h[1], kin.h[2], kin.h[3])
print("scission constant zc   ", kin.zc)

# ### Step 4. The radical balance, solved in two independent ways
# The long chain approximation says A(p) r = 0, where A holds only the propagation steps.
# 
# * **Method 1, null space.** Solve A v = 0 with one equation replaced by v_N = p_N.
# * **Method 2, recursion.** Because alpha_nm = h_n times m, the balance becomes triangular and can be solved from the longest radical downward. No matrix is needed.
# 
# If both give the same answer, the algebra is right.

def build_A(kin, p):
    N = kin.N
    A = (kin.alpha.T * p[:, None])[1:, 1:] + kin.zeta.T[1:, 1:]
    diag = -(kin.alpha[1:, 1:] @ p[1:]) - kin.zeta_n[1:]
    A[np.diag_indices(N)] = diag
    return A

def radicals_nullspace(kin, p):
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
    N = kin.N
    nn = np.arange(N + 1)
    M = float(nn[1:] @ p[1:])
    den = kin.h * M + kin.zeta_n
    S = den[N] / N
    v = np.zeros(N + 1)
    for n in range(N, 0, -1):
        v[n] = (n * p[n] * S + kin.zc * v[n + 2:].sum()) / den[n]
    return v

# test on an example mixture of chains
p_test = np.zeros(17)
p_test[16] = 0.6
p_test[8] = 0.1
p_test[4] = 0.05
p_test[2] = 0.03
v1 = radicals_nullspace(kin, p_test)
v2 = radicals_recursion(kin, p_test)
print("Largest difference between the two methods, relative to the largest radical", np.max(np.abs(v1[1:] - v2[1:])) / np.max(np.abs(v2[1:])))

# ### Step 5. Product rates and the time integration
# The radical concentrations are r = (k16 / zeta16) v, which makes the rate of every product depend on v only.
# Time is written as tau = k16 t, where k16 is the first order rate constant of n-hexadecane.
# The function returns the paraffin concentrations p_n and olefin concentrations q_n at the requested values of tau.

def rates_tau(kin, v):
    N = kin.N
    z16 = kin.zeta_n[N]
    dp = np.zeros(N + 1)
    dq = np.zeros(N + 1)
    for n in range(1, N + 1):
        dp[n] = (-kin.zeta_n[n] * v[n] + kin.zc * v[n + 2:].sum()) / z16
    for n in range(2, N):
        dq[n] = kin.zc * v[n + 1:].sum() / z16
    return dp, dq

def integrate_lca(T_K, p16_0=P16_0, taus=TAUS, N=16, solver="recursion"):
    kin = Kinetics(T_K, N)
    get_v = radicals_recursion if solver == "recursion" else radicals_nullspace
    def rhs(t, y):
        p = np.zeros(N + 1)
        p[1:] = y[:N]
        v = get_v(kin, p)
        dp, dq = rates_tau(kin, v)
        return np.concatenate([dp[1:], dq[1:]])
    y0 = np.zeros(2 * N)
    y0[N - 1] = p16_0
    sol = solve_ivp(rhs, (0.0, max(taus)), y0, t_eval=sorted(taus), method="LSODA", rtol=1e-10, atol=1e-14)
    out = {}
    for i, t in enumerate(sol.t):
        p = np.zeros(N + 1)
        q = np.zeros(N + 1)
        p[1:] = sol.y[:N, i]
        q[1:] = sol.y[N:, i]
        out[float(t)] = (p, q)
    return kin, out

print("Functions ready")

# ### Step 6. Run the model
# One run with the constants exactly as printed. The two radical solvers are also compared over the whole time integration.

kin, out = integrate_lca(T)
_, out_null = integrate_lca(T, solver="nullspace")

diff = max(np.max(np.abs(out[t][0] - out_null[t][0])) for t in TAUS)
print("Largest difference between recursion and null space after integration", diff)
print()
for tau in TAUS:
    p, q = out[tau]
    print("tau %.2f   paraffin C2 %.4f   paraffin C14 %.4f   olefin C14 %.4f   conversion of C16 %.1f percent" % (tau, p[2], p[14], q[14], 100 * (1 - p[16] / P16_0)))

# ### Step 7. Numerical checks
# These are the checks on the verification slide. They test the matrix properties and conservation.

p, q = out[1.16]
A = build_A(kin, p)
v = radicals_nullspace(kin, p)
checks = pd.DataFrame([
    ["max column sum of A, relative to largest entry", "%.2e" % (np.abs(A.sum(axis=0)).max() / np.abs(A).max()), "zero, so A is a generator matrix"],
    ["rank of A", str(np.linalg.matrix_rank(A, tol=1e-9 * np.abs(A).max())), "15 means a unique null vector"],
    ["max of A times v, relative to largest entry of A times v", "%.2e" % (np.abs(A @ v[1:]).max() / (np.abs(A).max() * np.abs(v).max())), "radical balance satisfied"],
    ["smallest v_n", "%.3e" % (v[1:].min() + 0.0), "must not be negative"],
    ["p16 compared with 0.959 exp(-tau)", "%.4f %.4f %.4f" % tuple(out[t][0][16] for t in TAUS), "expected %.4f %.4f %.4f" % tuple(P16_0 * np.exp(-t) for t in TAUS)],
    ["carbon balance, sum n p + sum n q", "%.4f %.4f %.4f" % tuple(sum(n * (out[t][0][n] + out[t][1][n]) for n in range(1, 17)) for t in TAUS), "expected %.4f" % (16 * P16_0)],
], columns=["Check", "Result", "Meaning"])
checks

# ### Step 8. Reproduce Fig. 1 without any fitting
# Solid lines are paraffins and dashed lines are olefins. The black marks are three values read from the printed graph of the paper at tau = 1.16. They are approximate and only meant as a guide, so please check them against your copy of Fig. 1.

# approximate values read from the printed Fig. 1 at tau = 1.16, edit if your reading differs
paper_pts = [("paraffin", 2, 0.11, 0.0), ("olefin", 14, 0.0475, 0.0025), ("paraffin", 14, 0.0085, 0.0015)]

fig, ax = plt.subplots(figsize=(8, 5.2))
cols = {0.36: "#1b9e77", 0.72: "#7570b3", 1.16: "#d95f02"}
for tau, (p, q) in out.items():
    c = cols[tau]
    npar = np.arange(1, 15)
    nole = np.arange(2, 16)
    ax.plot(npar, p[npar], "-", color=c, lw=2, marker="o", ms=3.5)
    ax.plot(nole, q[nole], "--", color=c, lw=2, marker="s", ms=3.5)
    ax.text(1.1, p[1] * 1.05, "tau = %.2f" % tau, color=c, fontsize=10, fontweight="bold")
for i, (kind, n, mid, half) in enumerate(paper_pts):
    ax.errorbar(n, mid, yerr=half, fmt="kx", ms=8, mew=2, capsize=4, label="Paper, read from graph (approx.)" if i == 0 else None)
ax.plot([], [], "k-", label="Paraffins, computed")
ax.plot([], [], "k--", label="Olefins, computed")
ax.set_xlabel("Carbon number")
ax.set_ylabel("Moles per litre")
ax.set_xlim(0, 16)
ax.set_ylim(0, 0.125)
ax.set_xticks(range(2, 16, 2))
ax.grid(alpha=0.3)
ax.legend(loc="upper right", frameon=False)
ax.set_title("n-hexadecane cracking at 1100 F, constants as printed, no fitting")
fig.tight_layout()
fig.savefig("fig1_no_fitting.png", dpi=200)
plt.show()

# ### Step 9. Summary table against the paper
# The paper values are readings of the printed graph and are approximate. The table reports the difference as it is, with no correction.

paper = {"Paraffin C2": (0.11, "about 0.11"), "Olefin C14": (0.0475, "0.045 to 0.05"), "Paraffin C14": (0.0085, "0.007 to 0.01")}

def value(kind, n):
    p, q = out[1.16]
    return (p if kind == "Paraffin" else q)[n]

rows = []
for label, (mid, text) in paper.items():
    kind, cn = label.split()[0], int(label.split()[1][1:])
    a = value(kind, cn)
    rows.append([label, text, a, 100 * (a - mid) / mid])
summary = pd.DataFrame(rows, columns=["Quantity at tau 1.16", "Paper (approx, mol per litre)", "Computed, no fitting (mol per litre)", "Difference from paper midpoint (%)"])
summary

# **How to read the table.** The trends of Fig. 1 appear. Concentrations fall with carbon number, rise in order with tau, and olefins lie above paraffins at high carbon number. The olefin value at C14 agrees closely. The paraffin values differ from the figure, with C2 lower and C14 higher than the paper. The paper does not report all the parameters that were fitted or scaled, so this difference is stated and not corrected.

# ### Step 10. Full tables for every carbon number
# Paraffin and olefin concentrations at the three values of tau.

def full_table(idx, rng):
    cols = {}
    for tau in TAUS:
        cols["tau %.2f" % tau] = np.array([out[tau][idx][n] for n in rng])
    return pd.DataFrame(cols, index=pd.Index(list(rng), name="Carbon number"))

paraffin_table = full_table(0, range(1, 15))
olefin_table = full_table(1, range(2, 16))
print("Paraffins, mol per litre")
display(paraffin_table)
print("Olefins, mol per litre")
display(olefin_table)

# ### Step 11. Save everything to Excel and download
# This builds one Excel file with the inputs, the summary, the full tables and the numerical checks. In Colab the file and the figure download to your computer.

with pd.ExcelWriter("Phase1_no_fitting_results.xlsx") as xw:
    inputs.to_excel(xw, sheet_name="Inputs and sources", index=False)
    summary.to_excel(xw, sheet_name="Summary vs paper", index=False)
    paraffin_table.to_excel(xw, sheet_name="Paraffins")
    olefin_table.to_excel(xw, sheet_name="Olefins")
    checks.to_excel(xw, sheet_name="Numerical checks", index=False)
print("Saved Phase1_no_fitting_results.xlsx and fig1_no_fitting.png")
try:
    from google.colab import files
    files.download("Phase1_no_fitting_results.xlsx")
    files.download("fig1_no_fitting.png")
except ImportError:
    print("Not running in Colab, the files are in the current folder")

# ### Appendix. Sensitivity to the ratio of metathesis to scission (optional, not a fit)
# This part is switched off. It does not change any result above and no number from it is used anywhere else.
# It only shows how strongly the paraffin values depend on the ratio of the metathesis and scission constants, which is the quantity the paper says had to be kept within a certain range.
# Only the ratio matters, because multiplying the metathesis constants by s is the same as multiplying every scission constant by 1 / s.
# To run it, change the first line to `RUN_APPENDIX = True`.

RUN_APPENDIX = False

if RUN_APPENDIX:
    class ScaledKinetics(Kinetics):
        def __init__(self, T_K, N=16, s=1.0):
            super().__init__(T_K, N)
            self.h = self.h * s
            alpha = np.outer(self.h, np.arange(N + 1)).astype(float)
            np.fill_diagonal(alpha, 0.0)
            alpha[0, :] = 0.0
            alpha[:, 0] = 0.0
            self.alpha = alpha

    def run_scaled(s):
        N = 16
        kin_s = ScaledKinetics(T, N, s)
        def rhs(t, y):
            p = np.zeros(N + 1)
            p[1:] = y[:N]
            v = radicals_recursion(kin_s, p)
            dp, dq = rates_tau(kin_s, v)
            return np.concatenate([dp[1:], dq[1:]])
        y0 = np.zeros(2 * N)
        y0[N - 1] = P16_0
        sol = solve_ivp(rhs, (0.0, 1.16), y0, t_eval=[1.16], method="LSODA", rtol=1e-10, atol=1e-14)
        return sol.y[:N, 0], sol.y[N:, 0]

    rows = []
    for s in (1.0, 0.8, 0.6, 0.4, 0.275, 0.2):
        pp, qq = run_scaled(s)
        rows.append([s, 1 / s, pp[1], pp[13], qq[13]])
    display(pd.DataFrame(rows, columns=["metathesis factor", "equivalent scission factor", "paraffin C2", "paraffin C14", "olefin C14"]))
else:
    print("Appendix is off")
