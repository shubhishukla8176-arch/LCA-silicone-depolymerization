# # CHE 542 Phase 2
# ## Long chain approximation for base catalysed depolymerization of silicone (PDMS)
# ### Version with no fitting parameter
# 
# Run the cells from top to bottom with Shift and Enter. Nothing needs to be uploaded.
# 
# **Approach.** The long chain approximation (LCA) of Gavalas (1966) is applied to linear polydimethylsiloxane that is broken back into cyclic siloxanes (D3, D4, D5 and larger) by a base. No rate constant is fitted to data. The ring weights follow one ring closure scaling rule. The cyclic spectrum is therefore an input of the model and not a prediction, and this notebook says so where it matters.
# 
# **Mapping to the paper**
# - Radical becomes an active silanolate chain end
# - Metathesis becomes proton exchange between a chain end and another chain (constant alpha)
# - Beta scission becomes backbiting that releases a ring D_k (constant zeta_k)
# - Olefin becomes a cyclic that leaves by distillation
# - Redistribution (constant k_e) is one extra propagation step that is **not** in the paper
# 
# **What you will get**
# 1. A table of every input and its source
# 2. The model code and four validation tests
# 3. Linear chain distributions, Mn, Mw and PDI against conversion
# 4. The cyclic spectrum for two untuned rules and for one tuned variant that is labelled as a sensitivity test
# 5. An Excel file of all tables

# ### Step 1. Import the tools

import numpy as np
try:
    from IPython.display import display
except ImportError:
    display = print

import pandas as pd
import matplotlib.pyplot as plt
from scipy.integrate import solve_ivp
from scipy.signal import fftconvolve

pd.set_option("display.float_format", lambda x: "%.4g" % x)
pd.set_option("display.width", 220)
print("Tools loaded")

# ### Step 2. Inputs and where each one comes from
# All rate constants are relative to the backbiting constant of D4, which sets the time unit. Time is replaced by theta, the integral of the total active end concentration, so catalyst loading and decay do not enter.

inputs = pd.DataFrame([
    ["Backbiting to D4, zeta_4", "1 (sets the time unit)", "Scaling choice"],
    ["Backbiting to D_k, zeta_k, k = 3 to 40", "zeta_4 (k/4)^(-2.5)", "Jacobson Stockmayer ring closure scaling, exponent 2.5 for a random coil. One rule for all rings, nothing tuned"],
    ["Alternative rule without D3", "same as above with zeta_3 = 0", "Bracketing case, D3 is strained"],
    ["Proton exchange, alpha P0 / zeta_4", "1000", "Assumed, only needs to be much faster than backbiting"],
    ["Redistribution, k_e B0 / zeta_4", "0, 0.3 and 3 (none, moderate, strong)", "Not in the paper. Swept, not fitted"],
    ["Feedstock", "most probable distribution, Mn0 = 60 units", "Assumed"],
    ["Grid", "chains up to N = 900, rings up to K = 40", "Numerical choice"],
    ["Fitting parameters", "none", "No constant is fitted to data"],
], columns=["Input", "Value", "Source or reason"])
inputs

# ### Step 3. The model
# This cell holds the whole LCA model. The active end shape rho comes from one downward sweep because backbiting only moves length from longer to shorter chains. Then dp/dtheta and dD/dtheta follow from rho.

class SiloxaneParams:
    def __init__(self, N=900, K=40, s3=None, s5=None, expo=2.5, aP=1.0e3, e0=0.3, Mn0=60.0, rule="JS_all"):
        """Ring weights zeta_k, all relative to zeta_4 = 1.
        rule "JS_all"  (default, no tuning) zeta_k = (k/4)^(-expo) for k >= 3
        rule "JS_noD3" same but zeta_3 = 0
        If s3 or s5 is given, the old tuned form is used (sensitivity study only)
        zeta_3 = s3, zeta_5 = s5, zeta_k = s5 (k/5)^(-expo) for k >= 6."""
        self.N, self.K = N, K
        self.Mn0 = Mn0
        zeta = np.zeros(K + 1)
        if s3 is not None or s5 is not None:
            s3 = 0.05 if s3 is None else s3
            s5 = 0.05 if s5 is None else s5
            zeta[3] = s3
            zeta[4] = 1.0
            zeta[5] = s5
            for k in range(6, K + 1):
                zeta[k] = s5 * (k / 5.0) ** (-expo)
            self.rule = "tuned"
        else:
            for k in range(3, K + 1):
                zeta[k] = (k / 4.0) ** (-expo)
            if rule == "JS_noD3":
                zeta[3] = 0.0
            self.rule = rule
        self.zeta = zeta
        self.aP = aP                                  # alpha * P0 / zeta_0, proton exchange frequency per active end
        self.e0 = e0                                  # k_e * B0 / zeta_0, redistribution frequency per active end
        n = np.arange(N + 1)
        self.Z = np.zeros(N + 1)                      # Z_n = sum of zeta_k over k <= min(K, n-1)
        cum = np.cumsum(zeta)
        for m in range(1, N + 1):
            self.Z[m] = cum[min(K, m - 1)] if m - 1 >= 3 else 0.0
        self.n = n.astype(float)


def most_probable(par):
    N = par.N
    q = 1.0 - 1.0 / par.Mn0
    n = np.arange(1, N + 1)
    p = (1 - q) * q ** (n - 1)
    p = p / (n * p).sum()                             # total units in linear chains equal to 1
    out = np.zeros(N + 1)
    out[1:] = p
    return out


def set_exchange_constants(par, p0):
    par.P0 = p0.sum()
    par.B0 = ((par.n[1:] - 1) * p0[1:]).sum()
    par.alpha = par.aP / par.P0
    par.k_e = par.e0 / par.B0


def tails(p, N):
    """T[l] = sum over m > l of p_m"""
    T = np.zeros(N + 2)
    c = np.cumsum(p[::-1])[::-1]       # c[l] = sum_{m>=l} p_m
    T[:N + 1] = np.append(c[1:], 0.0)
    return T


def active_shape(par, p):
    """Active end distribution rho (sum rho = 1) from the triangular balance, downward sweep."""
    N, K = par.N, par.K
    P = p[1:].sum()
    B = ((par.n[1:] - 1) * p[1:]).sum()
    T = tails(p, N)
    g = par.alpha * p + par.k_e * T[:N + 1]
    d = par.alpha * P + par.k_e * B + par.Z
    rho = np.zeros(N + K + 1)
    zeta = par.zeta
    ks = np.arange(3, K + 1)
    for l in range(N, 0, -1):
        rho[l] = (g[l] + (zeta[3:K + 1] * rho[l + 3:l + K + 1]).sum()) / d[l]
    resid = rho[1:N + 1].sum() - 1.0
    return rho[:N + 1], resid


def rates(par, p):
    N, K = par.N, par.K
    rho, resid = active_shape(par, p)
    T = tails(p, N)
    B = ((par.n[1:] - 1) * p[1:]).sum()
    dp = -par.Z * rho
    zeta = par.zeta
    # gain from backbiting of longer active chains, sum_k zeta_k rho_{l+k}
    ext = np.zeros(N + K + 1); ext[:N + 1] = rho
    for k in range(3, K + 1):
        dp[1:N + 1] += zeta[k] * ext[1 + k:N + 1 + k]
    # redistribution
    if par.k_e > 0:
        conv = fftconvolve(rho[1:N + 1], T[1:N + 1])[:N - 1]       # conv[i] is the sum for l = i + 2
        gain1 = np.zeros(N + 1)
        gain1[2:N + 1] = np.maximum(conv, 0.0)
        redis = par.k_e * (gain1 + T[:N + 1] - rho * B - (par.n - 1) * p)
        redis[0] = 0.0
        dp += redis
    dp[0] = 0.0
    cyc = np.zeros(K + 1)
    cs = np.cumsum(rho[::-1])[::-1]
    for k in range(3, K + 1):
        cyc[k] = zeta[k] * (cs[k + 1] if k + 1 <= N else 0.0)
    return dp, cyc, rho, resid


def simulate(par, p0, X_targets, rtol=1e-9, atol=1e-14):
    N, K = par.N, par.K
    y0 = np.concatenate([p0[1:], np.zeros(K - 2)])
    kk = np.arange(3, K + 1)

    def rhs(th, y):
        p = np.zeros(N + 1); p[1:] = y[:N]
        dp, cyc, _, _ = rates(par, p)
        return np.concatenate([dp[1:], cyc[3:]])

    def conv(y):
        return float((kk * y[N:]).sum())

    Xs = sorted(X_targets)
    events = []
    for X in Xs:
        def ev(th, y, X=X):
            return conv(y) - X
        ev.terminal = False; ev.direction = 1
        events.append(ev)
    th_hi = 1.0
    for _ in range(10):
        sol = solve_ivp(rhs, (0, th_hi), y0, method="LSODA", rtol=rtol, atol=atol, events=events)
        if all(len(e) > 0 for e in sol.t_events):
            break
        th_hi *= 2.0
    out = {}
    for X, te, ye in zip(Xs, sol.t_events, sol.y_events):
        y = ye[0]
        p = np.zeros(N + 1); p[1:] = y[:N]
        D = np.zeros(K + 1); D[3:] = y[N:]
        out[X] = dict(theta=te[0], p=p, D=D)
    return out


def linear_moments(par, p):
    n = par.n[1:]; w = p[1:]
    Mn = (n * w).sum() / w.sum()
    Mw = (n ** 2 * w).sum() / (n * w).sum()
    return Mn, Mw, Mw / Mn

# ### Step 4. Validation code
# This cell defines the tests. The four tests are run in the next steps.

import sys
def build_params(N, K, Mn0, **kw):
    par = SiloxaneParams(N=N, K=K, Mn0=Mn0, **kw)
    p0 = most_probable(par)
    set_exchange_constants(par, p0)
    return par, p0


def test_dense():
    par, p0 = build_params(120, 12, 10.0)
    N, K = par.N, par.K
    T = tails(p0, N)
    P = p0[1:].sum(); B = ((par.n[1:] - 1) * p0[1:]).sum()
    g = par.alpha * p0[1:] + par.k_e * T[1:N + 1]
    d = par.alpha * P + par.k_e * B + par.Z[1:]
    A = np.outer(g, np.ones(N)) - np.diag(d)
    for k in range(3, K + 1):
        for n in range(1, N - k + 1):
            A[n - 1, n + k - 1] += par.zeta[k]
    w, V = np.linalg.eig(A)
    i = np.argmin(abs(w))
    v = np.real(V[:, i]); v /= v.sum()
    rho, resid = active_shape(par, p0)
    print("TEST 1 triangular recursion against the null eigenvector of a dense A (N = 120)")
    print("       smallest |eigenvalue| %.2e against scale %.2e, max |difference| %.2e, column sum max %.2e, entries nonnegative %s" %
          (abs(w[i]), abs(w).max(), np.abs(rho[1:] - v).max(), np.abs(A.sum(axis=0)).max(), bool((rho >= -1e-15).all())))


def test_conservation():
    par, p0 = build_params(900, 40, 60.0)
    out = simulate(par, p0, [0.3, 0.6, 0.9])
    print("TEST 2 conservation of siloxane units and chain number along the trajectory (N = 900, grid truncation only)")
    for X, o in out.items():
        D = o["D"]
        print("       X=%.1f  unit drift %.2e   chain number drift %.2e" %
              (X, (par.n * o["p"]).sum() + (np.arange(par.K + 1) * D).sum() - 1.0, o["p"].sum() / p0.sum() - 1.0))


def test_unzip_limit():
    """Only D4 backbiting, no redistribution. Chain end unzipping predicts mean DP falling linearly in theta."""
    par, p0 = build_params(900, 40, 60.0, s3=0.0, s5=0.0, e0=0.0)
    par.zeta[6:] = 0.0
    par.Z = np.zeros(par.N + 1)
    cum = np.cumsum(par.zeta)
    for m in range(1, par.N + 1):
        par.Z[m] = cum[min(par.K, m - 1)] if m - 1 >= 3 else 0.0
    out = simulate(par, p0, [0.1, 0.2, 0.3, 0.4, 0.5])
    print("TEST 3 chain end unzipping limit (only D4, no redistribution). Fast exchange makes active ends follow the chain number")
    print("       distribution, so units are lost at 4 per unit theta times the fraction f of chains longer than 4.")
    print("       Prediction dMn/dtheta = -4 f / P0 with f from the mean of the end point distributions, against the simulated slope")
    P0 = p0.sum()
    prev = (0.0, linear_moments(par, p0)[0], p0)
    for X, o in out.items():
        Mn = linear_moments(par, o["p"])[0]
        slope = (Mn - prev[1]) / (o["theta"] - prev[0])
        f_prev = prev[2][5:].sum() / prev[2].sum(); f_now = o["p"][5:].sum() / o["p"].sum()
        pred = -4.0 * 0.5 * (f_prev + f_now) / P0
        print("       X=%.1f  simulated slope %.2f   predicted %.2f   relative difference %.2e" % (X, slope, pred, abs(slope / pred - 1)))
        prev = (o["theta"], Mn, o["p"])


def full_model(par, p0, kt, rho_act, X_targets):
    N, K = par.N, par.K
    ki = None
    zeta = par.zeta
    rho0, _ = active_shape(par, p0)
    P0 = p0.sum()
    B0 = ((par.n[1:] - 1) * p0[1:]).sum()
    ki = kt * rho_act * P0 / B0          # base cleavage of a random Si-O bond, per bond
    Rss = rho_act * P0
    r0 = Rss * rho0[1:]
    pdor = p0[1:] - r0
    kk = np.arange(3, K + 1)
    y0 = np.concatenate([pdor, r0, np.zeros(K - 2)])

    def rhs(t, y):
        p = np.zeros(N + 1); r = np.zeros(N + 1)
        p[1:] = y[:N]; r[1:] = y[N:2 * N]
        P = p.sum(); R = r.sum()
        B = ((par.n - 1) * p).sum()
        T = tails(p, N)
        conv = fftconvolve(r[1:N + 1], T[1:N + 1])[:N - 1]
        gain1 = np.zeros(N + 1); gain1[2:] = conv
        dp = par.alpha * (r * P - p * R) + par.k_e * (gain1 - (par.n - 1) * p * R) + ki * (T[:N + 1] - (par.n - 1) * p) + kt * r
        ext = np.zeros(N + K + 1); ext[:N + 1] = r
        back = np.zeros(N + 1)
        for k in range(3, K + 1):
            back[1:N + 1] += zeta[k] * ext[1 + k:N + 1 + k]
        dr = par.alpha * (p * R - r * P) + par.k_e * (R * T[:N + 1] - r * B) - par.Z * r + back + ki * T[:N + 1] - kt * r
        cs = np.cumsum(r[::-1])[::-1]
        dD = np.array([zeta[k] * (cs[k + 1] if k + 1 <= N else 0.0) for k in range(3, K + 1)])
        dp[0] = 0; dr[0] = 0
        return np.concatenate([dp[1:], dr[1:], dD])

    Xs = sorted(X_targets)
    evs = []
    for X in Xs:
        def ev(t, y, X=X):
            return float((kk * y[2 * N:]).sum()) - X
        ev.terminal = False; ev.direction = 1
        evs.append(ev)
    t_hi = 4000.0
    for _ in range(8):
        sol = solve_ivp(rhs, (0, t_hi), y0, method="LSODA", rtol=1e-8, atol=1e-16, events=evs)
        if all(len(e) > 0 for e in sol.t_events):
            break
        t_hi *= 3
    out = {}
    for X, te, ye in zip(Xs, sol.t_events, sol.y_events):
        y = ye[0]
        c = np.zeros(N + 1); c[1:] = y[:N] + y[N:2 * N]
        D = np.zeros(K + 1); D[3:] = y[2 * N:]
        R = y[N:2 * N].sum()
        out[X] = dict(c=c, D=D, t=te[0], R=R)
    return out


def test_full(rho_act=1.0e-3):
    N, K = 80, 12
    par, p0 = build_params(N, K, 8.0)
    X = 0.5
    print("TEST 4 full model without the LCA (dynamic active ends, initiation by base cleavage of a random Si-O bond, neutralisation k_t) against the LCA at equal conversion X = %.1f" % X)
    print("       k_t     k_t/(alpha P)   nu backbiting per initiation   L1 error linear distribution    L1 error cyclic spectrum    rel error Mn")
    lca = simulate(par, p0, [X])[X]
    cl = lca["D"][3:] / lca["D"][3:].sum()
    for kt in [1e-5, 1e-4, 1e-3, 1e-2, 1e-1, 3e-1]:
        try:
            o = full_model(par, p0, kt, rho_act, [X])[X]
        except IndexError:
            print("       %7.0e   conversion not reached, chains too short for the approximation" % kt)
            continue
        c = o["c"]; D = o["D"]
        events_per_time = D[3:].sum() / o["t"]
        B_now = ((par.n[1:] - 1) * c[1:]).sum()
        init_rate = rho_act * kt * p0.sum() * B_now / ((par.n[1:] - 1) * p0[1:]).sum()
        nu = events_per_time / init_rate
        e_lin = np.abs(c[1:] - lca["p"][1:]).sum() / lca["p"][1:].sum()
        e_cyc = np.abs(D[3:] / D[3:].sum() - cl).sum()
        mn_f = (par.n * c).sum() / c.sum(); mn_l = linear_moments(par, lca["p"])[0]
        print("       %7.0e   %10.2e   %16.3g           %14.3e                  %14.3e          %10.3e" % (kt, kt / par.aP, nu, e_lin, e_cyc, abs(mn_f / mn_l - 1)))

# ### Step 5. Test 1. The sweep against the null vector of the full matrix
# The LCA says the active end vector is the null vector of a matrix A. The sweep should agree with a dense eigenvector calculation.

test_dense()

# ### Step 6. Test 2. Conservation of siloxane units and chains

test_conservation()

# ### Step 7. Test 3. Chain end unzipping limit
# With only D4 backbiting and no redistribution there is an analytic slope for the mean chain length.

test_unzip_limit()

# ### Step 8. Test 4. Full model without the LCA
# The full model keeps the active ends as dynamic species with initiation and neutralization. Its error against the LCA should scale as about 1.8 over nu, where nu is the number of backbiting events per initiation. This takes about two minutes. Set the switch to False to skip it.

RUN_FULL_MODEL = True
if RUN_FULL_MODEL:
    test_full()
else:
    print("Skipped")

# ### Step 9. Main run with the untuned ring rule
# Three redistribution strengths are run to conversions X = 0.1, 0.25, 0.5, 0.75 and 0.9. X is the fraction of siloxane units that have left as cyclics.

XS = [0.1, 0.25, 0.5, 0.75, 0.9]
CASES = [("None", 0.0), ("Moderate", 0.3), ("Strong", 3.0)]

def run_case(e0, rule="JS_all", Mn0=60.0, N=900, Xs=XS, **kw):
    par = SiloxaneParams(N=N, Mn0=Mn0, e0=e0, rule=rule, **kw)
    p0 = most_probable(par)
    set_exchange_constants(par, p0)
    return par, p0, simulate(par, p0, Xs)

main = {}
for name, e0 in CASES:
    main[name] = run_case(e0)
    print("done", name)

rows = []
for name, e0 in CASES:
    par, p0, out = main[name]
    for X in XS:
        o = out[X]; D = o["D"]; t = D[3:].sum()
        Mn, Mw, pdi = linear_moments(par, o["p"])
        rows.append([name, e0, X, o["theta"], Mn, Mw, pdi, D[3]/t, D[4]/t, D[5]/t, D[6:11].sum()/t, D[11:].sum()/t])
results = pd.DataFrame(rows, columns=["Redistribution", "e0", "X", "theta", "Mn", "Mw", "PDI", "D3", "D4", "D5", "D6 to D10", "D11 to D40"])
results

# ### Step 10. Linear chain distributions
# Without redistribution the chains are eaten from their ends and the long tail barely moves. With strong redistribution the whole peak slides to shorter lengths.

fig, axs = plt.subplots(1, 3, figsize=(14, 4.2), sharey=True)
cm = plt.cm.viridis(np.linspace(0.1, 0.9, len(XS)))
for ax, (name, e0) in zip(axs, CASES):
    par, p0, out = main[name]
    ax.plot(par.n[1:], par.n[1:]*p0[1:], "k", lw=2, label="X = 0")
    for c, X in zip(cm, XS):
        ax.plot(par.n[1:], par.n[1:]*out[X]["p"][1:], color=c, lw=1.8, label="X = %.2f" % X)
    ax.set_xlim(0, 250); ax.set_title(name + " redistribution"); ax.set_xlabel("Chain length n (siloxane units)"); ax.grid(alpha=0.3)
axs[0].set_ylabel("Units in chains of length n"); axs[0].legend(frameon=False, fontsize=8)
fig.tight_layout(); fig.savefig("p2_mwd.png", dpi=170); plt.show()

# ### Step 11. Mean chain length and polydispersity
# Mn follows Mn0 (1 minus X) for every case. The width of the distribution is where redistribution shows up.

fig, axs = plt.subplots(1, 2, figsize=(11, 4.2))
cols = ["#1b9e77", "#7570b3", "#d95f02"]
for c, (name, e0) in zip(cols, CASES):
    d = results[results.Redistribution == name]
    axs[0].plot(d.X, d.Mn, "o-", color=c, label=name)
    axs[1].plot(d.X, d.PDI, "o-", color=c, label=name)
axs[0].plot([0, 1], [60, 0], "k--", lw=0.8, label="Mn0 (1 - X)")
axs[0].set_xlabel("Conversion to cyclics X"); axs[0].set_ylabel("Mn of linear chains (units)"); axs[0].legend(frameon=False)
axs[1].set_xlabel("Conversion to cyclics X"); axs[1].set_ylabel("PDI of linear chains"); axs[1].legend(frameon=False, title="Redistribution")
for a in axs: a.grid(alpha=0.3)
fig.tight_layout(); fig.savefig("p2_moments.png", dpi=170); plt.show()

# ### Step 12. Cyclic spectrum, and why it is an input
# In the long chain limit the cyclic spectrum equals the ring weights zeta_k normalized. The cells below compare the untuned rule, the untuned rule without D3, and one tuned variant. The tuned variant puts the D4 share in by hand, so it is a sensitivity test and is not used for any conclusion. Published fluoride catalysed runs report 63 to 78 percent D4 (Deller et al., RSC Sustainability 2025).

# **How to read the comparison with experiment.** This model keeps every ring it forms, so its spectrum is the as formed mix. Reported D4 shares of 63 to 78 percent are for rings collected as a product. Vu et al. (Green Chem. 2023) isolate the rings by vacuum distillation, which favours volatile rings, so the reported mix need not equal the as formed mix. A fair comparison would need a ring removal step with vapor pressures, which this notebook does not include.
# 
# **Relation to Gavalas.** The silanolate active ends are ionic and not radical, so the LCA is applied by analogy. The structure is the same, because active ends are passed on by steps that conserve them. Termination here is a first order neutralization, so the scale comes from R = k_i B / k_t.

variants = [("Untuned, all rings (default)", dict(rule="JS_all")),
            ("Untuned, no D3", dict(rule="JS_noD3")),
            ("Tuned s3 = s5 = 0.05 (sensitivity only)", dict(s3=0.05, s5=0.05))]
spec_rows = []
for label, kw in variants:
    par, p0, out = run_case(0.3, Xs=[0.5], **kw)
    D = out[0.5]["D"]; t = D[3:].sum()
    spec_rows.append([label, D[3]/t, D[4]/t, D[5]/t, D[6:11].sum()/t, D[11:].sum()/t])
spectrum = pd.DataFrame(spec_rows, columns=["Ring weights", "D3", "D4", "D5", "D6 to D10", "D11 to D40"])
display(spectrum)

fig, ax = plt.subplots(figsize=(9, 4))
w = 0.26; groups = ["D3", "D4", "D5", "D6 to D10", "D11 to D40"]
for i, (label, kw) in enumerate(variants):
    ax.bar(np.arange(5) + (i - 1)*w, 100*spectrum.iloc[i][groups].astype(float), w, label=label)
ax.hlines([63, 78], 0.55, 1.45, colors="k", linestyles="--", lw=1)
ax.text(1.0, 85, "reported D4, 63 to 78 percent (collected rings)", ha="center", fontsize=8)
ax.set_xticks(range(5)); ax.set_xticklabels(groups); ax.set_ylabel("Share of cyclic product (percent)")
ax.legend(frameon=False, fontsize=8); ax.grid(alpha=0.3, axis="y")
fig.tight_layout(); fig.savefig("p2_spectrum.png", dpi=170); plt.show()

# ### Step 13. Does the spectrum change with conversion or feedstock length
# The model predicts a nearly flat spectrum in conversion. This is a testable prediction.

Xf = [0.1, 0.3, 0.5, 0.7, 0.9]
flat_rows = []
for Mn0, N in ((15.0, 300), (30.0, 450), (60.0, 900)):
    par, p0, out = run_case(0.3, Mn0=Mn0, N=N, Xs=Xf)
    for X in Xf:
        D = out[X]["D"]; flat_rows.append([Mn0, X, D[4]/D[3:].sum()])
flat = pd.DataFrame(flat_rows, columns=["Mn0", "X", "D4 share"]).pivot(index="X", columns="Mn0", values="D4 share")
flat

# ### Step 14. Summary table

summary = pd.DataFrame([
    ["Mn at X = 0.9", "Mn0 (1 - X) = 6.0", "%.2f, %.2f, %.2f" % tuple(results[results.X == 0.9].Mn)],
    ["PDI at X = 0.9, redistribution none, moderate, strong", "no reference value", "%.1f, %.1f, %.1f" % tuple(results[results.X == 0.9].PDI)],
    ["D4 share, untuned all rings", "63 to 78 percent reported for collected rings, not the as formed mix", "%.1f percent as formed" % (100*spectrum.iloc[0]["D4"])],
    ["D4 share, untuned no D3", "63 to 78 percent reported for collected rings, not the as formed mix", "%.1f percent as formed" % (100*spectrum.iloc[1]["D4"])],
    ["D4 share, tuned variant", "input put in by hand", "%.1f percent" % (100*spectrum.iloc[2]["D4"])],
], columns=["Quantity", "Reference", "Model"])
summary

# **Reading the summary.** The untuned model gives far less D4 than experiments report. This means the cyclic spectrum needs measured ring rate constants or a reversible ring opening step. What the model does predict without ring data is the flat spectrum in conversion, the exact fall of Mn and the strong effect of redistribution on the width of the polymer.

# ### Step 15. Save the tables and figures

with pd.ExcelWriter("Phase2_no_fitting_results.xlsx") as xw:
    inputs.to_excel(xw, sheet_name="Inputs and sources", index=False)
    results.to_excel(xw, sheet_name="Main results", index=False)
    spectrum.to_excel(xw, sheet_name="Ring weight variants", index=False)
    flat.to_excel(xw, sheet_name="Spectrum vs conversion")
    summary.to_excel(xw, sheet_name="Summary", index=False)
print("Saved Phase2_no_fitting_results.xlsx and three figures")
try:
    from google.colab import files
    for f in ["Phase2_no_fitting_results.xlsx", "p2_mwd.png", "p2_moments.png", "p2_spectrum.png"]:
        files.download(f)
except ImportError:
    print("Not running in Colab, the files are in the current folder")

# ## Ring weights from measured equilibrium constants (no fitting)
# With size independent ring opening, detailed balance gives zeta_k proportional to the cyclization constant K_k. K_4 to K_10 are from Carmichael and Winger (J. Polym. Sci. A 1965, 3, 971, Table VIII), independent of temperature from 25 to 178 C. K_3 = 0.024 mol Si-O per L at 423 K gives zeta_3 = 0.043 zeta_4, bracketed at other temperatures by a strain of 3 to 9 kcal per mol. Above D10 log K is interpolated to K = 1.05e-3 at x = 16.2 (Wright 1973, Table III) and then decays as x^-2.5. Wright's own K_4 to K_7 agree except for D5 (0.092 against 0.109). The spectrum is compared with the distillate shares of Vu et al. after normalizing to D3 to D5.

import numpy as np
N,K,Mn0=300,40,60.0
# Carmichael and Winger 1965 Table VIII averages, mol rings/L, T independent for n>=4
CW={4:0.185,5:0.109,6:0.034,7:0.0073,8:0.0026,9:0.0013,10:0.0008}
x0,K0=16.2,1.05e-3  # Wright 1973 Table III
Kv=np.zeros(K+1)
for k in range(4,K+1):
    if k in CW: Kv[k]=CW[k]
    elif k<x0: Kv[k]=np.exp(np.interp(np.log(k),[np.log(10),np.log(x0)],[np.log(0.0008),np.log(K0)]))
    else: Kv[k]=K0*(k/x0)**-2.5
def run(z3,X=0.5,e0=0.3,Mn=Mn0):
    par,p0=build_params(N,K,Mn,e0=e0)
    z=Kv/Kv[4]; z[3]=z3; par.zeta=z; cum=np.cumsum(z)
    for m in range(1,N+1): par.Z[m]=cum[min(K,m-1)] if m-1>=3 else 0.0
    return par,p0,simulate(par,p0,[X])[X]
def sh(D,w): v=D*(np.arange(K+1) if w else 1); return v/v.sum()
z3_150=0.024/3/(0.74/4)   # D3 K from C&W Table XI, at 150 C
print("zeta3/zeta4 at 150C",round(z3_150,4))
R=1.987e-3
for lab,z3 in [("D3 at 150C",z3_150),("D3 at 140C dH=3",z3_150*np.exp(-3/R*(1/413.15-1/423.15))),("D3 at 60C dH=3",z3_150*np.exp(-3/R*(1/333.15-1/423.15))),("D3 at 60C dH=9",z3_150*np.exp(-9/R*(1/333.15-1/423.15))),("D3 at 140C dH=9",z3_150*np.exp(-9/R*(1/413.15-1/423.15)))]:
    par,p0,o=run(z3); D=o['D']
    for w,wl in [(False,"num"),(True,"wt")]:
        s=sh(D,w); d=s[3:6]/s[3:6].sum()
        print(lab,"z3=%.4f"%z3,wl,"asformed D3,D4,D5,D6-10,D11+",np.round([s[3]*100,s[4]*100,s[5]*100,s[6:11].sum()*100,s[11:].sum()*100],1),"D3-5",np.round(d*100,1))
par,p0,o=run(z3_150,0.9); print("PDI e0=.3 X=.9",round(linear_moments(par,o['p'])[2],2))
par,p0,o=run(z3_150,0.9,0.0); print("PDI e0=0",round(linear_moments(par,o['p'])[2],2))
print("---- sensitivity")
for X in (0.1,0.5,0.9):
    par,p0,o=run(z3_150,X); D=o['D']; print("X",X,"D4 num %",round(100*D[4]/D.sum(),1))
for Mn in (15,30,60):
    par,p0,o=run(z3_150,0.5,0.3,Mn); D=o['D']; print("Mn0",Mn,"D4 num %",round(100*D[4]/D.sum(),1))
