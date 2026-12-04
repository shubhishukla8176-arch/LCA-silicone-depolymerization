"""Regenerates Fig. 1 (chain length distributions) and Fig. 2 (error of the LCA against nu)
of the communication. Run after placing this file next to phase2_lca_silicone.py.
Fig. 1 is recomputed from the model. Fig. 2 plots the measured errors that
phase2_lca_silicone.py prints in Test 4 (silicone, Table S6 of the SI) and by hexadecane_error_test/full_model.py (hexadecane).
The values are typed in below from the logs in expected_output."""
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
src = open("phase2_lca_silicone.py").read()
head = src.split("RUN_FULL_MODEL = True")[0]          # model code and test definitions only, tests are not run
exec(head.replace("plt.show()", "pass"))
exec(src.split("XS = [0.1, 0.25, 0.5, 0.75, 0.9]")[1].split("main = {}")[0].join(["XS = [0.1, 0.25, 0.5, 0.75, 0.9]", ""]).replace("CASES = [(\"None\", 0.0), (\"Moderate\", 0.3), (\"Strong\", 3.0)]", ""))
XS = [0.1, 0.25, 0.5, 0.75, 0.9]
fig, axs = plt.subplots(2, 1, figsize=(3.4, 2.9), sharex=True, sharey=True)
cm = plt.cm.viridis(np.linspace(0.05, 0.9, len(XS)))
for ax, e0, lab in zip(axs, (0.0, 3.0), ("(a) No redistribution", "(b) Strong redistribution")):
    par, p0, out = run_case(e0)
    ax.plot(par.n[1:], par.n[1:]*p0[1:], "k", lw=1.4, label="X = 0")
    for c, X in zip(cm, XS):
        ax.plot(par.n[1:], par.n[1:]*out[X]["p"][1:], color=c, lw=1.1, label="X = %.2f" % X)
    ax.set_xlim(0, 250); ax.text(0.98, 0.93, lab, transform=ax.transAxes, ha="right", va="top", fontsize=8)
axs[0].legend(frameon=False, ncol=3, fontsize=6, loc="center right", bbox_to_anchor=(1.0, 0.55))
axs[1].set_xlabel("Chain length n (siloxane units)"); fig.supylabel("Units in chains of length n")
fig.tight_layout(); fig.savefig("article_fig1_mwd.png", dpi=300); plt.close(fig)
# Fig. 2
nu1 = np.array([1e7, 1e5, 1e3, 103, 10.3]); ep = np.array([1.2e-7, 1.1e-5, 1.1e-3, 1.1e-2, 9.9e-2]); eo = np.array([1.4e-7, 1.4e-5, 1.4e-3, 1.4e-2, 1.3e-1])
nu2 = np.array([4.14e5, 4.11e4, 3.88e3, 289, 26, 8.3]); lin = np.array([2.666e-5, 5.139e-5, 4.724e-4, 6.095e-3, 6.844e-2, 2.194e-1]); cyc = np.array([8.748e-7, 3.31e-6, 4.035e-5, 4.732e-4, 5.24e-3, 1.654e-2])
fig, ax = plt.subplots(figsize=(3.4, 2.25))
ax.loglog(nu1, ep, "o-", ms=3, label="Hexadecane, paraffins"); ax.loglog(nu1, eo, "s-", ms=3, label="Hexadecane, olefins")
ax.loglog(nu2, lin, "^-", ms=3.2, label="Silicone, linear chains"); ax.loglog(nu2, cyc, "v-", ms=3.2, label="Silicone, cyclic spectrum")
x = np.logspace(0, 7.3, 20); ax.loglog(x, 1.8/x, "k--", lw=0.8, label="1.8/nu")
ax.set_xlabel("Kinetic chain length nu"); ax.set_ylabel("Error of the LCA"); ax.set_xlim(0.8, 3e7); ax.set_ylim(1e-8, 5)
ax.legend(frameon=False, fontsize=6.3, loc="lower left"); ax.grid(alpha=0.25, lw=0.4)
fig.tight_layout(); fig.savefig("article_fig2_error.png", dpi=300)
print("wrote article_fig1_mwd.png and article_fig2_error.png")
