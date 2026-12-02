import os, json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from t3_experiment import run_sweep

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = HERE

deltas = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.75, 1.0, 1.25, 1.5, 2.0, 2.5, 3.0, 4.0, 5.0]
R = run_sweep(deltas, n_inst=500, N=8, beta=10)

d   = np.array(deltas)
eps = np.array([R[x]["eps_mean"] for x in deltas])
eci = np.array([R[x]["eps_ci"] for x in deltas])
mkx = np.array([R[x]["mk_excess"] for x in deltas])
mci = np.array([R[x]["mk_excess_ci"] for x in deltas])

# linear fit in the rising regime (delta in [0.5, 3]) -> slope ~ O(L)
mask = (d >= 0.5) & (d <= 3.0)
slope, intc = np.polyfit(d[mask], eps[mask], 1)
print(f"rising-regime slope = {slope:.4f}, intercept = {intc:.4f}")

plt.rcParams.update({"font.size": 12, "axes.titlesize": 13, "figure.dpi": 120})
fig, ax = plt.subplots(1, 2, figsize=(11.5, 4.3), constrained_layout=True)

# Panel (a): per-round equilibrium gap vs prediction error
ax[0].fill_between(d, eps - eci, eps + eci, color="#2b6cb0", alpha=0.18)
ax[0].plot(d, eps, "o-", color="#2b6cb0", lw=2, ms=5, label=r"measured $\epsilon$ (per-round regret)")
ax[0].plot(d, slope * d, "--", color="#e53e3e", lw=1.6, label=rf"$O(L\,\delta_{{pred}})$ reference (slope {slope:.3f})")
ax[0].set_xlabel(r"prediction error  $\delta_{pred}$  (slots)")
ax[0].set_ylabel(r"per-round equilibrium gap  $\epsilon$")
ax[0].set_title(r"(a) $\epsilon \leq O(L\,\delta_{pred})$, and $\epsilon \to 0$ as $\delta_{pred}\to 0$")
ax[0].legend(frameon=False, fontsize=10, loc="upper left")
ax[0].grid(alpha=0.25)

# Panel (b): makespan excess over oracle vs prediction error
ax[1].fill_between(d, mkx - mci, mkx + mci, color="#2f855a", alpha=0.18)
ax[1].plot(d, mkx, "s-", color="#2f855a", lw=2, ms=5, label="measured makespan excess")
ax[1].set_xlabel(r"prediction error  $\delta_{pred}$  (slots)")
ax[1].set_ylabel(r"makespan excess over oracle  (slots)")
ax[1].set_title(r"(b) makespan excess $= O(L\,\delta_{pred})$")
ax[1].legend(frameon=False, fontsize=10, loc="upper left")
ax[1].grid(alpha=0.25)

fig.suptitle(r"Empirical validation of Theorem T3  (grid, $N=8$, 500 paired instances, 95% CI)", fontsize=12)
fig.savefig(os.path.join(OUT, "fig_T3_validation.png"), dpi=300, bbox_inches="tight", facecolor="white")
print("saved fig_T3_validation.png")

json.dump({str(x): R[x] for x in deltas}, open(os.path.join(OUT, "t3_results.json"), "w"), indent=2)
print("\n%10s %10s %9s %10s" % ("delta", "eps", "+/-CI", "mk_excess"))
for x in deltas:
    print("%10.2f %10.4f %9.4f %10.4f" % (x, R[x]["eps_mean"], R[x]["eps_ci"], R[x]["mk_excess"]))
