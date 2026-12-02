"""
Option 2: topology and team-size robustness of Theorem T3.

For every (topology, N) we sweep the ordering-error magnitude delta_pred and measure the
per-round equilibrium gap epsilon, exactly as in t3_experiment. We then (i) confirm consistency
(epsilon -> 0 as delta_pred -> 0) and (ii) fit the rising-regime slope dE/d(delta) in [0.5, 3],
which Theorem T3 predicts is bounded by O(L) uniformly over topology and scale.
"""
import os, sys, json, time
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from t3_experiment import run_sweep

HERE = os.path.dirname(os.path.abspath(__file__))
TOPOS = ["grid", "warehouse", "smallworld", "geometric"]
NS = [4, 6, 8, 10, 12]
DELTAS = [0.0, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 5.0]
NICE = {"grid": "grid", "warehouse": "warehouse",
        "smallworld": "small-world", "geometric": "random-geometric"}


def fit_slope(d, eps):
    d = np.array(d); eps = np.array(eps)
    mask = (d >= 0.5) & (d <= 3.0)
    s, b = np.polyfit(d[mask], eps[mask], 1)
    return float(s), float(b)


def main(n_inst=150):
    res = {}
    t0 = time.time()
    for gt in TOPOS:
        res[gt] = {}
        for N in NS:
            R = run_sweep(DELTAS, n_inst=n_inst, N=N, beta=10, graph_type=gt)
            eps = [R[x]["eps_mean"] for x in DELTAS]
            ci  = [R[x]["eps_ci"] for x in DELTAS]
            sl, bi = fit_slope(DELTAS, eps)
            res[gt][N] = dict(eps=eps, ci=ci, slope=sl, intercept=bi,
                              eps0=R[0.0]["eps_mean"])
            print(f"{gt:11s} N={N:2d}  slope={sl:.4f}  intercept={bi:+.4f}  eps(0)={R[0.0]['eps_mean']:.4f}  [{time.time()-t0:.0f}s]")
    json.dump(res, open(os.path.join(HERE, "topo_results.json"), "w"), indent=2)

    # ---- Figure 1: 4 panels, epsilon vs delta for each N ----
    plt.rcParams.update({"font.size": 11})
    fig, ax = plt.subplots(2, 2, figsize=(11.5, 8.6), constrained_layout=True)
    cmap = plt.cm.viridis(np.linspace(0.1, 0.85, len(NS)))
    for a, gt in zip(ax.flat, TOPOS):
        for c, N in zip(cmap, NS):
            e = np.array(res[gt][N]["eps"]); ci = np.array(res[gt][N]["ci"])
            a.fill_between(DELTAS, e - ci, e + ci, color=c, alpha=0.12)
            a.plot(DELTAS, e, "o-", color=c, lw=1.8, ms=4, label=f"N={N}")
        a.set_title(f"({NICE[gt]})")
        a.set_xlabel(r"prediction error  $\delta_{pred}$  (slots)")
        a.set_ylabel(r"per-round gap  $\epsilon$")
        a.grid(alpha=0.25); a.legend(frameon=False, fontsize=9, ncol=2, loc="upper left")
    fig.suptitle(r"T3 across topologies and team sizes: $\epsilon \to 0$ at $\delta_{pred}=0$ and $\epsilon = O(L\,\delta_{pred})$  (150 paired instances, 95% CI)",
                 fontsize=12)
    fig.savefig(os.path.join(HERE, "fig_topo_curves.png"), dpi=300, bbox_inches="tight", facecolor="white")
    print("saved fig_topo_curves.png")

    # ---- Figure 2: rising-regime slope vs N (bounded O(L) across settings) ----
    fig2, ax2 = plt.subplots(figsize=(7.4, 5.0), constrained_layout=True)
    marks = {"grid": "o-", "warehouse": "s-", "smallworld": "^-", "geometric": "d-"}
    for gt in TOPOS:
        sl = [res[gt][N]["slope"] for N in NS]
        ax2.plot(NS, sl, marks[gt], lw=2, ms=7, label=NICE[gt])
    ax2.set_xlabel("team size  N")
    ax2.set_ylabel(r"rising-regime slope  $d\epsilon/d\delta_{pred}$  (effective $L$)")
    ax2.set_title("Degradation slope stays bounded across topology and scale")
    ax2.set_xticks(NS); ax2.grid(alpha=0.25); ax2.legend(frameon=False)
    fig2.savefig(os.path.join(HERE, "fig_topo_slopes.png"), dpi=300, bbox_inches="tight", facecolor="white")
    print("saved fig_topo_slopes.png")

    # consistency summary
    worst_eps0 = max(res[gt][N]["eps0"] for gt in TOPOS for N in NS)
    print(f"\nconsistency check: max epsilon at delta=0 over all (topology,N) = {worst_eps0:.4g} (expected 0)")


if __name__ == "__main__":
    main(n_inst=150)
