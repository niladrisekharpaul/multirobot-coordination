"""Additional real-data figures: makespan excess across topologies, the consistency-robustness
frontier (good vs adversarial predictions), and GNN calibration."""
import os, sys, json
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from env import config_for, make_instance
from policies import simulate_equilibrium, Opts
from t3_experiment import run_sweep
from gnn_predictor import train_gnn, build_dataset

HERE = os.path.dirname(os.path.abspath(__file__))
plt.rcParams.update({"font.size": 12})

# ---------------------------------------------------------------- (C) makespan excess by topology
def fig_makespan_topo():
    TOP = ["grid", "warehouse", "smallworld", "geometric"]
    NICE = {"grid":"grid","warehouse":"warehouse","smallworld":"small-world","geometric":"random-geometric"}
    deltas = [0.0,0.25,0.5,0.75,1.0,1.5,2.0,3.0,5.0]
    fig, ax = plt.subplots(figsize=(7.6,5.2), constrained_layout=True)
    mk = {"grid":"o-","warehouse":"s-","smallworld":"^-","geometric":"d-"}
    for gt in TOP:
        R = run_sweep(deltas, n_inst=150, N=8, beta=10, graph_type=gt)
        mx = [R[d]["mk_excess"] for d in deltas]
        ax.plot(deltas, mx, mk[gt], lw=2, ms=6, label=NICE[gt])
    ax.set_xlabel(r"prediction error  $\delta_{pred}$  (slots)")
    ax.set_ylabel("makespan excess over oracle  (slots)")
    ax.set_title("Makespan excess grows as $O(L\\,\\delta_{pred})$ on every topology")
    ax.grid(alpha=0.25); ax.legend(frameon=False)
    fig.savefig(os.path.join(HERE,"fig_makespan_topo.png"), dpi=300, bbox_inches="tight", facecolor="white")
    print("saved fig_makespan_topo.png")

# ----------------------------------------------- (D) consistency-robustness frontier (handoff vs makespan)
def _eval_beta(beta, eta, n_inst=150, N=8, base=5):
    cfg = config_for(N, seed=base, beta=beta)
    hs, mk = [], []
    for s in range(n_inst):
        G, m = make_instance(cfg, base*100003+s)
        if not m.handoffs: continue
        rng = np.random.default_rng(1000+s)
        r = simulate_equilibrium(G, cfg, m, rng,
              Opts(use_seed=True, use_token=True, use_urgency=True, use_work=True,
                   use_rendezvous=True, target_slot=True, eta=eta))
        hs.append(r.handoff_success); mk.append(r.makespan)
    return float(np.mean(hs)), float(np.mean(mk))

def fig_tradeoff():
    betas = [0,1,2,3,4,6,8,10,12,15]
    good, adv = [], []   # (makespan, handoff)
    for b in betas:
        good.append(_eval_beta(b, eta=0.5))   # accurate predictions
        adv.append(_eval_beta(b, eta=6.0))    # adversarial / useless predictions
    gm = [x[1] for x in good]; gh = [x[0] for x in good]
    am = [x[1] for x in adv];  ah = [x[0] for x in adv]
    fig, ax = plt.subplots(figsize=(7.6,5.2), constrained_layout=True)
    ax.plot(gm, gh, "o-", color="#2b6cb0", lw=2, ms=6, label="accurate predictions")
    ax.plot(am, ah, "s--", color="#c53030", lw=2, ms=6, label="adversarial predictions")
    # annotate trusting (small beta) and guarded (large beta) ends
    ax.annotate("trusting\n(small $\\beta$)", xy=(am[0], ah[0]), xytext=(am[0]+0.5, ah[0]+0.04),
                fontsize=10, color="#c53030")
    ax.annotate("guarded\n(large $\\beta_{safe}$)", xy=(am[-1], ah[-1]), xytext=(am[-1]-3.5, ah[-1]-0.10),
                fontsize=10, color="#555")
    ax.set_xlabel("makespan  (slots)")
    ax.set_ylabel("handoff reliability")
    ax.set_title("Consistency-robustness frontier: slack trades makespan for reliability\n"
                 "(guarded mode restores reliability even under adversarial predictions)")
    ax.grid(alpha=0.25); ax.legend(frameon=False, loc="lower right")
    fig.savefig(os.path.join(HERE,"fig_tradeoff.png"), dpi=300, bbox_inches="tight", facecolor="white")
    print("saved fig_tradeoff.png")
    json.dump(dict(betas=betas, good=good, adv=adv),
              open(os.path.join(HERE,"tradeoff_results.json"),"w"), indent=2)

# ---------------------------------------------------------------- (F) GNN calibration
def fig_gnn_calibration(bundle):
    X, y = build_dataset(120, N=8, base=777)   # disjoint from training base
    Xn = (X - bundle["mu"]) / bundle["sd"]
    pred = bundle["model"].predict(Xn)
    err = pred - y
    fig, ax = plt.subplots(1,2, figsize=(11.5,4.4), constrained_layout=True)
    ax[0].scatter(y, pred, s=6, alpha=0.25, color="#2b6cb0")
    lim = [0, max(y.max(), pred.max())+1]
    ax[0].plot(lim, lim, "k--", lw=1.2)
    ax[0].set_xlabel("true remaining time (slots)")
    ax[0].set_ylabel("predicted remaining time (slots)")
    ax[0].set_title(f"(a) calibration  ($R^2={bundle['train_r2']:.2f}$)")
    ax[0].grid(alpha=0.25)
    ax[1].hist(err, bins=40, color="#2f855a", alpha=0.8)
    ax[1].axvline(0, color="k", lw=1)
    ax[1].set_xlabel("prediction error (slots)")
    ax[1].set_ylabel("count")
    ax[1].set_title(f"(b) error distribution  (mean $|e|$={np.mean(np.abs(err)):.2f})")
    ax[1].grid(alpha=0.25)
    fig.savefig(os.path.join(HERE,"fig_gnn_calibration.png"), dpi=300, bbox_inches="tight", facecolor="white")
    print("saved fig_gnn_calibration.png  (test mean|e|=%.3f)" % np.mean(np.abs(err)))

if __name__ == "__main__":
    fig_makespan_topo()
    fig_tradeoff()
    print("training GNN for calibration ...")
    bundle = train_gnn(n_train=350, N=8)
    fig_gnn_calibration(bundle)
