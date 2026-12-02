"""
Comment 7 (scalability): extend Theorem T3's topology/team-size study to large teams,
N in {4,6,8,10,12,20,50,100}, and report runtime, peak memory and coordination overhead
as the team grows.

For every (topology, N) cell we:
  * sweep the ordering-error magnitude delta_pred and measure the per-round equilibrium
    gap epsilon (consistency at delta=0 and the rising-regime slope dE/d delta in [0.5,3]);
  * record wall-clock time for the full sweep, the peak resident memory of a FRESH worker
    process (clean per-cell footprint), and the mean rounds-to-completion (makespan) at
    delta=0 as a coordination-overhead proxy.

Each cell runs in its own subprocess (driver mode) so the peak-memory figure is not
contaminated by earlier cells; results are appended to scal_partial.jsonl as they finish,
so a long background run keeps partial results if interrupted.
"""
import sys, os, json, time, subprocess, resource
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

TOPOS = ["grid", "warehouse", "smallworld", "geometric"]
NICE = {"grid": "grid", "warehouse": "warehouse",
        "smallworld": "small-world", "geometric": "random-geometric"}
NS = [4, 6, 8, 10, 12, 20, 50, 100]
DELTAS = [0.0, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 5.0]
# fewer paired instances at very large N (compute), still enough for tight CIs
NINST = {4: 120, 6: 120, 8: 120, 10: 120, 12: 120, 20: 120, 50: 90, 100: 60}
PARTIAL = os.path.join(HERE, "scal_partial.jsonl")


def fit_slope(d, eps):
    d = np.array(d); eps = np.array(eps)
    m = (d >= 0.5) & (d <= 3.0)
    s, b = np.polyfit(d[m], eps[m], 1)
    return float(s), float(b)


def mean_makespan_at_zero(N, gt, n=40, base=1):
    """Coordination overhead proxy: mean rounds-to-completion under the oracle order."""
    from env import config_for, make_instance
    from t3_experiment import rollout
    cfg = config_for(N, seed=base, beta=10, graph_type=gt)
    mks, binds = [], []
    for s in range(n):
        G, m = make_instance(cfg, base * 100000 + s)
        mk, _, b = rollout(G, cfg, m, 0.0, np.random.default_rng(0), measure=True)
        mks.append(mk); binds.append(b)
    return float(np.mean(mks)), float(np.mean(binds))


def run_cell(gt, N, ninst):
    from t3_experiment import run_sweep
    t0 = time.perf_counter()
    R = run_sweep(DELTAS, n_inst=ninst, N=N, beta=10, graph_type=gt)
    wall = time.perf_counter() - t0
    eps = [R[d]["eps_mean"] for d in DELTAS]
    ci = [R[d]["eps_ci"] for d in DELTAS]
    sl, bi = fit_slope(DELTAS, eps)
    mk0, bind0 = mean_makespan_at_zero(N, gt)
    peak_kb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss  # Linux: KiB
    return dict(topo=gt, N=N, ninst=ninst, eps=eps, ci=ci, eps0=eps[0],
                slope=sl, intercept=bi, wall_s=wall,
                time_per_inst_ms=1000.0 * wall / (ninst * len(DELTAS)),
                peak_mb=peak_kb / 1024.0, mean_makespan=mk0, mean_binding_rounds=bind0)


def worker():
    gt, N, ninst = sys.argv[2], int(sys.argv[3]), int(sys.argv[4])
    row = run_cell(gt, N, ninst)
    with open(PARTIAL, "a") as f:
        f.write(json.dumps(row) + "\n")
    print(json.dumps(row))


def driver():
    open(PARTIAL, "w").close()  # reset
    results = []
    t0 = time.time()
    for gt in TOPOS:
        for N in NS:
            ninst = NINST[N]
            p = subprocess.run([sys.executable, "-I", os.path.abspath(__file__),
                                "worker", gt, str(N), str(ninst)],
                               capture_output=True, text=True, cwd=HERE)
            if p.returncode != 0:
                print(f"[FAIL] {gt} N={N}: {p.stderr.strip()[-400:]}")
                continue
            row = json.loads(p.stdout.strip().splitlines()[-1])
            results.append(row)
            print(f"{gt:11s} N={N:3d}  eps0={row['eps0']:.4f}  slope={row['slope']:.4f}  "
                  f"mk={row['mean_makespan']:.1f}  {row['time_per_inst_ms']:.1f} ms/inst  "
                  f"peak={row['peak_mb']:.0f} MB  [{time.time()-t0:.0f}s]")
    json.dump(results, open(os.path.join(HERE, "scalability_results.json"), "w"), indent=2)
    make_figures(results)
    worst0 = max(r["eps0"] for r in results)
    print(f"\nconsistency: max eps0 over all (topology,N) = {worst0:.4g}  (expected 0)")
    print("done.")


def make_figures(results):
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    by = {(r["topo"], r["N"]): r for r in results}
    marks = {"grid": "o-", "warehouse": "s-", "smallworld": "^-", "geometric": "d-"}

    # Figure: 3 panels -- (a) consistency eps0 vs N, (b) runtime/instance vs N, (c) peak memory vs N
    fig, ax = plt.subplots(1, 3, figsize=(15, 4.4), constrained_layout=True)
    for gt in TOPOS:
        Ns = [N for N in NS if (gt, N) in by]
        ax[0].plot(Ns, [by[(gt, N)]["eps0"] for N in Ns], marks[gt], lw=2, ms=6, label=NICE[gt])
        ax[1].plot(Ns, [by[(gt, N)]["time_per_inst_ms"] for N in Ns], marks[gt], lw=2, ms=6, label=NICE[gt])
        ax[2].plot(Ns, [by[(gt, N)]["peak_mb"] for N in Ns], marks[gt], lw=2, ms=6, label=NICE[gt])
    ax[0].set_title("(a) consistency holds at scale"); ax[0].set_ylabel(r"$\epsilon$ at $\delta_{pred}=0$")
    ax[0].set_ylim(-0.02, 0.5)
    ax[1].set_title("(b) runtime per instance"); ax[1].set_ylabel("time per instance (ms)")
    ax[2].set_title("(c) peak memory"); ax[2].set_ylabel("peak resident memory (MB)")
    for a in ax:
        a.set_xlabel("team size  N"); a.set_xticks(NS); a.grid(alpha=0.25); a.legend(frameon=False, fontsize=9)
    fig.suptitle("Scalability to large teams (N up to 100): consistency, runtime and memory", fontsize=13)
    fig.savefig(os.path.join(HERE, "fig_scalability.png"), dpi=300, bbox_inches="tight", facecolor="white")
    print("saved fig_scalability.png")

    # Figure: degradation slope (effective L) vs N -- stays bounded as the team grows
    fig2, ax2 = plt.subplots(figsize=(7.4, 5.0), constrained_layout=True)
    for gt in TOPOS:
        Ns = [N for N in NS if (gt, N) in by]
        ax2.plot(Ns, [by[(gt, N)]["slope"] for N in Ns], marks[gt], lw=2, ms=7, label=NICE[gt])
    ax2.set_xlabel("team size  N")
    ax2.set_ylabel(r"rising-regime slope  $d\epsilon/d\delta_{pred}$  (effective $L$)")
    ax2.set_title("Degradation stays linear in $\\delta_{pred}$ at every scale;\n"
                  "the effective slope grows with team size as congestion rises")
    ax2.set_xticks(NS); ax2.grid(alpha=0.25); ax2.legend(frameon=False)
    fig2.savefig(os.path.join(HERE, "fig_scalability_slope.png"), dpi=300, bbox_inches="tight", facecolor="white")
    print("saved fig_scalability_slope.png")


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "worker":
        worker()
    else:
        driver()
