"""
Comment 8: head-to-head comparison of the proposed coordinator against real MAPF baselines
(Prioritized Planning, PIBT, CBS) on shared instances, reporting makespan, handoff success,
congestion events, and runtime. CBS is run only at small N (it does not scale); its solve rate
within an expansion cap is itself reported.

Honest framing: PP/PIBT/CBS are collision-free routers that do not model timed handoffs; the
rendezvous node is given capacity 2 so partners *can* share it, but the baselines do not schedule
the co-location. The proposed coordinator actively secures the handoff via the target-slot +
slack rule (Prop. 1), at comparable makespan and fully decentralized.
"""
import sys, os, json, time
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from env import config_for, make_instance
from policies import simulate_equilibrium, Opts, run_pp
from baselines import run_pibt, run_cbs

HERE = os.path.dirname(os.path.abspath(__file__))
TOPOS = ["grid", "warehouse", "smallworld", "geometric"]
NS = [4, 6, 8, 12, 20]
CBS_NS = [4, 6, 8]


def ours(G, cfg, m):
    r = simulate_equilibrium(G, cfg, m, np.random.default_rng(0),
          Opts(use_seed=True, use_token=True, use_urgency=True, use_work=True,
               use_rendezvous=True, target_slot=True, eta=0.0))
    return dict(makespan=r.makespan, handoff_success=r.handoff_success,
                congestion_events=r.congestion_events, finished=r.finished_all)


def pp(G, cfg, m):
    r = run_pp(G, cfg, m)
    if r is None:
        return None
    return dict(makespan=r.makespan, handoff_success=r.handoff_success,
                congestion_events=r.congestion_events, finished=r.finished_all)


def pibt(G, cfg, m):
    return run_pibt(G, cfg, m)


def _agg(xs):
    xs = np.array(xs, float)
    return dict(mean=float(xs.mean()), ci=float(1.96 * xs.std(ddof=1) / np.sqrt(len(xs))) if len(xs) > 1 else 0.0)


def run(n_inst=80, cbs_inst=40):
    out = {}
    t0 = time.time()
    for gt in TOPOS:
        out[gt] = {}
        for N in NS:
            cfg = config_for(N, seed=1, beta=10, graph_type=gt)
            insts = [make_instance(cfg, 100000 + s) for s in range(n_inst)]
            rec = {m: dict(mk=[], hs=[], cg=[], fin=[], tms=[]) for m in ["ours", "PP", "PIBT"]}
            for (G, m) in insts:
                for name, fn in [("ours", ours), ("PP", pp), ("PIBT", pibt)]:
                    t1 = time.perf_counter()
                    r = fn(G, cfg, m)
                    dt = time.perf_counter() - t1
                    if r is None:
                        continue
                    rec[name]["mk"].append(r["makespan"]); rec[name]["hs"].append(r["handoff_success"])
                    rec[name]["cg"].append(r["congestion_events"]); rec[name]["fin"].append(float(r["finished"]))
                    rec[name]["tms"].append(dt * 1000.0)
            cell = {}
            for name in rec:
                d = rec[name]
                if d["mk"]:
                    cell[name] = dict(makespan=_agg(d["mk"]), handoff=_agg(d["hs"]),
                                      congestion=_agg(d["cg"]), finish_rate=float(np.mean(d["fin"])),
                                      time_ms=_agg(d["tms"]), n=len(d["mk"]))
            # CBS only at small N
            if N in CBS_NS:
                solved, mk, hs, tms = 0, [], [], []
                for (G, m) in insts[:cbs_inst]:
                    t1 = time.perf_counter()
                    r = run_cbs(G, cfg, m)
                    dt = time.perf_counter() - t1
                    if r is not None:
                        solved += 1; mk.append(r["makespan"]); hs.append(r["handoff_success"]); tms.append(dt * 1000.0)
                if mk:
                    cell["CBS"] = dict(makespan=_agg(mk), handoff=_agg(hs), time_ms=_agg(tms),
                                       solve_rate=solved / cbs_inst, n=len(mk))
                else:
                    cell["CBS"] = dict(solve_rate=solved / cbs_inst, n=0)
            out[gt][N] = cell
            msg = f"{gt:11s} N={N:2d}  " + "  ".join(
                f"{m}:mk={cell[m]['makespan']['mean']:.1f},hs={cell[m]['handoff']['mean']:.2f}"
                for m in ["ours", "PP", "PIBT"] if m in cell)
            if "CBS" in cell and "makespan" in cell["CBS"]:
                msg += f"  CBS:mk={cell['CBS']['makespan']['mean']:.1f},hs={cell['CBS']['handoff']['mean']:.2f},solve={cell['CBS']['solve_rate']:.2f}"
            elif "CBS" in cell:
                msg += f"  CBS:solve={cell['CBS']['solve_rate']:.2f}"
            print(msg + f"   [{time.time()-t0:.0f}s]")
    json.dump(out, open(os.path.join(HERE, "baseline_results.json"), "w"), indent=2)
    make_figure(out)
    print("done.")


def make_figure(out):
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    NICE = {"grid": "grid", "warehouse": "warehouse", "smallworld": "small-world", "geometric": "random-geometric"}
    methods = ["ours", "PP", "PIBT", "CBS"]
    colors = {"ours": "#2b6cb0", "PP": "#2f855a", "PIBT": "#c53030", "CBS": "#d69e2e"}
    fig, axes = plt.subplots(2, 4, figsize=(17, 8), constrained_layout=True)
    for col, gt in enumerate(TOPOS):
        axm, axh = axes[0][col], axes[1][col]
        for meth in methods:
            Ns = [N for N in NS if meth in out[gt].get(N, {}) and "makespan" in out[gt][N][meth]]
            if not Ns:
                continue
            axm.plot(Ns, [out[gt][N][meth]["makespan"]["mean"] for N in Ns], "o-",
                     color=colors[meth], lw=1.8, ms=5, label=meth)
            axh.plot(Ns, [out[gt][N][meth]["handoff"]["mean"] for N in Ns], "o-",
                     color=colors[meth], lw=1.8, ms=5, label=meth)
        axm.set_title(NICE[gt]); axm.set_ylabel("makespan" if col == 0 else "")
        axh.set_ylabel("handoff success" if col == 0 else ""); axh.set_ylim(-0.03, 1.05)
        axh.set_xlabel("team size  N")
        for a in (axm, axh):
            a.grid(alpha=0.25); a.set_xticks(NS)
        if col == 0:
            axm.legend(frameon=False, fontsize=9); axh.legend(frameon=False, fontsize=9)
    fig.suptitle("Proposed coordinator vs. MAPF baselines (PP, PIBT, CBS): makespan (top) and timed-handoff success (bottom)",
                 fontsize=13)
    fig.savefig(os.path.join(HERE, "fig_baselines.png"), dpi=300, bbox_inches="tight", facecolor="white")
    print("saved fig_baselines.png")


if __name__ == "__main__":
    run()
