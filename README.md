# Learning-Augmented Decentralized Multi-Robot Coordination

Reference implementation and experiment code for the paper

> **Learning-Augmented Decentralized Multi-Robot Coordination with Certified Equilibrium and Handoff Guarantees**
> N. S. Paul, B. Pradhan, S. K. Ghosal.

This repository reproduces every figure and table in the paper. The entire pipeline —
simulator, coordinator, baselines, predictor, and plotting — runs on a standard
scientific-Python stack and requires **no deep-learning framework** (the predictor is a
torch-free simplified graph convolution followed by a small MLP).

---

## 1. Installation

```bash
python -m venv venv && source venv/bin/activate      # optional
pip install -r requirements.txt
```

Tested with Python 3.10–3.13. Dependencies: `numpy`, `scipy`, `networkx`,
`scikit-learn`, `matplotlib`.

## 2. Repository layout

```
src/
  env.py                 # graph environments (grid, warehouse, small-world,
                         #   random-geometric, maze), missions, routes
  policies.py            # the proposed coordinator (simulate_equilibrium) and
                         #   prioritized planning (run_pp), plus baselines
  baselines.py           # PIBT and CBS multi-agent path-finding baselines
  gnn_predictor.py       # torch-free temporal simplified-graph-convolution predictor
  t3_experiment.py       # per-round equilibrium gap vs prediction error (Theorem 3)
  topo_sweep.py          # T3 across topologies and team sizes (N = 4..12)
  scalability_sweep.py   # scalability to large teams (N up to 100): consistency,
                         #   runtime, peak memory
  baseline_compare.py    # proposed coordinator vs PP / PIBT / CBS
  error_robustness.py    # robustness to biased / AR(1) / heavy-tailed error laws
  predictor_bench.py     # predictor benchmark (MAE, RMSE, max|e|, R^2) on held-out data
  predictor_congestion.py# "where does learning help" study (congestion-time target)
  extra_figs.py          # makespan-by-topology, consistency-robustness frontier,
                         #   predictor calibration
  run_gnn_point.py       # operating point of the learned predictor on the certified curve
  plot_t3.py             # Theorem-3 validation figure
  schematics.py          # problem and architecture schematics
```

All scripts are self-contained and add their own directory to `sys.path`, so each can be
run directly:

```bash
python src/<script>.py
```

Figures and JSON result files are written next to the scripts (inside `src/`).

## 3. Reproducing the figures and tables

| Paper artifact | Command | Output |
|---|---|---|
| Problem & architecture schematics | `python src/schematics.py` | `fig_problem.png`, `fig_architecture.png` |
| Theorem-3 validation (ε vs δ_pred) | `python src/plot_t3.py` | `fig_T3_validation.png`, `t3_results.json` |
| Degradation across topology/scale | `python src/topo_sweep.py` | `fig_topo_curves.png`, `fig_topo_slopes.png`, `topo_results.json` |
| Makespan by topology & frontier & calibration | `python src/extra_figs.py` | `fig_makespan_topo.png`, `fig_tradeoff.png`, `fig_gnn_calibration.png` |
| Predictor operating point | `python src/run_gnn_point.py` | `fig_GNN_operating_point.png` |
| **Scalability to N=100** | `python src/scalability_sweep.py` | `fig_scalability.png`, `fig_scalability_slope.png`, `scalability_results.json` |
| **MAPF baselines (PP/PIBT/CBS)** | `python src/baseline_compare.py` | `fig_baselines.png`, `baseline_results.json` |
| **Realistic error laws** | `python src/error_robustness.py` | `fig_error_types.png`, `error_robustness_results.json` |
| **Predictor benchmark table** | `python src/predictor_bench.py` | `fig_predictor_bench.png`, `predictor_bench_results.json` |
| "Where learning helps" study | `python src/predictor_congestion.py` | `predictor_congestion_results.json` |

Runtimes (single core): most scripts finish in seconds to a couple of minutes;
`scalability_sweep.py` (full N up to 100, four topologies) takes roughly 15–20 minutes
and `baseline_compare.py` a few minutes (CBS dominates and is capped at small N).

## 4. Reproducibility notes

- **Determinism.** Every instance is generated from an explicit integer seed, and
  training/test splits in the predictor experiments use **disjoint seed bases**
  (`base=1` for training, `base=777` for testing), so there is no scenario overlap or
  data leakage.
- **No GPU / no deep-learning framework.** The predictor uses precomputed powers of the
  normalized adjacency (simplified graph convolution, Wu et al. 2019) and a
  `scikit-learn` MLP, so results are reproducible on CPU.
- **Statistics.** Aggregate metrics are reported with 95% confidence intervals over
  paired per-instance differences; instance counts are set inside each script's
  `__main__` block and can be increased for tighter intervals.
- **Honest scope.** The predictor benchmark (`predictor_bench.py`) shows that a geometric
  Manhattan estimate is already near-oracle for the route-length urgency target; the
  learned predictor is an optional, predictor-agnostic drop-in. The paper's guarantees
  hold for any predictor.

## 5. Citation

If you use this code, please cite the paper (and the prior rendezvous-layer paper it
builds on, DOI `10.62411/jcta.17896`). A BibTeX entry will be added on publication.

## 6. License

Released under the MIT License; see `LICENSE`.
