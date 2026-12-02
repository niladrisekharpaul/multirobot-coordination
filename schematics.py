import os
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Circle, Rectangle
HERE = os.path.dirname(os.path.abspath(__file__))

# ---------------------------------------------------------------- architecture schematic
def architecture():
    fig, ax = plt.subplots(figsize=(11.0, 5.4))
    ax.set_xlim(0, 20); ax.set_ylim(0, 10); ax.axis("off")
    def box(x, y, w, h, text, fc, fs=11):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.12,rounding_size=0.18",
                                    fc=fc, ec="#333", lw=1.4))
        ax.text(x + w/2, y + h/2, text, ha="center", va="center", fontsize=fs)
    def arrow(p, q, c="#333"):
        ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=16, lw=1.6, color=c))
    # title, clear above all boxes
    ax.text(10, 9.55, "Learning-augmented coordination layer",
            ha="center", va="center", fontsize=14, weight="bold")
    # predictor (vertically centred between the two learned boxes)
    box(0.4, 5.45, 4.2, 2.3, "Learned predictor\n(temporal graph\nconvolution)", "#e6f0fb")
    # branch to both learned boxes
    arrow((4.6, 6.6), (6.3, 7.75))
    arrow((4.6, 6.6), (6.3, 5.45))
    ax.text(5.5, 6.6, "arrival\nestimates $\\hat a_i$", ha="center", va="center",
            fontsize=9.5, style="italic",
            bbox=dict(boxstyle="round,pad=0.12", fc="white", ec="none"))
    # ordering and slack
    box(6.4, 7.05, 5.2, 1.5, "Urgency ordering\n(token priority)", "#eaf7ee")
    box(6.4, 4.65, 5.2, 1.5, "Adaptive slack $\\beta(\\hat u)$", "#eaf7ee")
    # guard
    box(12.4, 5.35, 3.3, 2.0, "Guard:\nclip to\n$[\\beta_{min},\\beta_{safe}]$", "#fdeeee")
    arrow((11.6, 7.8), (12.4, 6.8))
    arrow((11.6, 5.4), (12.4, 6.0))
    # base coordinator
    box(16.3, 5.15, 3.4, 2.4, "Base coordinator\n(grant / defer\n+ rendezvous)", "#f3eefb")
    arrow((15.7, 6.35), (16.3, 6.35))
    # graceful degradation note, between the pipeline and the band
    ax.text(10, 3.95, "graceful degradation:  $\\epsilon = O(L\\,\\delta_{pred})$",
            ha="center", va="center", fontsize=11, style="italic", color="#444")
    # guarantees band (short, hugging a single line of text)
    box(1.2, 1.55, 17.6, 1.5,
        "Certified under the guard:    handoff-failure $\\leq 2e^{-\\beta_{safe}^2/2\\eta_{max}^2}$       "
        "termination $\\leq \\Phi/\\Delta + N T_0$       load $\\leq \\kappa(v,\\delta)$", "#f7f7f2", fs=10.5)
    fig.savefig(os.path.join(HERE, "fig_architecture.png"), dpi=300, bbox_inches="tight", facecolor="white")
    print("saved fig_architecture.png")

# ---------------------------------------------------------------- problem schematic
def problem():
    fig, ax = plt.subplots(figsize=(6.6, 6.2))
    R, C = 6, 6
    obst = {(1,3),(2,1),(3,4),(4,2)}
    for r in range(R):
        for c in range(C):
            if (r,c) in obst:
                ax.add_patch(Rectangle((c, r), 1, 1, fc="#cfcfcf", ec="white"))
            else:
                ax.add_patch(Rectangle((c, r), 1, 1, fc="#fafafa", ec="#e4e4e4"))
    def cell(rc): return (rc[1]+0.5, rc[0]+0.5)
    # routes (list of cells)
    routes = {
        "R1": ([(0,0),(0,1),(0,2),(1,2),(2,2),(2,3)], "#2b6cb0"),
        "R2": ([(5,0),(4,0),(3,0),(3,1),(2,2),(2,3)], "#2f855a"),   # meets R1 -> handoff at (2,3)
        "R3": ([(5,5),(5,4),(4,4),(4,3),(3,3),(2,3)], "#c53030"),   # congestion at (2,3)
    }
    for name,(rt,col) in routes.items():
        xs=[cell(p)[0] for p in rt]; ys=[cell(p)[1] for p in rt]
        ax.plot(xs, ys, "-", color=col, lw=2.4, alpha=0.8)
        ax.add_patch(Circle(cell(rt[0]), 0.22, fc=col, ec="white", lw=1.5, zorder=5))
        ax.text(cell(rt[0])[0], cell(rt[0])[1], name[1], color="white", ha="center", va="center",
                fontsize=10, zorder=6, weight="bold")
    # contested node
    cx, cy = cell((2,3))
    ax.add_patch(Circle((cx, cy), 0.34, fc="none", ec="#d69e2e", lw=3, zorder=7))
    ax.text(cx+0.55, cy+0.15, "contested\n& handoff\nnode", fontsize=9, color="#9c6b06", va="center")
    ax.set_xlim(0, C); ax.set_ylim(0, R); ax.set_aspect("equal"); ax.axis("off")
    ax.invert_yaxis()
    ax.set_title("Shared subgoals: congestion and a timed handoff\n"
                 "three robots contend for one node where R1 and R2 must meet", fontsize=11)
    fig.savefig(os.path.join(HERE, "fig_problem.png"), dpi=300, bbox_inches="tight", facecolor="white")
    print("saved fig_problem.png")

if __name__ == "__main__":
    architecture(); problem()
