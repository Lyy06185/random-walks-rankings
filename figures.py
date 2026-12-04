"""Figures 1-4 of the report. Run after experiments.py and extensions.py:  python3 figures.py"""
import csv, os, sys
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, Circle
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from experiments import NETWORKS, transition, stationary
from extensions import crossover_closed_form

SER = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300"]
MARK = ["o", "s", "^", "D", "v", "P"]
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e4e3df"
NETS = ["Example", "Cycle", "Star", "Bridge", "Dangling", "Crossover"]
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8, "axes.edgecolor": GRID, "axes.labelcolor": INK2,
    "xtick.color": INK2, "ytick.color": INK2, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
    "axes.spines.top": False, "axes.spines.right": False})
os.makedirs("figures", exist_ok=True)
R = "results/"
def load(f): return list(csv.DictReader(open(R + f)))
XL = "damping parameter α (probability of following a link)"

# ---------- Figure 1: the six networks ----------
POS = {
 "Example": {"A": (0, 1), "B": (-0.9, 0.2), "C": (0.9, 0.2), "D": (1.9, -0.6), "E": (2.9, -0.6)},
 "Cycle": {str(k + 1): (np.cos(np.pi / 2 - 2 * np.pi * k / 5), np.sin(np.pi / 2 - 2 * np.pi * k / 5)) for k in range(5)},
 "Star": {"H": (0, 0), "1": (-1, 0.8), "2": (1, 0.8), "3": (1, -0.8), "4": (-1, -0.8)},
 "Bridge": {"1": (-2, 0.7), "2": (-2, -0.7), "3": (-0.8, 0), "4": (0.8, 0), "5": (2, 0.7), "6": (2, -0.7)},
 "Dangling": {"A": (0, 1), "B": (-0.9, 0.2), "C": (0.9, 0.2), "D": (1.9, -0.6), "E": (2.9, -0.6)},
 "Crossover": {"X": (0, 0), "1": (0, 1.1), "2": (-1.1, 0), "3": (0, -1.1), "4": (1.1, 0), "Y": (1.3, 1.6), "Z": (2.6, 1.6)},
}
SUB = {"Example": "{D, E} can leave but never return", "Cycle": "the plain walk repeats every 5 steps",
       "Star": "hub alternates with leaves", "Bridge": "two loops, one one-way link",
       "Dangling": "E has no outgoing link", "Crossover": "hub X vs. trapping loop Y↔Z"}
fig, axs = plt.subplots(2, 3, figsize=(7.0, 4.4))
for ax, net in zip(axs.flat, NETS):
    nodes, edges = NETWORKS[net]; pos = POS[net]; es = set(edges)
    for (a, b) in edges:
        rad = 0.25 if (b, a) in es else 0.0
        ax.add_patch(FancyArrowPatch(pos[a], pos[b], arrowstyle="-|>", mutation_scale=8, lw=0.9, color=INK2,
                     connectionstyle=f"arc3,rad={rad}", shrinkA=8, shrinkB=8))
    for v in nodes:
        ax.plot(*pos[v], "o", ms=14, mfc="#e8f0fb", mec=SER[0], mew=1, zorder=3)
        ax.text(*pos[v], v, ha="center", va="center", fontsize=8, fontweight="bold", color=INK, zorder=4)
    xs = [p[0] for p in pos.values()]; ys = [p[1] for p in pos.values()]
    cx, cy = (min(xs) + max(xs)) / 2, (min(ys) + max(ys)) / 2; half = 2.45
    ax.set_xlim(cx - half, cx + half); ax.set_ylim(cy - 1.75, cy + 1.75)
    ax.set_aspect("equal"); ax.axis("off")
    ax.set_title(f"{net}\n", fontsize=9, fontweight="bold", color=INK, pad=0)
    ax.text(0.5, 1.0, SUB[net], transform=ax.transAxes, ha="center", va="bottom", fontsize=7, color=INK2)
plt.tight_layout(h_pad=1.2); plt.savefig("figures/fig1_networks.png", dpi=250); plt.close()

# ---------- Figure 2: steps to settle ----------
settle = load("settling.csv")
def ser(rows, net, col):
    r = [x for x in rows if x["network"] == net and x[col] not in ("", "None")]
    return [float(x["alpha"]) for x in r], [float(x[col]) for x in r]
fig, ax = plt.subplots(figsize=(5.2, 2.6))
for i, (net, lab) in enumerate([("Cycle", "Cycle, Star, Bridge, Crossover\n(|λ₂(P)| = 1; nearly equal)"),
                                ("Example", "Example (|λ₂(P)| = 0.707)"), ("Dangling", "Dangling (|λ₂(P)| = 0.469)")]):
    x, y = ser(settle, net, "steps")
    ax.plot(x, y, color=SER[i], lw=1.6, marker=MARK[i], ms=3.5, mec="white", mew=0.6)
    ax.annotate(lab, (x[-1], y[-1]), xytext=(5, 0), textcoords="offset points", fontsize=7.5, va="center", color=INK, annotation_clip=False)
ax.set_yscale("log"); ax.set_xlim(0.48, 1.0); ax.set_xlabel(XL); ax.set_ylabel("steps until error < 10⁻⁶")
plt.tight_layout(); plt.subplots_adjust(right=0.62); plt.savefig("figures/fig2_settling.png", dpi=250); plt.close()

# ---------- Figure 3: sensitivity (a) mean change, (b) measured / bound ----------
sens = load("sensitivity.csv"); bnd = load("bound_and_swaps.csv")
fig, (a, b) = plt.subplots(1, 2, figsize=(7.0, 2.6))
offA = {"Crossover": 0, "Bridge": 0, "Example": 0, "Cycle": 5, "Dangling": -5, "Star": 0}
offB = {"Crossover": 4, "Bridge": 0, "Example": -4, "Cycle": 4, "Dangling": -4, "Star": 0}
alphas = sorted({float(r["alpha"]) for r in bnd})
for i, n in enumerate(NETS):
    x, y = ser(sens, n, "mean_l1")
    a.plot(x, y, color=SER[i], lw=1.6, marker=MARK[i], ms=3.5, mec="white", mew=0.6)
    a.annotate(n, (x[-1], y[-1]), xytext=(4, offA[n]), textcoords="offset points", fontsize=7.5, va="center", annotation_clip=False)
    yb = [np.mean([float(r["ratio"]) for r in bnd if r["network"] == n and float(r["alpha"]) == al]) for al in alphas]
    b.plot(alphas, yb, color=SER[i], lw=1.6, marker=MARK[i], ms=3.5, mec="white", mew=0.6)
a.set_title("(a) Average change in π per link edit", loc="left", fontsize=8.5, fontweight="bold", color=INK)
a.set_ylabel("mean ‖π_new − π_old‖₁"); a.set_ylim(0, 0.56)
b.set_title("(b) Measured change ÷ our bound", loc="left", fontsize=8.5, fontweight="bold", color=INK)
b.set_ylabel("fraction of the bound used"); b.set_ylim(0, 0.42)
for ax in (a, b): ax.set_xlabel(XL, fontsize=7.5); ax.set_xlim(0.48, 1.0)
plt.tight_layout(w_pad=4.5); fig.subplots_adjust(right=0.9); plt.savefig("figures/fig3_sensitivity.png", dpi=250); plt.close()

# ---------- Figure 4: (a) top-node flips on the fine grid, (b) crossover closed form ----------
fine = load("fine_grid_topflips.csv")
fig, (a, b) = plt.subplots(1, 2, figsize=(7.0, 2.6))
offF = {"Example": 0, "Star": 0, "Bridge": -6, "Dangling": 6, "Crossover": 0}
for i, n in enumerate(NETS):
    if n == "Cycle": continue
    r = [x for x in fine if x["network"] == n]
    x = [float(z["alpha"]) for z in r]; y = [100 * int(z["flips"]) / int(z["n_edits"]) for z in r]
    a.plot(x, y, color=SER[i], lw=1.6)
    a.annotate(n, (x[-1], y[-1]), xytext=(4, offF[n]), textcoords="offset points", fontsize=7.5, va="center", annotation_clip=False)
a.axvline(0.82655, color=INK2, lw=0.8, ls="--")
a.set_title("(a) Edits that change the top node", loc="left", fontsize=8.5, fontweight="bold", color=INK)
a.set_ylabel("% of single-link edits"); a.set_ylim(-3, 62)
al = np.linspace(0.3, 0.99, 200); px, py = zip(*[crossover_closed_form(t)[:2] for t in al])
b.plot(al, px, color=SER[0], lw=1.8); b.plot(al, py, color=SER[1], lw=1.8)
b.annotate("π_X (hub)", (al[60], px[60]), xytext=(0, 8), textcoords="offset points", fontsize=7.5, color=INK)
b.annotate("π_Y (loop)", (al[-1], py[-1]), xytext=(4, 0), textcoords="offset points", fontsize=7.5, color=INK, va="center", annotation_clip=False)
b.axvline(0.82655, color=INK2, lw=0.8, ls="--")
b.annotate("equal at\nα ≈ 0.8266", (0.82655, 0.08), xytext=(-4, 0), textcoords="offset points", ha="right", fontsize=7, color=INK2)
b.set_title("(b) Crossover network: closed form", loc="left", fontsize=8.5, fontweight="bold", color=INK)
b.set_ylabel("stationary score"); b.set_xlim(0.3, 1.0); b.set_ylim(0, 0.52)
a.set_xlim(0.48, 1.0)
for ax in (a, b): ax.set_xlabel(XL, fontsize=7.5)
plt.tight_layout(w_pad=4.5); fig.subplots_adjust(right=0.9); plt.savefig("figures/fig4_topnode.png", dpi=250); plt.close()
print(sorted(os.listdir("figures")))
