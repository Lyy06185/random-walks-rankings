# Who Ends Up on Top? Random walks and network rankings

Code and results for the Group 30 project (Direction 3: random walks and network rankings).
Every number and figure in the report comes from the four scripts below.

## Run it

```bash
pip install -r requirements.txt
python3 experiments.py   # about 10 seconds
python3 extensions.py    # about 2 minutes (mostly the simulations)
python3 variance.py      # about 20 seconds
python3 figures.py       # about 10 seconds
```

Tested with Python 3.13, NumPy, NetworkX and Matplotlib. Simulations use fixed random seeds, so results are reproducible.

## What each script does

| Script | What it computes | Output |
| --- | --- | --- |
| `experiments.py` | Defines the six networks. For 8 values of α: the stationary vector π (exact linear solve), eigenvalues of G, steps to settle, and all 152 single-link edits (1,216 edited networks). Checks π against NetworkX `pagerank`. Also tests Theorem 3 (closed group) on the Bridge network. | `results/settling.csv`, `sensitivity.csv`, `all_edits.csv`, `checks.csv`, `summary.json` |
| `extensions.py` | Tests the bound ‖π̃ − π‖₁ ≤ 2απᵢ/(1 − α) (Theorem 2) on every edit, counts swapped pairs, repeats the top-node count on α = 0.50, 0.51, …, 0.99, checks the Crossover closed form, and runs a first simulation check (every start node × 3 seeds, 200,000 steps, α = 0.85). These runs reuse the same three seeds for every start node, so they are not independent; `variance.py` replaces them. | `results/bound_and_swaps.csv`, `fine_grid_topflips.csv`, `simulations.csv`, `extensions_summary.json` |
| `variance.py` | Explains why Bridge and Crossover have larger simulation errors: predicts the expected L1 error of a 200,000-step walk from the fundamental matrix Z = (I − G + 1π)⁻¹, and checks it with 300 independent walks per network (α = 0.85, seed 2026). | `results/variance.csv` |
| `figures.py` | Draws Figures 1–4 of the report from the results files. | `figures/*.png` |

## Conventions

- `P[i, j] = 1 / outdegree(i)` if i → j (row-stochastic). A node with no outgoing link jumps uniformly.
- `G = α P + (1 − α)/n · 11ᵀ`, where α is the probability of following a link.
- π solves `π (I − α P) = (1 − α)/n · 1ᵀ`.
- Edits are between distinct nodes i ≠ j: add i → j if it is missing, remove it if it is present.
- The top set is every node within 1e-9 of the maximum score, so ties count.

## Key results to check

| Claim in the report | Where to find it |
| --- | --- |
| \|λ₂(G)\| / α is constant for each network (Theorem 1) | `results/settling.csv`, column `lambda2` |
| Bound of Theorem 2 holds for all 1,216 edits; at most 57% of it is used | `results/extensions_summary.json` |
| Crossover leader switches at α ≈ 0.82655 | `results/extensions_summary.json` → `crossover.crossing_alpha` |
| Scores of a closed group are unchanged unless an edit creates a dangling node (Theorem 3) | `results/summary.json` → `one_way_door` |
| Simulation errors and their explanation (Section 4, Table 3) | `results/variance.csv` |
