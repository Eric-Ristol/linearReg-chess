"""Plots for the final results.

  results/convergence.png              depth_2_big_gen1 & depth_2_small_gen1 piece values
  results/comparison.png               depth_2_small_gen1 vs depth_2_big_gen1
  results/convergence_depth_3.png      depth_3_big_gen1 & depth_3_small_gen1 piece values
  results/convergence_depth_3_small.png  depth_3_small_gen1 piece values (README hero plot)
  results/comparison_depth_3.png       depth_3_small_gen1 vs depth_3_big_gen1

Every point is recomputed from the CSVs with the same learning step train_bot.py uses
(ml_functions.generation_learning), so nothing is hardcoded except the run settings below.

Usage:
    python plot_convergence.py
"""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from ml_functions import generation_learning

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"
PIECES = ["pawn", "knight", "bishop", "rook", "queen"]
COLORS = {"pawn": "#7f7f7f", "knight": "#1f77b4", "bishop": "#2ca02c", "rook": "#ff7f0e", "queen": "#d62728"}
BASE_VALUES = {"pawn": 100, "knight": 320, "bishop": 330, "rook": 500, "queen": 900}  # base_algorithm.py (mean 430)

# train_bot.py settings of each run. The CSVs have no generation column, so these were
# recovered by replaying random.Random(SEED) against the logged piece values: every guided
# row equals center + uniform(-1, 1) * std * 1.732 * DECAY exactly for these values.
RUNS = {
    "depth_2_small_gen1": dict(csv="depth_2_small_gen1.csv", gen1=60, per_gen=12, decay=1.0, depth=2, color="#1f77b4"),
    "depth_2_big_gen1": dict(csv="depth_2_big_gen1.csv", gen1=300, per_gen=12, decay=1.0, depth=2, color="#d62728"),
    "depth_3_small_gen1": dict(csv="depth_3_small_gen1.csv", gen1=60, per_gen=12, decay=1.0, depth=3, color="#1f77b4"),
    "depth_3_big_gen1": dict(csv="depth_3_big_gen1.csv", gen1=300, per_gen=12, decay=1.0, depth=3, color="#d62728"),
}


def is_blind(row: np.ndarray) -> bool:
    """Gen-1 rows are random integers in [1, 10000]; guided rows are floats."""
    return bool(np.all(row >= 1) and np.allclose(row, np.round(row)))


def load_run(name: str) -> dict:
    """Split a run into generations and apply the learning step to each one."""
    cfg = RUNS[name]
    df = pd.read_csv(RESULTS / cfg["csv"])
    X = df[PIECES].to_numpy(float)
    y = df[["score"]].to_numpy(float)

    bounds = [(0, cfg["gen1"])]
    start = cfg["gen1"]
    while start + cfg["per_gen"] <= len(df):
        end = start + cfg["per_gen"]
        if any(is_blind(r) for r in X[start:end]):  # a new training run was appended -> stop
            break
        bounds.append((start, end))
        start = end
    # Rows after the last complete generation (interrupted generation / later test runs) are ignored.

    learned, tried_mean, tried_std, scores = [], [], [], []
    for a, b in bounds:
        Xn = X[a:b] / X[a:b].mean(axis=1, keepdims=True) * 430  # same row normalization as training
        new_values, _, _ = generation_learning(X=X[a:b], y=y[a:b])
        learned.append(new_values)
        tried_mean.append(Xn.mean(axis=0))
        tried_std.append(Xn.std(axis=0))
        scores.append(y[a:b, 0])

    return dict(
        name=name, cfg=cfg, X=X, y=y, bounds=bounds, ignored_rows=len(df) - bounds[-1][1],
        learned=np.array(learned), tried_mean=np.array(tried_mean), tried_std=np.array(tried_std),
        scores=scores, gens=np.arange(1, len(bounds) + 1),
    )


def parity_score(depth: int = 2) -> float:
    """Score of base_algorithm.py against itself (the 'no improvement' line)."""
    df = pd.read_csv(RESULTS / "base_vs_base.csv")
    return float(df.loc[df["depth"] == depth, "score"].iloc[0])


def run_label(run: dict) -> str:
    c = run["cfg"]
    n = run["bounds"][-1][1]
    return f"{run['name']}  (gen 1 = {c['gen1']}, {c['per_gen']}/gen, DECAY = {c['decay']}, {n} experiments)"


def _draw_piece_values(ax, run: dict, show_ylabel: bool = True) -> None:
    """Draw learned piece values per generation onto an existing Axes."""
    g = run["gens"]
    for i, p in enumerate(PIECES):
        c = COLORS[p]
        lo = np.maximum(run["tried_mean"][:, i] - run["tried_std"][:, i], 0)
        hi = run["tried_mean"][:, i] + run["tried_std"][:, i]
        ax.fill_between(g, lo, hi, color=c, alpha=0.12, linewidth=0)
        ax.plot(g, run["learned"][:, i], marker="o", markersize=3.5, linewidth=2, color=c,
                label=f"{p.capitalize()}  final {run['learned'][-1, i]:.0f}  (base {BASE_VALUES[p]})")
        ax.axhline(BASE_VALUES[p], color=c, linestyle=":", linewidth=1, alpha=0.6)

    ax.set_title(run_label(run), fontsize=10.5, fontweight="bold")
    ax.set_xlabel("Generation")
    if show_ylabel:
        ax.set_ylabel("Piece value (rows normalized to mean = 430)")
    ax.set_xlim(1, g[-1])
    ax.set_ylim(bottom=0)
    ax.grid(True, linestyle=":", alpha=0.6)
    ax.plot([], [], color="#777", linestyle=":", label="Dotted: base_algorithm.py")
    ax.fill_between([], [], [], color="#777", alpha=0.2, label="Band: ±1σ tried")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.11), ncol=3, fontsize=8, frameon=False)


def plot_piece_values(run: dict, out: Path) -> None:
    """Learned piece values per generation; the band is the spread of the values tried in that generation."""
    fig, ax = plt.subplots(figsize=(11, 6.8), dpi=200)
    _draw_piece_values(ax, run)
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)


def plot_piece_values_pair(left: dict, right: dict, out: Path) -> None:
    """Plot two runs' learned piece values side by side in a single figure."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6.6), dpi=200)
    _draw_piece_values(ax1, left, show_ylabel=True)
    _draw_piece_values(ax2, right, show_ylabel=False)
    y_max = max(ax1.get_ylim()[1], ax2.get_ylim()[1])
    ax1.set_ylim(0, y_max)
    ax2.set_ylim(0, y_max)
    ax2.tick_params(labelleft=False)
    fig.suptitle("Learned piece values per generation", fontsize=13, fontweight="bold", y=0.98)
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(out)
    plt.close(fig)


def gen1_size_curve(X: np.ndarray, y: np.ndarray, sizes, n_boot: int = 60, seed: int = 0):
    """Gen-1 learned values when gen 1 has N experiments, plus bootstrap noise of that estimate."""
    rng = np.random.default_rng(seed)
    prefix, boot_std = [], []
    for n in sizes:
        prefix.append(generation_learning(X=X[:n], y=y[:n])[0])
        boots = [generation_learning(X=X[idx], y=y[idx])[0]
                 for idx in (rng.choice(len(X), n, replace=True) for _ in range(n_boot))]
        boot_std.append(np.std(boots, axis=0))
    return np.array(prefix), np.array(boot_std)


def plot_comparison(small: dict, big: dict, out: Path) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6.2), dpi=200)

    # (a) Mean match score per generation
    for run in (small, big):
        c = run["cfg"]["color"]
        mean = np.array([s.mean() for s in run["scores"]])
        std = np.array([s.std() for s in run["scores"]])
        ax1.plot(run["gens"], mean, marker="o", markersize=3.5, linewidth=2, color=c, label=run_label(run))
        ax1.fill_between(run["gens"], mean - std, mean + std, color=c, alpha=0.12, linewidth=0)
        ax1.annotate(f"{mean[-1]:.1f}", (run["gens"][-1], mean[-1]), textcoords="offset points",
                     xytext=(4, 4), color=c, fontweight="bold")
    depth = small["cfg"]["depth"]
    parity = parity_score(depth)
    ax1.axhline(parity, color="#444", linestyle="--", linewidth=1.3,
                label=f"base vs base = {parity:g}/20 (base_vs_base.csv)")
    ax1.set_title("(a) Mean score vs base_algorithm.py per generation (±1σ)", fontweight="bold")
    ax1.set_xlabel("Generation")
    ax1.set_ylabel(f"Score out of 20 games (depth {depth})")
    ax1.set_ylim(0, 20)
    ax1.grid(True, linestyle=":", alpha=0.6)
    ax1.legend(loc="lower right", fontsize=8.5, framealpha=0.9)

    # (b) Effect of the gen-1 size alone. Both runs share SEED=1000, so their first Gen-1 blind
    # experiments are identical and the larger run extends them.
    g1_small, g1_big = small["cfg"]["gen1"], big["cfg"]["gen1"]
    step = small["cfg"]["per_gen"]
    assert np.allclose(small["X"][:g1_small], big["X"][:g1_small]), "runs do not share the gen-1 experiments"
    sizes = np.arange(step, g1_big + 1, step)
    prefix, noise = gen1_size_curve(big["X"][:g1_big], big["y"][:g1_big], sizes)
    for i, p in enumerate(PIECES):
        c = COLORS[p]
        ax2.plot(sizes, prefix[:, i], color=c, linewidth=2, label=p.capitalize())
        ax2.fill_between(sizes, prefix[:, i] - noise[:, i], prefix[:, i] + noise[:, i], color=c, alpha=0.12, linewidth=0)
    for n, run in ((g1_small, small), (g1_big, big)):
        ax2.axvline(n, color=run["cfg"]["color"], linestyle="--", linewidth=1.3)
        k = int(np.argmin(np.abs(sizes - n)))
        ax2.text(n, 0.02, f" {run['name']}: gen 1 = {n} \n noise ±{noise[k].mean():.0f} ",
                 transform=ax2.get_xaxis_transform(), color=run["cfg"]["color"], fontsize=8.5,
                 va="bottom", ha="left" if n < g1_big else "right")
    ax2.set_title("(b) Gen-1 learned values vs number of gen-1 experiments", fontweight="bold")
    ax2.set_xlabel("Experiments in generation 1  (EXP_PER_GEN × FIRST_GEN_MULT)")
    ax2.set_ylabel("Learned value after gen 1 (band = ±1σ bootstrap noise)")
    ax2.set_ylim(bottom=0)
    ax2.grid(True, linestyle=":", alpha=0.6)
    ax2.legend(loc="upper left", fontsize=8.5, ncol=5, framealpha=0.9)

    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)

    print(f"Gen-1 noise (mean bootstrap σ over pieces): N={g1_small}: ±{noise[sizes == g1_small].mean():.1f}, "
          f"N={g1_big}: ±{noise[sizes == g1_big].mean():.1f}")


def summarize(run: dict) -> None:
    last = run["learned"][-1]
    final_scores = run["scores"][-1]
    print(f"\n{run_label(run)}")
    print(f"  generations: {len(run['gens'])}, ignored trailing rows: {run['ignored_rows']}")
    print("  final learned values: " + ", ".join(f"{p}={v:.1f}" for p, v in zip(PIECES, last)))
    first_conv = next((int(g) for g, s in zip(run["gens"], run["scores"]) if np.ptp(s) == 0), None)
    print(f"  last gen score: mean {final_scores.mean():.2f}, max {final_scores.max():.1f}; "
          f"all candidates identical score from gen {first_conv}")


def main():
    plt.style.use("default")
    d2_small, d2_big = load_run("depth_2_small_gen1"), load_run("depth_2_big_gen1")
    for run in (d2_small, d2_big):
        summarize(run)
    plot_piece_values_pair(d2_big, d2_small, RESULTS / "convergence.png")
    plot_comparison(d2_small, d2_big, RESULTS / "comparison.png")

    d3_small, d3_big = load_run("depth_3_small_gen1"), load_run("depth_3_big_gen1")
    for run in (d3_small, d3_big):
        summarize(run)
    plot_piece_values_pair(d3_big, d3_small, RESULTS / "convergence_depth_3.png")
    plot_piece_values(d3_small, RESULTS / "convergence_depth_3_small.png")
    plot_comparison(d3_small, d3_big, RESULTS / "comparison_depth_3.png")

    print("\nSaved all depth-2 and depth-3 plots to results/")


if __name__ == "__main__":
    main()
