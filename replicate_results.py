"""Fast parallelized script to reproduce every experiment, CSV, and plot in README.md.

Uses multiprocessing across CPU cores at the individual-game level while keeping each
worker's PRNG deterministic (random.seed(SEED) per game), matching train_bot.py and
run_experiment.py bit-for-bit from a clean state.

Usage:
    python replicate_results.py                 # Run everything (base_vs_base + depth 2 + depth 3 + plots)
    python replicate_results.py --only base     # Only regenerate results/base_vs_base.csv
    python replicate_results.py --only depth2   # Only depth-2 runs + plots
    python replicate_results.py --only depth3   # Only depth-3 runs + plots
    python replicate_results.py --workers 8     # Custom worker process count
"""
import argparse
import csv
import multiprocessing as mp
import os
import random
import time
from collections import defaultdict
from datetime import datetime
from pathlib import Path

import chess
import numpy as np

import run_experiment as re
from ml_functions import generation_learning

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"
SEED = 1000
DECAY = 1.0
EXP_PER_GEN = 12
PIECES = [chess.PAWN, chess.KNIGHT, chess.BISHOP, chess.ROOK, chess.QUEEN]
FIELDNAMES = [
    "timestamp", "pawn", "knight", "bishop", "rook", "queen",
    "score", "total_games", "win_rate", "wins", "draws", "losses",
    "depth", "first_seed", "candidate", "baseline",
]

RUN_CONFIGS = {
    "depth_2_small_gen1": dict(csv="depth_2_small_gen1.csv", depth=2, generations=40, first_gen_mult=5),
    "depth_2_big_gen1": dict(csv="depth_2_big_gen1.csv", depth=2, generations=20, first_gen_mult=25),
    "depth_3_small_gen1": dict(csv="depth_3_small_gen1.csv", depth=3, generations=40, first_gen_mult=5),
    "depth_3_big_gen1": dict(csv="depth_3_big_gen1.csv", depth=3, generations=20, first_gen_mult=25),
}

_CAND_MOD = None
_BASE_MOD = None


def _init_worker():
    global _CAND_MOD, _BASE_MOD
    _CAND_MOD = re.load_algorithm("learning_algorithm.py")
    _BASE_MOD = re.load_algorithm("base_algorithm.py")


def _play_one_game(task):
    idx, pv_dict, depth, candidate_is_base, fen, candidate_color = task
    cand_mod = _BASE_MOD if candidate_is_base else _CAND_MOD
    if not candidate_is_base:
        cand_mod.PIECE_VALUES.update(pv_dict)

    result, _ = re.play_game(fen, depth, candidate_color, SEED, True, cand_mod, _BASE_MOD)
    if result in re.WHITE_POINTS:
        s = re.WHITE_POINTS[result] if candidate_color == "white" else 1.0 - re.WHITE_POINTS[result]
    else:
        s = None
    return idx, s


def eval_candidates(pool, candidates, depth: int, candidate_is_base: bool = False):
    """Evaluate a list of piece-value tuples (20 games each) in parallel."""
    pv_dicts = [
        {p: v for p, v in zip(PIECES, pv_tuple)} | {chess.KING: 0}
        for pv_tuple in candidates
    ]
    tasks = [
        (idx, pv_dicts[idx], depth, candidate_is_base, fen, candidate_color)
        for idx in range(len(candidates))
        for _, fen in re.POSITIONS
        for candidate_color in ("white", "black")
    ]
    scores_by_idx = [[] for _ in range(len(candidates))]
    for idx, s in pool.map(_play_one_game, tasks):
        if s is not None:
            scores_by_idx[idx].append(s)

    now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    cand_name = "base_algorithm.py" if candidate_is_base else "learning_algorithm.py"
    rows = []
    for pv_tuple, scores in zip(candidates, scores_by_idx):
        total_games = len(scores)
        cand_score = sum(scores)
        rows.append({
            "timestamp": now,
            "pawn": pv_tuple[0],
            "knight": pv_tuple[1],
            "bishop": pv_tuple[2],
            "rook": pv_tuple[3],
            "queen": pv_tuple[4],
            "score": cand_score,
            "total_games": total_games,
            "win_rate": round(cand_score / total_games, 4) if total_games > 0 else 0.0,
            "wins": scores.count(1.0),
            "draws": scores.count(0.5),
            "losses": scores.count(0.0),
            "depth": depth,
            "first_seed": SEED,
            "candidate": cand_name,
            "baseline": "base_algorithm.py",
        })
    return rows


def blind_sample(rng):
    return tuple(rng.randint(1, 10000) for _ in PIECES)


def guided_sample(new_piece_values, std, rng):
    min_val = 0.0005 * (sum(new_piece_values) / len(new_piece_values))
    vals = []
    for i in range(len(PIECES)):
        spread = std[i] * 1.732 * DECAY
        val = float(new_piece_values[i]) + rng.uniform(-1, 1) * spread
        if val < min_val:
            val = min_val
        vals.append(val)
    return tuple(vals)


def run_base_vs_base(pool, depths=(2, 3, 4, 5)):
    """Generate results/base_vs_base.csv verifying 10/20 self-play parity at each depth."""
    import base_algorithm

    RESULTS.mkdir(exist_ok=True)
    out_csv = RESULTS / "base_vs_base.csv"
    base_pv = tuple(base_algorithm.PIECE_VALUES[p] for p in PIECES)
    rows = []
    for d in depths:
        t0 = time.time()
        r = eval_candidates(pool, [base_pv], depth=d, candidate_is_base=True)[0]
        rows.append(r)
        print(f"[base_vs_base.csv] depth={d} ({time.time()-t0:5.1f}s) | score={r['score']}/{r['total_games']}", flush=True)

    with open(out_csv, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDNAMES, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def run_training(pool, name: str, shared_gen1_rows=None):
    """Run one full training experiment from scratch, optionally reusing identical Gen-1 rows."""
    cfg = RUN_CONFIGS[name]
    out_csv = RESULTS / cfg["csv"]
    depth = cfg["depth"]
    generations = cfg["generations"]
    first_gen_mult = cfg["first_gen_mult"]

    t_start = time.time()
    rng = random.Random(SEED)
    new_piece_values = None
    std = None
    gen1_rows_out = None

    with open(out_csv, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDNAMES, lineterminator="\n")
        writer.writeheader()

    for gen in range(1, generations + 1):
        t_gen = time.time()
        n_exp = EXP_PER_GEN * first_gen_mult if gen == 1 else EXP_PER_GEN

        if gen == 1:
            candidates = [blind_sample(rng) for _ in range(n_exp)]
            if shared_gen1_rows is not None and len(shared_gen1_rows) <= n_exp:
                k = len(shared_gen1_rows)
                assert all(
                    (r["pawn"], r["knight"], r["bishop"], r["rook"], r["queen"]) == c
                    for r, c in zip(shared_gen1_rows, candidates[:k])
                )
                rows = list(shared_gen1_rows) + (eval_candidates(pool, candidates[k:], depth) if k < n_exp else [])
            else:
                rows = eval_candidates(pool, candidates, depth)
            gen1_rows_out = rows
        else:
            candidates = [guided_sample(new_piece_values, std, rng) for _ in range(n_exp)]
            rows = eval_candidates(pool, candidates, depth)

        with open(out_csv, "a", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=FIELDNAMES, lineterminator="\n")
            writer.writerows(rows)

        X = np.array([[r["pawn"], r["knight"], r["bishop"], r["rook"], r["queen"]] for r in rows], dtype=float)
        y = np.array([[r["score"]] for r in rows], dtype=float)
        new_piece_values, _, std = generation_learning(X=X, y=y)

        scores = y[:, 0]
        print(
            f"[{cfg['csv']}] Gen {gen:2d}/{generations} ({n_exp:3d} exp, {time.time()-t_gen:5.1f}s) | "
            f"mean={scores.mean():.2f}, max={scores.max():.1f} | "
            f"learned={[round(float(v), 1) for v in new_piece_values]}",
            flush=True,
        )

    print(f"[{cfg['csv']}] Finished in {time.time()-t_start:.1f}s")
    return gen1_rows_out, new_piece_values


def run_cross_depth(pool, learned_by_name):
    """Evaluate final learned values from each run at both depth 2 and depth 3."""
    print("\n=== Cross-Depth Generalization ===")
    tests = [
        ("depth_2_big_gen1   @ depth 3", learned_by_name["depth_2_big_gen1"], 3),
        ("depth_2_small_gen1 @ depth 3", learned_by_name["depth_2_small_gen1"], 3),
        ("depth_3_small_gen1 @ depth 2", learned_by_name["depth_3_small_gen1"], 2),
        ("depth_3_big_gen1   @ depth 2", learned_by_name["depth_3_big_gen1"], 2),
    ]
    for label, pv, d in tests:
        if pv is None:
            continue
        r = eval_candidates(pool, [tuple(float(x) for x in pv)], depth=d)[0]
        print(f"  {label}: {r['score']}/20 (W={r['wins']}, D={r['draws']}, L={r['losses']})")


def main():
    parser = argparse.ArgumentParser(description="Replicate all README experiments and plots in parallel.")
    parser.add_argument(
        "--only",
        choices=["all", "base", "depth2", "depth3"],
        default="all",
        help="Subset of experiments to run (default: all).",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=os.cpu_count() or 4,
        help="Number of worker processes (default: all CPU cores).",
    )
    parser.add_argument("--no-plots", action="store_true", help="Skip regenerating plots after runs.")
    args = parser.parse_args()

    RESULTS.mkdir(exist_ok=True)
    learned_by_name = defaultdict(lambda: None)

    with mp.Pool(processes=args.workers, initializer=_init_worker) as pool:
        if args.only in ("all", "base"):
            run_base_vs_base(pool, depths=(2, 3, 4, 5))

        if args.only in ("all", "depth2"):
            g1_d2, learned_by_name["depth_2_small_gen1"] = run_training(pool, "depth_2_small_gen1")
            _, learned_by_name["depth_2_big_gen1"] = run_training(pool, "depth_2_big_gen1", shared_gen1_rows=g1_d2)

        if args.only in ("all", "depth3"):
            g1_d3, learned_by_name["depth_3_small_gen1"] = run_training(pool, "depth_3_small_gen1")
            _, learned_by_name["depth_3_big_gen1"] = run_training(pool, "depth_3_big_gen1", shared_gen1_rows=g1_d3)

        if args.only == "all":
            run_cross_depth(pool, learned_by_name)

    if not args.no_plots and args.only in ("all", "depth2", "depth3"):
        import plot_convergence
        plot_convergence.main()


if __name__ == "__main__":
    main()
