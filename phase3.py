"""
phase3.py - Phase 3 (Mandatory - 50 Points): Local Search & Simulated Annealing
===============================================================================
Objective:
    Take a feasible initial tour (e.g., from Phase 2) and minimize total tour distance
    using neighborhood operators (2-Opt, Swap, Relocate) and Simulated Annealing
    while strictly preserving time-window feasibility at every accepted move.

Acceptance Criteria:
    - Zero degradation in Failure Rate compared to Phase 2.
    - At least 10% - 15% reduction in average tour length compared to Phase 2 initial tours.
    - Average Gap to LKH3 reduced below 10%.
"""

import time
import math
import random
import argparse
from typing import List, Tuple
from utils import (
    TSPTWInstance,
    load_dataset,
    is_feasible,
    compute_tour_cost,
    evaluate_solver_on_dataset,
    DEFAULT_TIME_LIMIT,
)
from phase2 import solve_csp_backtracking


# =============================================================================
# Neighborhood Operators (Must keep depot 0 fixed at tour[0] and tour[-1])
# =============================================================================

def apply_relocate(tour: List[int], i: int, j: int) -> List[int]:
    """
    Relocate (Or-Opt-1) Move:
    Removes customer at index `i` (1 <= i <= n) and inserts it at index `j` (1 <= j <= n).
    """
    # =========================================================================
    # TODO [Phase 3 - Part A1]: Implement Relocate move returning a new tour list.
    # =========================================================================
    raise NotImplementedError("TODO [Phase 3]: Implement apply_relocate in phase3.py")


def apply_swap(tour: List[int], i: int, j: int) -> List[int]:
    """
    Swap Move:
    Exchanges the customers at positions `i` and `j` (1 <= i < j <= n).
    """
    # =========================================================================
    # TODO [Phase 3 - Part A2]: Implement Swap move returning a new tour list.
    # =========================================================================
    raise NotImplementedError("TODO [Phase 3]: Implement apply_swap in phase3.py")


def apply_2opt(tour: List[int], i: int, j: int) -> List[int]:
    """
    2-Opt Move:
    Reverses the sub-segment tour[i : j + 1] (1 <= i < j <= n).
    Note: In TSPTW, reversing long segments often violates time windows; in your
    neighbor generator, consider restricting (j - i) to small windows (e.g., <= 5)
    for higher feasibility acceptance rates!
    """
    # =========================================================================
    # TODO [Phase 3 - Part A3]: Implement 2-Opt segment reversal returning a new tour list.
    # =========================================================================
    raise NotImplementedError("TODO [Phase 3]: Implement apply_2opt in phase3.py")


def generate_random_neighbor(tour: List[int], rng: random.Random) -> List[int]:
    """
    Randomly samples a neighbor tour using one of {Relocate, Swap, 2-Opt}.
    """
    # =========================================================================
    # TODO [Phase 3 - Part A4]: Sample operator and valid indices (1 .. len(tour)-2)
    # and return the candidate neighbor tour.
    # =========================================================================
    raise NotImplementedError("TODO [Phase 3]: Implement generate_random_neighbor in phase3.py")


# =============================================================================
# Metaheuristic Search Engines: Hill Climbing & Simulated Annealing
# =============================================================================

def hill_climbing(
    instance: TSPTWInstance,
    initial_tour: List[int],
    time_limit: float,
    rng: random.Random,
    track_history: bool = False,
) -> Tuple[List[int], List[Tuple[float, float]]]:
    """
    First-Improvement / Stochastic Hill Climbing:
    Repeatedly samples neighbors and accepts moves ONLY if:
      1. `is_feasible(instance, candidate)` is True, AND
      2. `new_cost < current_cost`.

    Returns:
        (best_tour, history) where history is a list of (elapsed_time, best_cost) tuples.
    """
    # =========================================================================
    # TODO [Phase 3 - Part B]: Implement Hill Climbing within `time_limit`.
    # Hint: Track CPU time using `start_time = time.process_time()` and stop
    #       when `time.process_time() - start_time >= time_limit`.
    # =========================================================================
    raise NotImplementedError("TODO [Phase 3]: Implement hill_climbing in phase3.py")


def simulated_annealing(
    instance: TSPTWInstance,
    initial_tour: List[int],
    time_limit: float,
    rng: random.Random,
    t_init: float = 50.0,
    alpha: float = 0.995,
    t_min: float = 0.01,
    track_history: bool = False,
) -> Tuple[List[int], List[Tuple[float, float]]]:
    """
    Simulated Annealing (SA) with Metropolis Acceptance Criterion:
      1. Generate a candidate neighbor tour.
      2. Verify feasibility via `is_feasible(instance, candidate)`. If infeasible, reject immediately.
      3. Let delta = new_cost - current_cost.
         - If delta < 0: accept unconditionally.
         - If delta >= 0: accept with probability P = exp(-delta / T).
      4. Update best_tour whenever current_cost < best_cost.
      5. Cool temperature T = max(t_min, T * alpha) periodically until `time_limit` expires.

    Returns:
        (best_tour, history) where history is a list of (elapsed_time, best_cost) tuples.
    """
    # =========================================================================
    # TODO [Phase 3 - Part C]: Implement Simulated Annealing within `time_limit`.
    # Hint: Track CPU time using `start_time = time.process_time()` and stop
    #       when `time.process_time() - start_time >= time_limit`.
    # =========================================================================
    raise NotImplementedError("TODO [Phase 3]: Implement simulated_annealing in phase3.py")


def plot_convergence(
    instance: TSPTWInstance,
    time_limit: float = DEFAULT_TIME_LIMIT,
    seed: int = 42,
    save_path: str = "phase3_convergence.png",
) -> None:
    """
    Helper utility for Phase 3 report deliverable:
    Runs Hill Climbing and Simulated Annealing on a single instance with `track_history=True`
    and saves a convergence curve comparing tour length over CPU time.
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    init_tour = solve_csp_backtracking(instance, time_limit=time_limit * 0.75, use_fc=True, use_mrv=True)
    valid, init_cost = is_feasible(instance, init_tour)
    if not valid:
        print(f"[Plot] Could not find initial feasible tour for {instance.name} within {time_limit * 0.75:.2f}s.")
        print("[Plot] Tip: Try running with a larger --time_limit (e.g., --time_limit 5.0).")
        return

    budget = max(0.25, time_limit * 0.25)
    _, hc_hist = hill_climbing(instance, init_tour, budget, random.Random(seed), track_history=True)
    _, sa_hist = simulated_annealing(instance, init_tour, budget, random.Random(seed), track_history=True)

    plt.figure(figsize=(8, 4.5))
    if hc_hist:
        plt.plot([t for t, _ in hc_hist], [c for _, c in hc_hist], label="Hill Climbing", linewidth=2)
    if sa_hist:
        plt.plot([t for t, _ in sa_hist], [c for _, c in sa_hist], label="Simulated Annealing", linewidth=2)
    if instance.lkh3_best:
        plt.axhline(instance.lkh3_best, color="green", linestyle="--", label=f"LKH3 Reference ({instance.lkh3_best:.1f})")
    plt.title(f"Phase 3 Convergence Curve on {instance.name} (Init Cost = {init_cost:.1f})")
    plt.xlabel("CPU Time (s)")
    plt.ylabel("Best Feasible Tour Distance")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    print(f"[Plot] Saved convergence curve to '{save_path}'.")


def solve_phase3(
    instance: TSPTWInstance,
    time_limit: float = DEFAULT_TIME_LIMIT,
    seed: int = 42,
    method: str = "sa",
) -> List[int]:
    """
    End-to-end Phase 3 Pipeline:
      1. Allocate up to 75% of `time_limit` to Phase 2 CSP solver to find an initial
         feasible tour (it exits immediately once a tour is found, leaving remaining
         time for local search).
      2. If a feasible tour is found, spend the remaining CPU budget optimizing it
         with Simulated Annealing (`method="sa"`) or Hill Climbing (`method="hc"`).
    """
    start_t = time.process_time()
    rng = random.Random(seed)

    # Step 1: Obtain initial feasible tour from Phase 2
    csp_budget = time_limit * 0.75
    init_tour = solve_csp_backtracking(instance, time_limit=csp_budget, use_fc=True, use_mrv=True)
    valid, _ = is_feasible(instance, init_tour)
    if not valid:
        return []

    # Step 2: Optimize tour using remaining CPU time
    remaining_budget = max(0.05, time_limit - (time.process_time() - start_t))
    if method == "hc":
        best_tour, _ = hill_climbing(instance, init_tour, remaining_budget, rng)
    else:
        best_tour, _ = simulated_annealing(instance, init_tour, remaining_budget, rng)

    return best_tour
def main():
    parser = argparse.ArgumentParser(description="Phase 3: Local Search & Simulated Annealing")
    parser.add_argument("--data_dir", type=str, default="data", help="Root directory of datasets")
    parser.add_argument("--time_limit", type=float, default=DEFAULT_TIME_LIMIT, help="Total CPU time per instance")
    parser.add_argument("--method", type=str, default="sa", choices=["hc", "sa"], help="Local search engine")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument("--plot", action="store_true", help="Save a sample convergence plot (phase3_convergence.png)")
    args = parser.parse_args()

    for split in ["050_medium", "050_hard"]:
        dataset_path = f"{args.data_dir}/{split}"
        instances = load_dataset(dataset_path)
        metrics = evaluate_solver_on_dataset(
            solve_phase3,
            instances,
            time_limit=args.time_limit,
            seed=args.seed,
            method=args.method,
        )
        print(f"=== Phase 3 ({args.method.upper()}) Results on {split} ===")
        print(f"  Feasible Tours : {metrics['feasible_count']}/{metrics['total_instances']}")
        print(f"  Failure Rate   : {metrics['failure_rate']:.2f}%")
        print(f"  Average Cost   : {metrics['avg_cost']}")
        print(f"  Gap to LKH3    : {metrics['avg_gap']}%")
        print(f"  Avg CPU Time   : {metrics['avg_time']:.4f}s\n")

    if args.plot:
        med_instances = load_dataset(f"{args.data_dir}/050_medium")
        if med_instances:
            plot_convergence(med_instances[0], time_limit=args.time_limit, seed=args.seed)


if __name__ == "__main__":
    main()
