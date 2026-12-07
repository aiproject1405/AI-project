"""
phase1.py - Phase 1 (Mandatory - 20 Points): Greedy-C Algorithm & The Time-Window Trap
======================================================================================
Objective:
    Implement the constructive Greedy-C heuristic that always selects the unvisited,
    reachable customer with the earliest due date (smallest u_j). Observe empirically
    why single-dimensional greedy policies get trapped in tight time-window instances.

Acceptance Criteria:
    - Clean execution on both `050_medium` and `050_hard` datasets.
    - Demonstrates > 70% Failure Rate on `050_hard` due to greedy dead-ends.
"""

import argparse
from typing import List
from utils import (
    TSPTWInstance,
    load_dataset,
    is_feasible,
    evaluate_solver_on_dataset,
    DEFAULT_TIME_LIMIT,
)


def solve_greedy_c(instance: TSPTWInstance, time_limit: float = DEFAULT_TIME_LIMIT) -> List[int]:
    """
    Constructs a tour using the Greedy-C (Earliest Due Date) heuristic.

    Algorithm Specification:
      1. Start at depot (node 0) at time t = 0.0 with tour = [0].
      2. At each step, consider all unvisited customers j in {1, ..., n} that are
         currently reachable before their window closes:
             t_current + d(current, j) <= u_j
      3. Among all reachable unvisited customers, select the node j* with the smallest
         due date u_j (break ties using smallest arrival time or distance).
      4. Advance current_time = max(l_{j*}, t_current + d(current, j*)), append j*
         to tour, and mark j* as visited.
      5. If no unvisited customer is reachable (dead-end), return the partial tour
         (which will be flagged as infeasible by `is_feasible`).
      6. Once all n customers are visited, append depot 0 and return the complete tour.

    Args:
        instance: TSPTWInstance containing coordinates, distances, and time windows.
        time_limit: CPU time limit in seconds (unused for fast O(n^2) greedy).

    Returns:
        List of node IDs representing the constructed tour [0, ..., 0] (or partial tour on failure).
    """
    dist = instance.dist_matrix
    tw = instance.time_windows
    n = instance.num_nodes

    current = 0
    current_time = tw[0][0]
    tour = [0]
    unvisited = set(range(1, n))

    while unvisited:
        best = None
        best_key = None
        for j in unvisited:
            arrival = current_time + dist[current][j]
            if arrival <= tw[j][1]:  # reachable before its window closes
                # smallest due date; ties -> smallest arrival time, then distance
                key = (tw[j][1], arrival, dist[current][j])
                if best_key is None or key < best_key:
                    best_key = key
                    best = j
        if best is None:
            # Dead-end (Greedy Trap): return the partial tour
            return tour
        current_time = max(tw[best][0], current_time + dist[current][best])
        tour.append(best)
        unvisited.remove(best)
        current = best

    tour.append(0)
    return tour


def inspect_greedy_trap(instance: TSPTWInstance) -> None:
    """
    Helper function for your report: runs Greedy-C on a single instance and prints
    detailed diagnostic info if a dead-end (Greedy Trap) occurs.
    """
    tour = solve_greedy_c(instance)
    valid, cost = is_feasible(instance, tour)
    if valid:
        print(f"[{instance.name}] Feasible tour found! Cost = {cost:.2f}")
        return

    curr_time = instance.time_windows[0][0]
    for idx in range(len(tour) - 1):
        u, v = tour[idx], tour[idx + 1]
        arrival = curr_time + instance.dist_matrix[u][v]
        l_v, u_v = instance.time_windows[v]
        if arrival > u_v + 1e-6:
            print(
                f"[{instance.name}] TIME-WINDOW VIOLATION at step {idx + 1} ({u} -> {v}): "
                f"arrival={arrival:.2f} > u_{v}={u_v:.2f} (window [{l_v:.2f}, {u_v:.2f}])."
            )
            return
        curr_time = max(l_v, arrival)

    last_node = tour[-1] if tour else 0
    visited_customers = set(tour) - {0}
    missing = [c for c in range(1, instance.num_nodes) if c not in visited_customers]
    print(
        f"[{instance.name}] DEAD-END (Greedy Trap)! "
        f"Visited {len(visited_customers)}/{instance.num_customers} customers. "
        f"Stopped at node {last_node} at t = {curr_time:.2f}."
    )
    if not missing:
        arr_0 = curr_time + instance.dist_matrix[last_node][0]
        l_0, u_0 = instance.time_windows[0]
        print(f"    -> Cannot return to Depot (0): arrival={arr_0:.2f} > u_0={u_0:.2f} (window [{l_0:.2f}, {u_0:.2f}])")
    else:
        for c in missing[:5]:
            arr = curr_time + instance.dist_matrix[last_node][c]
            l_c, u_c = instance.time_windows[c]
            print(f"    -> Unvisited customer {c}: arrival={arr:.2f} > u_{c}={u_c:.2f} (window [{l_c:.2f}, {u_c:.2f}])")

def main():
    parser = argparse.ArgumentParser(description="Phase 1: Greedy-C Evaluation for TSPTW")
    parser.add_argument("--data_dir", type=str, default="data", help="Root directory of datasets")
    args = parser.parse_args()

    for split in ["050_medium", "050_hard"]:
        dataset_path = f"{args.data_dir}/{split}"
        instances = load_dataset(dataset_path)
        metrics = evaluate_solver_on_dataset(solve_greedy_c, instances)
        print(f"=== Phase 1 Results on {split} ===")
        print(f"  Feasible Tours : {metrics['feasible_count']}/{metrics['total_instances']}")
        print(f"  Failure Rate   : {metrics['failure_rate']:.2f}%")
        print(f"  Average Cost   : {metrics['avg_cost']}")
        print(f"  Gap to LKH3    : {metrics['avg_gap']}%")
        print(f"  Avg CPU Time   : {metrics['avg_time']:.4f}s\n")

    # Example diagnostic on the first hard instance for the Phase 1 report
    hard_instances = load_dataset(f"{args.data_dir}/050_hard")
    if hard_instances:
        print("--- Sample Dead-End Diagnostic (First Hard Instance) ---")
        inspect_greedy_trap(hard_instances[0])


if __name__ == "__main__":
    main()
