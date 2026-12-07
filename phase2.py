"""
phase2.py - Phase 2 (Mandatory - 30 Points): Constraint Satisfaction (CSP) Search
=================================================================================
Objective:
    Overcome the Greedy Trap by formulating tour construction as a Constraint
    Satisfaction Problem (CSP) using:
      1. Chronological Backtracking Search
      2. Forward Checking (1-step look-ahead pruning)
      3. MRV / Minimum Slack variable/value ordering heuristic

Acceptance Criteria:
    - Outperform Phase 1 Greedy-C on both datasets.
    - Failure Rate < 15% on `050_medium` and < 50% on `050_hard` within the fixed CPU time limit.
"""

import time
import argparse
from typing import List, Set
from utils import (
    TSPTWInstance,
    load_dataset,
    evaluate_solver_on_dataset,
    DEFAULT_TIME_LIMIT,
)


def forward_check(
    instance: TSPTWInstance,
    current_node: int,
    current_time: float,
    unvisited: Set[int],
) -> bool:
    """
    Forward Checking (Look-Ahead Pruning):
    Verifies that from `current_node` at `current_time`, EVERY remaining unvisited
    customer k can still be reached directly before its deadline u_k:
        current_time + d(current_node, k) <= u_k

    If even a single unvisited customer k violates this condition, no valid completion
    of the current partial path can ever exist, so this branch MUST be pruned immediately.

    Args:
        instance: TSPTWInstance object.
        current_node: Last visited node ID.
        current_time: Service start time at `current_node`.
        unvisited: Set of unvisited customer node IDs.

    Returns:
        True if all unvisited customers remain directly reachable; False if a dead-end is detected.
    """
    # =========================================================================
    # Phase 2 - Part A: Forward Checking (1-step look-ahead pruning).
    # =========================================================================
    dist_matrix = instance.dist_matrix
    time_windows = instance.time_windows
    l_0, u_0 = time_windows[0]

    for k in unvisited:
        l_k, u_k = time_windows[k]
        arrival_k = current_time + dist_matrix[current_node][k]

        # Even visiting k directly right now would already be too late.
        if arrival_k > u_k:
            return False

        # Even if k were visited right after current_node, could we still
        # make it back to the depot afterward? If not for even ONE remaining
        # node, the branch can never lead to a complete feasible tour.
        start_k = max(l_k, arrival_k)
        if start_k + dist_matrix[k][0] > u_0:
            return False

    return True


def order_candidates_mrv(
    instance: TSPTWInstance,
    current_node: int,
    current_time: float,
    unvisited: Set[int],
) -> List[int]:
    """
    Minimum Remaining Values (MRV) / Slack-Based Branch Ordering:
    Filters reachable unvisited customers (current_time + d(current_node, k) <= u_k)
    and sorts them in ascending order of remaining time slack:
        Slack(k) = u_k - max(l_k, current_time + d(current_node, k))
    (Tip: breaking ties by travel time d(current_node, k) or due date u_k avoids
     unnecessary long jumps across the map.)

    Ordering tightest-slack nodes first ensures urgent deadlines are satisfied
    before they expire and causes inevitable failures to occur higher in the search tree.

    Args:
        instance: TSPTWInstance object.
        current_node: Current node ID.
        current_time: Service start time at `current_node`.
        unvisited: Set of unvisited customer node IDs.

    Returns:
        Ordered list of feasible next customer node IDs to branch on.
    """
    # =========================================================================
    # Phase 2 - Part B: MRV / Minimum-Slack ordering.
    # =========================================================================
    dist_matrix = instance.dist_matrix
    time_windows = instance.time_windows

    scored_candidates = []
    for k in unvisited:
        l_k, u_k = time_windows[k]
        travel = dist_matrix[current_node][k]
        arrival = current_time + travel
        if arrival > u_k:
            continue  # not reachable before its deadline -> not a candidate

        start_k = max(l_k, arrival)
        slack = u_k - start_k
        # Sort key: tightest slack first; ties broken by shortest travel time,
        # then by earliest due date, to avoid unnecessary long jumps.
        scored_candidates.append((slack, travel, u_k, k))

    scored_candidates.sort()
    return [k for (_slack, _travel, _u, k) in scored_candidates]


def solve_csp_backtracking(
    instance: TSPTWInstance,
    time_limit: float = DEFAULT_TIME_LIMIT,
    use_fc: bool = True,
    use_mrv: bool = True,
) -> List[int]:
    """
    Finds a feasible TSPTW tour using Backtracking Search enhanced with
    Forward Checking and MRV ordering.

    Note: The boolean flags `use_fc` and `use_mrv` are intentionally exposed so that
    Phase 4 (`ablation.py`) can systematically toggle each component on and off!

    Args:
        instance: TSPTWInstance object.
        time_limit: Maximum CPU time allowed (in seconds).
        use_fc: If True, apply `forward_check` before recursing into a branch.
        use_mrv: If True, order candidate branches using `order_candidates_mrv`.

    Returns:
        A valid tour [0, c_1, ..., c_n, 0] if found within `time_limit`,
        otherwise an empty list [] (indicating failure/timeout).
    """
    start_time = time.process_time()

    # =========================================================================
    # Phase 2 - Part C: Backtracking Search (+ optional Forward Checking / MRV).
    # =========================================================================
    dist_matrix = instance.dist_matrix
    time_windows = instance.time_windows
    l_0, u_0 = time_windows[0]
    n = instance.num_nodes

    timed_out = [False]  # mutable flag shared across recursive calls

    def time_is_up() -> bool:
        if timed_out[0]:
            return True
        if time.process_time() - start_time >= time_limit:
            timed_out[0] = True
            return True
        return False

    def backtrack(current_node: int, current_time: float, unvisited: Set[int], path: List[int]):
        if time_is_up():
            return None

        # Base case: all customers visited -> try closing the tour at the depot.
        if not unvisited:
            if current_time + dist_matrix[current_node][0] <= u_0:
                return path + [0]
            return None

        # Generate / order candidate next nodes.
        if use_mrv:
            candidates = order_candidates_mrv(instance, current_node, current_time, unvisited)
        else:
            candidates = [
                k for k in unvisited
                if current_time + dist_matrix[current_node][k] <= time_windows[k][1]
            ]
            candidates.sort()  # deterministic ordering by node ID

        for nxt in candidates:
            if time_is_up():
                return None

            l_nxt, u_nxt = time_windows[nxt]
            arrival = current_time + dist_matrix[current_node][nxt]
            next_time = max(l_nxt, arrival)
            remaining = unvisited - {nxt}

            if use_fc and not forward_check(instance, nxt, next_time, remaining):
                continue  # dead-end detected one step ahead -> prune immediately

            result = backtrack(nxt, next_time, remaining, path + [nxt])
            if result is not None:
                return result  # propagate the first complete feasible tour found

        return None

    initial_unvisited = set(range(1, n))
    solution = backtrack(0, l_0, initial_unvisited, [0])
    return solution if solution is not None else []


def main():
    parser = argparse.ArgumentParser(description="Phase 2: CSP Backtracking + FC + MRV for TSPTW")
    parser.add_argument("--data_dir", type=str, default="data", help="Root directory of datasets")
    parser.add_argument("--time_limit", type=float, default=DEFAULT_TIME_LIMIT, help="CPU time limit per instance")
    args = parser.parse_args()

    for split in ["050_medium", "050_hard"]:
        dataset_path = f"{args.data_dir}/{split}"
        instances = load_dataset(dataset_path)
        metrics = evaluate_solver_on_dataset(
            solve_csp_backtracking,
            instances,
            time_limit=args.time_limit,
            use_fc=True,
            use_mrv=True,
        )
        print(f"=== Phase 2 (CSP + FC + MRV) Results on {split} ===")
        print(f"  Feasible Tours : {metrics['feasible_count']}/{metrics['total_instances']}")
        print(f"  Failure Rate   : {metrics['failure_rate']:.2f}%")
        print(f"  Average Cost   : {metrics['avg_cost']}")
        print(f"  Gap to LKH3    : {metrics['avg_gap']}%")
        print(f"  Avg CPU Time   : {metrics['avg_time']:.4f}s\n")


if __name__ == "__main__":
    main()