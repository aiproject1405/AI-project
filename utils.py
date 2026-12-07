"""
utils.py - Core Infrastructure for the TSPTW AI Project
=======================================================
This module provides standardized data loading, distance matrix computation,
feasibility verification, tour cost evaluation, and benchmarking utilities.

Students MUST NOT modify the function signatures or core evaluation logic in this file.
"""

import os
import json
import math
import time
from typing import List, Tuple, Dict, Optional

# Fixed CPU time limit per instance (in seconds) for fair evaluation
DEFAULT_TIME_LIMIT = 2.0


class TSPTWInstance:
    """Represents a single Traveling Salesman Problem with Time Windows (TSPTW) instance."""

    def __init__(
        self,
        name: str,
        coords: List[Tuple[float, float]],
        time_windows: List[Tuple[float, float]],
        lkh3_best: Optional[float] = None,
    ):
        self.name = name
        self.coords = coords
        self.time_windows = time_windows  # [(l_0, u_0), (l_1, u_1), ..., (l_n, u_n)]
        self.num_nodes = len(coords)      # Depot (0) + n customers
        self.num_customers = self.num_nodes - 1
        self.lkh3_best = lkh3_best
        self.dist_matrix = self._compute_distance_matrix()

    def _compute_distance_matrix(self) -> List[List[float]]:
        """Precomputes the Euclidean distance (and travel time) matrix d_ij."""
        n = self.num_nodes
        dist = [[0.0] * n for _ in range(n)]
        for i in range(n):
            xi, yi = self.coords[i]
            for j in range(i + 1, n):
                xj, yj = self.coords[j]
                d = math.hypot(xi - xj, yi - yj)
                dist[i][j] = d
                dist[j][i] = d
        return dist


def load_instance(filepath: str, lkh3_ref_path: Optional[str] = None) -> TSPTWInstance:
    """
    Loads a TSPTW instance from a standard text file.

    Args:
        filepath: Path to the instance .txt file.
        lkh3_ref_path: Optional path to lkh3_benchmarks.json for gap computation.

    Returns:
        TSPTWInstance object.
    """
    coords: List[Tuple[float, float]] = []
    time_windows: List[Tuple[float, float]] = []
    inst_name = os.path.splitext(os.path.basename(filepath))[0]

    with open(filepath, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            parts = line.split()
            # Skip non-node header/metadata lines (e.g., DIMENSION, NODE_ID, EOF)
            if not parts[0].isdigit() or len(parts) < 5:
                continue
            # Expected: NODE_ID, X, Y, READY_TIME (l_i), DUE_DATE (u_i)
            x = float(parts[1])
            y = float(parts[2])
            l_i = float(parts[3])
            u_i = float(parts[4])
            coords.append((x, y))
            time_windows.append((l_i, u_i))

    lkh3_best = None
    if lkh3_ref_path and os.path.exists(lkh3_ref_path):
        with open(lkh3_ref_path, "r", encoding="utf-8") as jf:
            refs = json.load(jf)
        for dataset_dict in refs.values():
            if inst_name in dataset_dict:
                lkh3_best = float(dataset_dict[inst_name])
                break

    return TSPTWInstance(inst_name, coords, time_windows, lkh3_best)


def load_dataset(
    dataset_dir: str,
    lkh3_ref_path: str = "solutions_reference/lkh3_benchmarks.json",
) -> List[TSPTWInstance]:
    """Loads all .txt instances in a directory sorted by filename."""
    base_dir = os.path.dirname(os.path.abspath(__file__))

    resolved_data_dir = dataset_dir
    if not os.path.exists(resolved_data_dir):
        alt_data_dir = os.path.join(base_dir, dataset_dir)
        if os.path.exists(alt_data_dir):
            resolved_data_dir = alt_data_dir
        else:
            raise FileNotFoundError(f"Dataset directory not found: {dataset_dir}")

    resolved_ref_path = lkh3_ref_path
    if lkh3_ref_path and not os.path.exists(resolved_ref_path):
        alt_ref_path = os.path.join(base_dir, lkh3_ref_path)
        if os.path.exists(alt_ref_path):
            resolved_ref_path = alt_ref_path

    instances = []
    for fname in sorted(os.listdir(resolved_data_dir)):
        if fname.endswith(".txt"):
            full_path = os.path.join(resolved_data_dir, fname)
            instances.append(load_instance(full_path, resolved_ref_path))
    return instances


def is_feasible(instance: TSPTWInstance, tour: List[int], eps: float = 1e-6) -> Tuple[bool, float]:
    """
    Checks whether a complete tour satisfies all TSPTW constraints:
      1. Starts at depot (0) and ends at depot (0).
      2. Visits every customer {1, ..., n} exactly once.
      3. Service start time t_k <= u_k for every node k along the tour (including return to 0),
         where t_j = max(l_j, t_i + d_ij) and t_0 = l_0 (typically 0.0).

    Args:
        instance: TSPTWInstance object.
        tour: List of node IDs, e.g., [0, 4, 12, ..., 0].
        eps: Numerical tolerance for floating-point comparisons.

    Returns:
        (True, total_distance) if valid, or (False, float('inf')) if invalid.
    """
    n = instance.num_nodes
    if not tour or len(tour) != n + 1:
        return False, float("inf")
    if tour[0] != 0 or tour[-1] != 0:
        return False, float("inf")

    # Verify each customer 1..n-1 is visited exactly once
    visited_customers = tour[1:-1]
    if len(set(visited_customers)) != n - 1:
        return False, float("inf")
    if any(c < 1 or c >= n for c in visited_customers):
        return False, float("inf")

    tw = instance.time_windows
    current_time = tw[0][0]
    total_distance = 0.0
    dist_matrix = instance.dist_matrix

    for idx in range(len(tour) - 1):
        u = tour[idx]
        v = tour[idx + 1]
        travel = dist_matrix[u][v]
        total_distance += travel
        arrival = current_time + travel
        l_v, u_v = tw[v]

        if arrival > u_v + eps:
            return False, float("inf")

        # Wait if arriving early
        current_time = max(l_v, arrival)

    return True, total_distance


def compute_tour_cost(instance: TSPTWInstance, tour: List[int]) -> float:
    """Computes total Euclidean distance of a tour (without checking time windows)."""
    dist_matrix = instance.dist_matrix
    return sum(dist_matrix[tour[i]][tour[i + 1]] for i in range(len(tour) - 1))


def compute_gap_to_lkh3(tour_cost: float, lkh3_best: Optional[float]) -> Optional[float]:
    """Computes percentage optimality gap relative to LKH3 reference: ((cost - ref) / ref) * 100."""
    if lkh3_best is None or lkh3_best <= 0 or math.isinf(tour_cost):
        return None
    return ((tour_cost - lkh3_best) / lkh3_best) * 100.0


def evaluate_solver_on_dataset(
    solver_fn,
    instances: List[TSPTWInstance],
    time_limit: float = DEFAULT_TIME_LIMIT,
    **solver_kwargs,
) -> Dict[str, float]:
    """
    Runs a solver function across a list of TSPTW instances and computes aggregate metrics:
      - failure_rate (%): Percentage of instances where no feasible tour was found (Primary Metric).
      - avg_cost: Average tour distance across feasible solutions.
      - avg_gap (%): Average percentage gap to LKH3 across feasible solutions.
      - avg_time (s): Average CPU runtime per instance.
    """
    total = len(instances)
    failures = 0
    feasible_costs = []
    gaps = []
    runtimes = []

    for inst in instances:
        start_t = time.process_time()
        tour = solver_fn(inst, time_limit=time_limit, **solver_kwargs)
        elapsed = time.process_time() - start_t
        runtimes.append(elapsed)

        valid, cost = is_feasible(inst, tour)
        if not valid:
            failures += 1
        else:
            feasible_costs.append(cost)
            gap = compute_gap_to_lkh3(cost, inst.lkh3_best)
            if gap is not None:
                gaps.append(gap)

    failure_rate = (failures / total) * 100.0 if total > 0 else 100.0
    avg_cost = sum(feasible_costs) / len(feasible_costs) if feasible_costs else float("inf")
    avg_gap = sum(gaps) / len(gaps) if gaps else float("inf")
    avg_time = sum(runtimes) / total if total > 0 else 0.0

    return {
        "total_instances": total,
        "feasible_count": total - failures,
        "failure_rate": round(failure_rate, 2),
        "avg_cost": round(avg_cost, 2) if not math.isinf(avg_cost) else float("inf"),
        "avg_gap": round(avg_gap, 2) if not math.isinf(avg_gap) else float("inf"),
        "avg_time": round(avg_time, 4),
    }
