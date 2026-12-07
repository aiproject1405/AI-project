"""
ablation.py - Phase 4: Automated Ablation Study & Multi-Seed Benchmark Runner
=============================================================================
Objective:
    Systematically evaluate the contribution of each algorithmic component
    (Forward Checking, MRV Heuristic, Local Search, LNS/Advanced Method) across
    multiple random seeds under identical CPU time limits, and print the exact
    comparison table required for the Phase 4 paper-style report.
"""

import argparse
from typing import List, Dict
from utils import load_dataset, evaluate_solver_on_dataset, DEFAULT_TIME_LIMIT
from phase1 import solve_greedy_c
from solve import solve


def run_ablation_study(
    data_dir: str = "data",
    split: str = "050_hard",
    seeds: List[int] = [42, 123, 2026],
    time_limit: float = DEFAULT_TIME_LIMIT,
) -> None:
    """
    Runs all ablation variants across multiple random seeds and prints a formatted
    Markdown table summarizing Solved count, Failure Rate (%), and Gap to LKH3 (%).
    """
    instances = load_dataset(f"{data_dir}/{split}")
    print(f"Running Ablation Study on '{split}' ({len(instances)} instances) across seeds {seeds}...\n")

    variants = [
        {
            "name": "Full Method (CSP + FC + MRV + LS + LNS)",
            "type": "hybrid",
            "kwargs": {"use_fc": True, "use_mrv": True, "use_ls": True, "use_lns": True},
        },
        {
            "name": "Without LNS (Phase 3: CSP + FC + MRV + SA)",
            "type": "hybrid",
            "kwargs": {"use_fc": True, "use_mrv": True, "use_ls": True, "use_lns": False},
        },
        {
            "name": "Without Forward Checking (w/o FC)",
            "type": "hybrid",
            "kwargs": {"use_fc": False, "use_mrv": True, "use_ls": True, "use_lns": True},
        },
        {
            "name": "Without MRV Heuristic (w/o MRV)",
            "type": "hybrid",
            "kwargs": {"use_fc": True, "use_mrv": False, "use_ls": True, "use_lns": True},
        },
        {
            "name": "Without Local Search (No LS / LNS)",
            "type": "hybrid",
            "kwargs": {"use_fc": True, "use_mrv": True, "use_ls": False, "use_lns": False},
        },
        {
            "name": "Baseline (Greedy-C)",
            "type": "greedy",
            "kwargs": {},
        },
    ]

    results_table: List[Dict[str, str]] = []

    for var in variants:
        if var["type"] == "greedy":
            # Greedy-C is deterministic; evaluate once
            metrics = evaluate_solver_on_dataset(solve_greedy_c, instances, time_limit=time_limit)
            mean_solved = float(metrics["feasible_count"])
            mean_fr = metrics["failure_rate"]
            mean_gap = metrics["avg_gap"]
            mean_time = metrics["avg_time"]
        else:
            seed_solved = []
            seed_fail_rates = []
            seed_gaps = []
            seed_times = []

            for s in seeds:
                metrics = evaluate_solver_on_dataset(
                    solve,
                    instances,
                    time_limit=time_limit,
                    seed=s,
                    **var["kwargs"],
                )
                seed_solved.append(metrics["feasible_count"])
                seed_fail_rates.append(metrics["failure_rate"])
                seed_gaps.append(metrics["avg_gap"])
                seed_times.append(metrics["avg_time"])

            mean_solved = sum(seed_solved) / len(seed_solved)
            mean_fr = sum(seed_fail_rates) / len(seed_fail_rates)
            valid_gaps = [g for g in seed_gaps if g != float("inf")]
            mean_gap = sum(valid_gaps) / len(valid_gaps) if valid_gaps else float("inf")
            mean_time = sum(seed_times) / len(seed_times)

        results_table.append(
            {
                "Variant": var["name"],
                "Solved": f"{mean_solved:.1f}/{len(instances)}",
                "Failure Rate (%)": f"{mean_fr:.2f}%",
                "Gap to LKH3 (%)": f"{mean_gap:.2f}%" if mean_gap != float("inf") else "N/A",
                "Avg CPU Time (s)": f"{mean_time:.4f}s",
            }
        )

    # Print formatted Markdown table for direct inclusion in the Phase 4 report
    header = (
        f"| {'Variant':<44} | {'Solved':<9} | {'Failure Rate (%)':<16} | "
        f"{'Gap to LKH3 (%)':<15} | {'Avg CPU Time':<12} |"
    )
    sep = f"|{'-' * 46}|{'-' * 11}|{'-' * 18}|{'-' * 17}|{'-' * 14}|"
    print(header)
    print(sep)
    for row in results_table:
        print(
            f"| {row['Variant']:<44} | {row['Solved']:<9} | {row['Failure Rate (%)']:<16} | "
            f"{row['Gap to LKH3 (%)']:<15} | {row['Avg CPU Time (s)']:<12} |"
        )


def main():
    parser = argparse.ArgumentParser(description="Phase 4: Multi-Seed Ablation Study")
    parser.add_argument("--data_dir", type=str, default="data", help="Root directory of datasets")
    parser.add_argument("--split", type=str, default="050_hard", choices=["050_medium", "050_hard"])
    parser.add_argument("--time_limit", type=float, default=DEFAULT_TIME_LIMIT, help="CPU limit per instance")
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 123, 2026], help="List of random seeds")
    args = parser.parse_args()

    # =========================================================================
    # TODO [Phase 4 - Part C]: Run `ablation.py` once all components in `solve.py`
    # are implemented, and include the generated table in your paper-style report.
    # =========================================================================
    run_ablation_study(
        data_dir=args.data_dir,
        split=args.split,
        seeds=args.seeds,
        time_limit=args.time_limit,
    )


if __name__ == "__main__":
    main()
