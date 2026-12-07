"""
test_starter_kit.py - Sanity Check & Unit Tests for TSPTW Starter Kit
=====================================================================
Run `python test_starter_kit.py` to verify that datasets, distance matrices,
module imports, prohibited-library rules, and the `is_feasible` evaluator work properly.
"""

import ast
import os
import importlib
import unittest
from utils import TSPTWInstance, load_dataset, is_feasible, compute_tour_cost, compute_gap_to_lkh3


class TestTSPTWInfrastructure(unittest.TestCase):
    def test_small_handcrafted_instance(self):
        # Depot (0) at (0,0), Customer 1 at (3,4) [d=5], Customer 2 at (6,8) [d=5 from 1, 10 from 0]
        coords = [(0.0, 0.0), (3.0, 4.0), (6.0, 8.0)]
        windows = [(0.0, 100.0), (4.0, 10.0), (9.0, 15.0)]
        inst = TSPTWInstance("toy_test", coords, windows, lkh3_best=20.0)

        # Valid tour: 0 -> 1 -> 2 -> 0 (arrivals: t1=5.0, t2=10.0, t0=20.0)
        valid, cost = is_feasible(inst, [0, 1, 2, 0])
        self.assertTrue(valid)
        self.assertAlmostEqual(cost, 20.0, places=5)
        self.assertAlmostEqual(compute_tour_cost(inst, [0, 1, 2, 0]), 20.0, places=5)
        self.assertAlmostEqual(compute_gap_to_lkh3(cost, inst.lkh3_best), 0.0, places=5)

        # Invalid tour: 0 -> 2 -> 1 -> 0 (arrives at 2 at t=10, then arrives at 1 at t=15 > u_1=10)
        valid_bad, _ = is_feasible(inst, [0, 2, 1, 0])
        self.assertFalse(valid_bad)

        # Invalid tour: depot return deadline exceeded
        tight_depot_inst = TSPTWInstance("tight_depot", coords, [(0.0, 18.0), (4.0, 10.0), (9.0, 15.0)])
        valid_late_return, _ = is_feasible(tight_depot_inst, [0, 1, 2, 0])
        self.assertFalse(valid_late_return)

        # Invalid tour: missing customer 2
        valid_incomplete, _ = is_feasible(inst, [0, 1, 0])
        self.assertFalse(valid_incomplete)

    def test_benchmark_datasets_load(self):
        med = load_dataset("data/050_medium")
        hard = load_dataset("data/050_hard")
        self.assertEqual(len(med), 20)
        self.assertEqual(len(hard), 20)
        self.assertEqual(med[0].num_nodes, 51)
        self.assertIsNotNone(med[0].lkh3_best)
        self.assertIsNotNone(hard[0].lkh3_best)

    def test_all_phase_modules_import_cleanly(self):
        for mod_name in ["phase1", "phase2", "phase3", "solve", "ablation"]:
            mod = importlib.import_module(mod_name)
            self.assertIsNotNone(mod)

    def test_no_prohibited_solvers(self):
        prohibited = {"ortools", "scipy", "pulp", "z3", "cvxpy", "lkh", "elk"}
        base_dir = os.path.dirname(os.path.abspath(__file__))
        for fname in ["phase1.py", "phase2.py", "phase3.py", "solve.py"]:
            fpath = os.path.join(base_dir, fname)
            with open(fpath, "r", encoding="utf-8") as f:
                tree = ast.parse(f.read(), filename=fname)
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        root_pkg = alias.name.split(".")[0].lower()
                        self.assertNotIn(root_pkg, prohibited, f"Prohibited library '{alias.name}' found in {fname}")
                elif isinstance(node, ast.ImportFrom) and node.module:
                    root_pkg = node.module.split(".")[0].lower()
                    self.assertNotIn(root_pkg, prohibited, f"Prohibited library '{node.module}' found in {fname}")


if __name__ == "__main__":
    unittest.main()