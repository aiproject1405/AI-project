# TSPTW AI Project — Official Starter Kit

**Course:** Artificial Intelligence  
**Instructor:** Dr. Dehghanpour — Department of Computer Engineering, University of Guilan  
**Problem:** Traveling Salesman Problem with Time Windows (`TSPTW`, $n = 50$)

---

## 1. Repository Structure

```text
TSPTW_Project_Starter_Kit/
├── data/
│   ├── 050_medium/              # 20 benchmark instances (50 customers + depot 0)
│   └── 050_hard/                # 20 tightly constrained instances (50 customers + depot 0)
├── solutions_reference/
│   └── lkh3_benchmarks.json     # Reference LKH3 tour lengths for computing Gap to LKH3
├── utils.py                     # Core infrastructure: data loader, distance matrix, is_feasible, metrics (DO NOT MODIFY)
├── phase1.py                    # [Phase 1 - Mandatory] Greedy-C heuristic & Greedy Trap analysis
├── phase2.py                    # [Phase 2 - Mandatory] CSP Backtracking + Forward Checking + MRV/Slack
├── phase3.py                    # [Phase 3 - Mandatory] Local Search (2-Opt, Swap, Relocate) + Simulated Annealing
├── solve.py                     # [Phase 4 - Optional] Final hybrid solver (LNS / Beam Search / PIP-inspired look-ahead)
├── ablation.py                  # [Phase 4 - Optional] Multi-seed automated Ablation Study table generator
├── test_starter_kit.py          # Unit tests to verify environment setup
└── README.md                    # Project instructions and execution guide
```

---

## 2. Environment & Rules

- **Language:** Python 3.8+
- **Allowed Libraries:** Python built-ins (`math`, `time`, `random`, `heapq`, `copy`, `json`, `argparse`) plus `numpy`, `pandas`, and `matplotlib` (for plotting convergence curves in Phase 3).
- **Strictly Prohibited:** External optimization or constraint solvers (`ortools`, `scipy.optimize`, `pulp`, `z3`, `lkh`, etc.). Any use of external solvers in the core algorithm will invalidate your submission.

Verify your environment before starting:
```bash
python test_starter_kit.py
```

---

## 3. Running Each Phase

### Phase 1: Greedy-C & The Time-Window Trap (20 Points)
Complete the `TODO` block in `phase1.py` and run:
```bash
python phase1.py
```

### Phase 2: CSP Backtracking, Forward Checking & MRV (30 Points)
Complete the `TODO` blocks in `phase2.py` and run:
```bash
python phase2.py --time_limit 2.0
```

### Phase 3: Local Search & Simulated Annealing (50 Points)
Complete the `TODO` blocks in `phase3.py` and run (add `--plot` to save `phase3_convergence.png`):
```bash
python phase3.py --method sa --time_limit 2.0 --seed 42 --plot
```

### Phase 4 (Bonus): Hybrid Solver & Ablation Study (25 Bonus Points)
Complete `solve.py` and run the multi-seed ablation benchmark:
```bash
python ablation.py --split 050_hard --time_limit 2.0 --seeds 42 123 2026
```

---

## 4. Instance File Format

Each `.txt` file in `data/050_medium` and `data/050_hard` contains metadata header lines followed by 51 nodes (`NODE_ID` `0` is the Depot, `1..50` are customers):
```text
# TSPTW Benchmark Instance (50 Customers + Depot 0)
# Columns: NODE_ID  X_COORD  Y_COORD  READY_TIME(l_i)  DUE_DATE(u_i)
DIMENSION: 51
0        50.00    50.00    0.00             3343.60
1        58.64    36.25    388.19           432.51
...
```
