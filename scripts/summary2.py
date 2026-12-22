"""usage: summary2.py OUT.md RESULT.json ..."""
import json
import sys

import numpy as np

rows = [json.load(open(f)) for f in sys.argv[2:]]
L = ["| dataset | seed | T | method | iterations to converge | matches sequential | exact prefix | first step in stationary "
     "log-density range | final in range | final max abs theta z | sec/iter (CPU) |", "|---|---|---|---|---|---|---|---|---|---|---|"]
for r in rows:
    w = r["warmup"]
    it = r["converged_iter"] or f"not by {r['iterations_run']}"
    per = r["solve_seconds_excl_first"] / max(1, r["iterations_run"] - 1)
    z = np.max(np.abs(w["final_theta_z"])) if "final_theta_z" in w else float("nan")
    L.append(f"| {r['data']} | {r['seed']} | {r['T']} | {r['method']} | {it} | {r['matches_sequential']} | "
             f"{r['history'][-1]['exact_prefix']} | {w['first_step_in_stationary_range']} | {w['final_in_range']} | "
             f"{z:.2f} | {per:.3f} |")
open(sys.argv[1], "w").write("\n".join(L) + "\n")
print("\n".join(L))
