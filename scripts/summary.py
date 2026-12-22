"""usage: summary.py OUT.md RESULT.json ..."""
import json
import sys

rows = [json.load(open(f)) for f in sys.argv[2:]]
L = ["| dataset | start | T | method | accept | iterations to converge | matches sequential | exact prefix at end | "
     "sec/iter | sequential sec |", "|---|---|---|---|---|---|---|---|---|---|"]
for r in rows:
    it = r["converged_iter"] or f"not by {r['iterations_run']}"
    per = r["solve_seconds_excl_first"] / max(1, r["iterations_run"] - 1)
    L.append(f"| {r['data']} | {r['start']} | {r['T']} | {r['method']} | {r['seq_accept']:.2f} | {it} | "
             f"{r['matches_sequential']} | {r['history'][-1]['exact_prefix']} | {per:.3f} | {r['seq_seconds']:.3f} |")
open(sys.argv[1], "w").write("\n".join(L) + "\n")
print("\n".join(L))
