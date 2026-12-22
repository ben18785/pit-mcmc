"""One experiment: solve a T-step MALA chain on a viral-kinetics dataset in parallel, and compare with the sequential
chain driven by the same random numbers.
usage: experiment.py DATA CONFIG START T METHOD OUT.json
START: warm (x0 = end of a sequential pilot) or cold (x0 = a dispersed start, as the reference sampler's).
METHOD: picard, diag (quasi-Newton DEER), full (Newton DEER)."""
import json
import os
import sys
import time

import jax
import jax.numpy as jnp
import numpy as np
import yaml

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import model  # noqa: E402
import pit  # noqa: E402

data, cfg, start, T, method, out = sys.argv[1:7]
T, C = int(T), yaml.safe_load(open(cfg))
D = model.load(data)
lp = jax.jit(model.logdensity_fn(D))
xi = jnp.asarray(model.initial_points(D, 1, np.random.default_rng(D["seed"]))[0])

t0 = time.time()
h, xw, pa = pit.tune_step(lp, xi, jax.random.PRNGKey(C["pilot_seed"]), n=C["pilot_steps"], target=C["target_accept"])
x0 = xw if start == "warm" else xi
F, Ff = pit.mala(lp, h)
Z, LU = pit.noise(jax.random.PRNGKey(C["chain_seed"]), T, D["dim"])
seq = jax.jit(lambda x0, Z, LU: pit.sequential(F, x0, Z, LU))
Xs, As = seq(x0, Z, LU)
Xs.block_until_ready()
ts = time.time()
Xs, As = seq(x0, Z, LU)
Xs.block_until_ready()
seq_seconds = time.time() - ts

solver = pit.picard_sweep(F) if method == "picard" else pit.newton_step(F, Ff, method)
res_fn = pit.residual(F)
cap = T if method == "picard" else min(T, C["newton_max_iter"])
X = jnp.tile(x0, (T, 1))
hist, solve_seconds, converged = [], 0.0, None
for k in range(cap):
    ts = time.time()
    X, A = solver(X, x0, Z, LU)
    X.block_until_ready()
    dt = time.time() - ts
    if k > 0:                                          # first call includes compilation
        solve_seconds += dt
    r, _ = res_fn(X, x0, Z, LU)
    err = np.max(np.abs(np.asarray(X - Xs)), axis=1)
    bad = np.nonzero(~(err < C["tol"]))[0]
    prefix = int(bad[0]) if len(bad) else T
    hist.append(dict(iter=k + 1, residual=float(r), max_err=float(np.nanmax(np.where(np.isfinite(err), err, np.inf))),
                     exact_prefix=prefix, decisions_differ=int(np.sum(np.asarray(A) != np.asarray(As))),
                     finite=bool(np.isfinite(np.asarray(X)).all()), seconds=dt))
    if float(r) < C["tol"]:
        converged = k + 1
        break
res = dict(data=os.path.basename(data), start=start, T=T, method=method, dim=D["dim"], h=h, pilot_accept=pa,
           seq_accept=float(np.mean(np.asarray(As))), seq_seconds=seq_seconds, converged_iter=converged,
           matches_sequential=bool(converged is not None and hist[-1]["max_err"] < C["tol"]),
           iterations_run=len(hist), solve_seconds_excl_first=solve_seconds, total_seconds=time.time() - t0,
           backend=jax.default_backend(), history=hist)
json.dump(res, open(out, "w"), indent=1)
print(f"{res['data']} {start} T={T} {method}: h {h:.2e}, accept {res['seq_accept']:.2f}, converged at "
      f"{converged} of cap {cap} iterations (matches sequential: {res['matches_sequential']}), "
      f"final exact prefix {hist[-1]['exact_prefix']}")
