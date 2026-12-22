"""Small exact checks of the solvers on a correlated 2-D Gaussian and on the viral-kinetics model."""
import os
import sys

import jax
import jax.numpy as jnp
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import model  # noqa: E402
import pit  # noqa: E402

S = jnp.array([[1.0, 0.9], [0.9, 1.0]])
Si = jnp.linalg.inv(S)
gauss = lambda x: -0.5 * x @ Si @ x


def run(solver, X, x0, Z, LU, Xs, n):
    for k in range(n):
        X, _ = solver(X, x0, Z, LU)
        if jnp.max(jnp.abs(X - Xs)) < 1e-10:
            return k + 1
    return None


def test_scan_solvers():
    rng = np.random.default_rng(0)
    T, d = 37, 3
    J, b = rng.normal(size=(T, d, d)) * 0.5, rng.normal(size=(T, d))
    J[0] = 0
    y, ys = np.zeros(d), []
    for t in range(T):
        y = J[t] @ y + b[t]
        ys.append(y)
    assert np.allclose(pit._scan_full(jnp.asarray(J), jnp.asarray(b)), np.array(ys))
    Jd = np.array([np.diag(np.diag(j)) for j in J])
    y, ys = np.zeros(d), []
    for t in range(T):
        y = Jd[t] @ y + b[t]
        ys.append(y)
    assert np.allclose(pit._scan_diag(jnp.asarray(np.array([np.diag(j) for j in J])), jnp.asarray(b)), np.array(ys))


def test_solvers_reach_sequential():
    F, Ff = pit.mala(gauss, 0.05)
    T = 40
    Z, LU = pit.noise(jax.random.PRNGKey(1), T, 2)
    x0 = jnp.array([1.0, 0.5])
    Xs, A = pit.sequential(F, x0, Z, LU)
    assert 0.3 < float(A.mean()) < 1.0, "chain must actually move and reject sometimes"
    X0 = jnp.tile(x0, (T, 1))
    kp = run(pit.picard_sweep(F), X0, x0, Z, LU, Xs, T)
    assert kp is not None and 1 < kp <= T
    for mode in ('full', 'diag'):
        k = run(pit.newton_step(F, Ff, mode), X0, x0, Z, LU, Xs, T)
        assert k is not None and k <= T, mode
        print(mode, "newton iterations", k)
    print("picard sweeps", kp)


def test_vk_sequential_matches_picard_prefix():
    D = model.load(os.path.join(os.path.dirname(__file__), "..", "data", "vk_N50_2027.json"))
    lp = model.logdensity_fn(D)
    F, _ = pit.mala(lp, 1e-3)
    x0 = jnp.asarray(model.initial_points(D, 1, np.random.default_rng(0))[0])
    T = 12
    Z, LU = pit.noise(jax.random.PRNGKey(2), T, D["dim"])
    Xs, _ = pit.sequential(F, x0, Z, LU)
    X, sw = jnp.tile(x0, (T, 1)), pit.picard_sweep(F)
    for k in range(T):
        X, _ = sw(X, x0, Z, LU)
        assert jnp.allclose(X[:k + 1], Xs[:k + 1], atol=1e-12, rtol=0)


if __name__ == "__main__":
    test_scan_solvers()
    test_solvers_reach_sequential()
    test_vk_sequential_matches_picard_prefix()
    print("all passed")
