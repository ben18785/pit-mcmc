"""Parallel-in-time MCMC: solve a whole chain x[1..T] as a fixed point instead of step by step.

With the random numbers xi[t] drawn in advance, a Markov kernel is a deterministic map x[t] = F(x[t-1], xi[t]), and
the chain is the unique solution of the T equations x[t] = F(x[t-1], xi[t]), x[0] given. Solvers here:

* sequential: lax.scan (the ground truth).
* Picard (Jacobi) sweeps: x_new[t] = F(x_old[t-1]) for all t at once; the first k states are exact after k sweeps.
* Newton (DEER, Lim et al. 2024): linearise each step around the current trajectory, x_new[t] = J[t] x_new[t-1] + b[t],
  and solve that linear recursion with an associative scan (log2 T depth). 'full' uses d x d Jacobians, 'diag' only
  their diagonals (quasi-Newton, as in quasi-DEER / ELK). Accept/reject decisions are held fixed when differentiating
  (the indicator has zero derivative off its boundary). With A[1] = 0 the first k states are exact after k
  iterations, as for Picard.

Kernel: MALA with a fixed step size h and identity metric (fixed-length kernels suit this; NUTS does not).
"""
import jax
import jax.numpy as jnp
import numpy as np

jax.config.update("jax_enable_x64", True)


def mala(logp, h):
    """Returns F(x, z, logu) -> (x_next, accepted) and the proposal map used for Jacobians."""
    vg = jax.value_and_grad(logp)

    def prop(x, z):
        lp, g = vg(x)
        return x + h * g + jnp.sqrt(2 * h) * z, lp, g

    def F(x, z, logu):
        y, lpx, gx = prop(x, z)
        lpy, gy = vg(y)
        lq_xy = -jnp.sum((x - y - h * gy) ** 2) / (4 * h)       # log q(x | y)
        lq_yx = -jnp.sum((y - x - h * gx) ** 2) / (4 * h)
        acc = logu < lpy - lpx + lq_xy - lq_yx
        return jnp.where(acc, y, x), acc

    def F_fixed(x, z, acc):
        """F with the accept decision held fixed: differentiable in x."""
        return jnp.where(acc, prop(x, z)[0], x)

    return F, F_fixed


def ula(logp, h):
    """Unadjusted Langevin: x' = x + h grad log p(x) + sqrt(2h) z. No accept/reject, so a smooth map (biased at
    stationarity by O(h), which does not matter for warm-up). Same interface as mala; 'accepted' is always True."""
    g = jax.grad(logp)

    def F_fixed(x, z, acc):
        return x + h * g(x) + jnp.sqrt(2 * h) * z

    def F(x, z, logu):
        return F_fixed(x, z, True), jnp.asarray(True)

    return F, F_fixed


def noise(key, T, dim):
    kz, ku = jax.random.split(key)
    return jax.random.normal(kz, (T, dim)), jnp.log(jax.random.uniform(ku, (T,)))


def sequential(F, x0, Z, LU):
    def body(x, zu):
        xn, a = F(x, *zu)
        return xn, (xn, a)
    _, (X, A) = jax.lax.scan(body, x0, (Z, LU))
    return X, A                                                  # X: (T, dim) = x[1..T]


def tune_step(logp, x0, key, n=2000, target=0.57, h0=1e-3):
    """Sequential pilot: Robbins-Monro on log h towards the target acceptance. Returns (h, last state)."""
    vg = jax.value_and_grad(logp)

    def body(c, k):
        x, lh, i = c
        h = jnp.exp(lh)
        kz, ku = jax.random.split(k)
        z = jax.random.normal(kz, x.shape)
        lpx, gx = vg(x)
        y = x + h * gx + jnp.sqrt(2 * h) * z
        lpy, gy = vg(y)
        la = lpy - lpx - jnp.sum((x - y - h * gy) ** 2) / (4 * h) + jnp.sum((y - x - h * gx) ** 2) / (4 * h)
        a = jnp.minimum(1.0, jnp.exp(jnp.where(jnp.isfinite(la), la, -jnp.inf)))
        acc = jnp.log(jax.random.uniform(ku)) < la
        x = jnp.where(acc, y, x)
        lh = lh + (a - target) / (i + 10.0) ** 0.6
        return (x, lh, i + 1.0), a
    (x, lh, _), a = jax.lax.scan(body, (x0, jnp.log(h0), 0.0), jax.random.split(key, n))
    return float(jnp.exp(lh)), x, float(jnp.mean(a[n // 2:]))


# ---------------------------------------------------------------- parallel solvers
def picard_sweep(F):
    vF = jax.vmap(F)

    @jax.jit
    def sweep(X, x0, Z, LU):
        prev = jnp.concatenate([x0[None], X[:-1]])
        Xn, A = vF(prev, Z, LU)
        return Xn, A
    return sweep


def _scan_full(J, b):
    """Solve y[t] = J[t] y[t-1] + b[t], y[0] = 0 contribution folded in b[1] with J[1] = 0, by associative scan."""
    def comb(e, l):
        Ae, be = e
        Al, bl = l
        return Al @ Ae, jnp.einsum('...ij,...j->...i', Al, be) + bl
    return jax.lax.associative_scan(comb, (J, b))[1]


def _scan_diag(J, b):
    def comb(e, l):
        Ae, be = e
        Al, bl = l
        return Al * Ae, Al * be + bl
    return jax.lax.associative_scan(comb, (J, b))[1]


def newton_step(F, F_fixed, mode):
    vF = jax.vmap(F)
    jac = jax.vmap(jax.jacfwd(F_fixed), in_axes=(0, 0, 0))

    @jax.jit
    def step(X, x0, Z, LU):
        prev = jnp.concatenate([x0[None], X[:-1]])
        f, A = vF(prev, Z, LU)                                   # f[t] = F(X[t-1]); A = accept decisions there
        J = jac(prev, Z, A)                                      # (T, d, d)
        if mode == 'diag':
            J = jnp.diagonal(J, axis1=1, axis2=2)
            J = J.at[0].set(0.0)
            b = f - J * prev
            return _scan_diag(J, b), A
        J = J.at[0].set(0.0)
        b = f - jnp.einsum('tij,tj->ti', J, prev)
        return _scan_full(J, b), A
    return step


def residual(F):
    vF = jax.vmap(F)

    @jax.jit
    def r(X, x0, Z, LU):
        prev = jnp.concatenate([x0[None], X[:-1]])
        f, _ = vF(prev, Z, LU)
        d = jnp.max(jnp.abs(X - f), axis=1)
        return jnp.max(jnp.where(jnp.isfinite(d), d, jnp.inf)), d
    return r
