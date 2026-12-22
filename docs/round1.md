# Round 1 (2026-12-22): Picard and Newton (DEER) on fixed-step MALA, viral kinetics N50 (dim 209), laptop CPU

Settings: config.yaml as committed before the run (848c304 + Snakefile parse fix). Step size from a 5,000-step
sequential pilot (acceptance 0.53-0.58): h = 1.6e-3 (N50_2027), 6.8e-4 (N50_2026). Initial guess: every state = x0.
Iterations capped at T (Picard) and 200 (Newton). Table: results/summary.md.

## Iterations to reproduce the sequential chain

| dataset | start | T | Picard | diagonal Newton | full Newton |
|---|---|---|---|---|---|
| N50_2027 | warm | 100 | 100 | 62 | 16 |
| N50_2027 | warm | 1000 | 1000 | not by 200 (prefix 418) | not by 200 (prefix 796) |
| N50_2026 | warm | 100 | 99 | 64 | 30 |
| N50_2026 | warm | 1000 | 999 | not by 200 (prefix 328) | not by 200 (prefix 936) |
| N50_2026 | cold | 100 | 82 | 18 (residual < 1e-8 but differs from sequential at t = 96, see below) | 8 |
| N50_2026 | cold | 1000 | 982 | 133 | 34 |
| N50_2027 | cold | any | uninformative: acceptance 0, the chain never moves from its start at this h |

## Reading

- **Picard gains nothing** (iterations ~ T): with tiny MALA steps a step barely contracts errors.
- **At stationarity (warm start), Newton's cost grows about linearly with T.** The exact prefix advances by roughly
  4-8 states per iteration at T = 1000 (full Newton), and 2 per iteration (diagonal). The obstacle is accept/reject
  decisions: hundreds differ from the sequential chain's during the early iterations; each flip invalidates the
  linearisation downstream.
- **In the warm-up transient (cold start, N50_2026, acceptance 0.97) full Newton reproduced 1,000 steps in 34
  iterations** (8 for 100 steps), about 30x fewer sequential steps. There the chain is drift-dominated, decisions are
  nearly all "accept", and the linearisation holds. This is the regime where wall-clock matters most.
- **Floating-point sensitivity**: cold N50_2026 T = 100 diagonal: residual 5e-9 everywhere but the trajectory
  departs from the sequential one by 1.8e-8 at t = 96, because a near-tie accept decision amplifies 1e-9
  differences. Still a valid MALA chain (same kernel, same random numbers, a decision within rounding of the boundary),
  but it shows the "exact" claim is to within floating-point near-ties.
- **CPU cost**: full Newton at T = 1000 costs about 2.3-2.7 s per iteration (Jacobians: 1,000 x 209 Hessian-vector
  products, scan with 209 x 209 matmuls) against 0.07 s for the entire sequential chain. Any wall-clock gain needs a
  GPU and iterations << T.

## Next candidates

1. Warm-up without accept/reject: unadjusted Langevin (ULA) is a smooth map, so Newton should converge quickly
   throughout; warm-up does not need exactness, only to reach the typical set. Then exact sampling with many chains.
2. Many chains x parallel time on the T4: timing against sequential MALA/HMC warm-up.
3. Better initial trajectory guesses (e.g. from a Laplace or RT-MIS draw path) and Picard/Newton hybrids.
