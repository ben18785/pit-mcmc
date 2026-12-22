# Parallel-in-time MCMC

Solve a whole Markov chain as one fixed-point problem, with its random numbers drawn in advance, instead of step by
step: Picard sweeps, and Newton (DEER) iterations whose linearised recursion is solved by an associative scan. The
answer is the sequential chain itself (checked to 1e-8), so there is no approximation bias; the question is how many
parallel iterations it takes, against T sequential steps.

Test problem: the population viral-kinetics model (joint density of 9 population parameters and 4 latents per person;
50 people, dimension 209), copied from ben18785/vk-mcmc-reference with its data and NUTS reference summaries.
Kernel: fixed-step MALA, identity metric, step size from a sequential pilot.

    python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
    .venv/bin/python tests/test_pit.py
    .venv/bin/snakemake -c1          # results/summary.md

Files: pit.py (kernel and solvers), scripts/experiment.py (one case), Snakefile, config.yaml.
