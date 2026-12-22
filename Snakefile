configfile: "config.yaml"
PY = ".venv/bin/python"
RUNS = expand("results/{d}/{start}_T{steps}_{method}.json", d=config["datasets"], start=config["starts"], steps=config["T"], method=config["methods"])

rule all:
    input: "results/summary.md"

rule experiment:
    input: data="data/{d}.json", cfg="config.yaml", code=["pit.py", "scripts/experiment.py"]
    output: "results/{d}/{start}_T{steps}_{method}.json"
    shell: "{PY} scripts/experiment.py {input.data} {input.cfg} {wildcards.start} {wildcards.steps} {wildcards.method} {output}"

rule summary:
    input: RUNS
    output: "results/summary.md"
    shell: "{PY} scripts/summary.py {output} {input}"

R2 = config["round2"]
RUNS2 = expand("results2/{d}/ula_s{seed}_T{steps}_{method}.json", d=R2["datasets"], seed=R2["seeds"], steps=R2["T"], method=R2["methods"])

rule round2:
    input: "results2/summary.md"

rule experiment2:
    input: data="data/{d}.json", cfg="config.yaml", ref="reference/{d}_nuts.json", code=["pit.py", "scripts/experiment.py"]
    output: "results2/{d}/ula_s{seed}_T{steps}_{method}.json"
    shell: "{PY} scripts/experiment.py {input.data} {input.cfg} cold {wildcards.steps} {wildcards.method} {output} ula {wildcards.seed} {input.ref}"

rule summary2:
    input: RUNS2
    output: "results2/summary.md"
    shell: "{PY} scripts/summary2.py {output} {input}"
