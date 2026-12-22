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
