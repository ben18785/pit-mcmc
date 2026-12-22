configfile: "config.yaml"
PY = ".venv/bin/python"

rule all:
    input: "results/summary.md"

rule experiment:
    input: data="data/{d}.json", cfg="config.yaml", code=["pit.py", "scripts/experiment.py"]
    output: "results/{d}/{start}_T{T}_{method}.json"
    shell: "{PY} scripts/experiment.py {input.data} {input.cfg} {wildcards.start} {wildcards.T} {wildcards.method} {output}"

rule summary:
    input: expand("results/{d}/{start}_T{T}_{method}.json", d=config["datasets"], start=config["starts"],
                  T=config["T"], method=config["methods"])
    output: "results/summary.md"
    shell: "{PY} scripts/summary.py {output} {input}"
