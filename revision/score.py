import csv
import math
import statistics as st
import itertools
from design import ROOT
from models_control import model_for


def evaluate(pde, part, out, archive, published, chosen, seeds, jobs, location, context):
    import engine
    import runtime as rt
    design_hash = rt.k.object_sha(dict(chosen=chosen, context=context))
    import torch
    completed = {}
    for cfg, seed in jobs:
        path, ident = location(cfg, seed, "formal")
        result = rt.load_result(path, ident)
        if result is None:
            raise RuntimeError(f"Missing {part} training {cfg}, seed {seed}")
        if result["status"] == "completed" and result["checkpoint_sha"] != rt.k.sha(path / "final.pt"):
            raise RuntimeError(f"Changed checkpoint {path}")
        completed[cfg,seed] = result
    if pde == "heat":
        import replicate
        fresh = ROOT / "results_fresh_test_revision"
        manifest = replicate.read(fresh / "data/manifest.json")
        if manifest["n_test"] != 1000:
            raise ValueError("Expected frozen 1000-input heat test")
        replicate.init_evaluator(ROOT, fresh, manifest["frozen_inputs_sha"], manifest["test_sha"])
        x, y = replicate.WORKER["xq"], replicate.WORKER["target"]
    else:
        data = rt.GuardedData(rt.TestPermit(design_hash, seeds))
        x, y = data.load("test", True)
    errors = {}
    if pde == "burgers":
        with (archive / "test_runs.csv").open(newline="") as f:
            old = {(r["group"],int(r["seed"])):float(r["test_relative_l2"])
                   for r in csv.DictReader(f) if r["status"]=="completed"}
    for cfg, group in published.items():
        for seed in seeds:
            if pde == "heat":
                row = replicate.read(fresh / "scores" / f"{group}_seed_{seed}.json")
                if (row["group"],row["seed"],row["fresh_test_sha"]) != (group,seed,manifest["test_sha"]):
                    raise RuntimeError("Fresh heat baseline and control test inputs differ")
                errors[cfg,seed] = row["test_relative_l2"]
            else:
                errors[cfg,seed] = old[group,seed]
    for cfg, seed in jobs:
        path, ident = location(cfg, seed, "formal")
        score = None
        if completed[cfg,seed]["status"] == "completed":
            net = model_for(cfg[0], ident["group"])
            net.load_state_dict(torch.load(path / "final.pt", map_location="cpu", weights_only=True))
            score = engine.relative_error(net, ident["group"], x, y)
        errors[cfg,seed] = score
    rows = {name: [errors[cfg,s] for s in seeds] for name,cfg in chosen.items()}
    effects = {}
    import analysis
    for section, full, noflow in [("published","full","noflow"), ("individual","full","noflow"), ("common","full","noflow"),
                                  ("long","full","noflow"), ("individual","full_raw","noflow_raw"),
                                  ("individual","full_fixed","noflow")]:
        if any(f"{section}/{model}/hybrid" not in rows for model in (full, noflow)):
            continue
        for base in ("adam","split"):
            if any(f"{section}/{model}/{base}" not in rows for model in (full, noflow)):
                continue
            series = [rows[f"{section}/{model}/{method}"] for model in (full,noflow)
                      for method in ("hybrid",base)]
            key = f"{section}/{full}-{noflow}/hybrid-{base}"
            effects[key] = None
            if all(v is not None and v > 0 for row in series for v in row):
                contrasts = [math.log(a/b)-math.log(c/d) for a,b,c,d in zip(*series)]
                effects[key] = dict(by_seed=contrasts, ratio=math.exp(st.mean(contrasts)),
                                    summary=analysis.contrast_summary(contrasts))
    per_model = {}
    for section, model in itertools.product(("common", "individual"), ("full", "noflow")):
        if f"{section}/{model}/split" not in rows:
            continue
        hybrid = rows[f"{section}/{model}/hybrid"]
        split = rows[f"{section}/{model}/split"]
        key = f"{section}/{model}/hybrid-split"
        per_model[key] = None
        if all(v is not None and v > 0 for v in hybrid + split):
            delta = [math.log(h/s) for h,s in zip(hybrid, split)]
            per_model[key] = dict(by_seed=delta, ratio=math.exp(st.mean(delta)),
                                  summary=analysis.contrast_summary(delta))
    # Paired changes answer whether the interaction itself moves with a control.
    changes = {}
    reference = effects["published/full-noflow/hybrid-adam"]
    for label, comparison in (("double_budget", "long/full-noflow/hybrid-adam"),
                              ("remove_normalization", "individual/full_raw-noflow_raw/hybrid-adam"),
                              ("fix_gate", "individual/full_fixed-noflow/hybrid-adam")):
        if comparison not in effects:
            continue
        controlled = effects[comparison]
        changes[label] = None
        if reference and controlled:
            delta = [a-b for a,b in zip(controlled["by_seed"], reference["by_seed"])]
            changes[label] = dict(by_seed=delta, summary=analysis.contrast_summary(delta))
    rt.k.write(out / f"evaluation_{part}.json", dict(seeds=seeds, errors=rows, interactions=effects,
               interaction_changes=changes, per_model=per_model,
               selection_sha=design_hash, test_id=manifest["test_sha"] if pde=="heat" else context["dataset_id"]))

