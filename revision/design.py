"""Published anchors and independent experiment definitions."""
import csv
import itertools
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MODELS = ("full", "noflow", "full_raw", "noflow_raw", "full_fixed")
METHODS = ("adam", "split", "hybrid")


def archive_inputs(pde):
    directory = ROOT / ("results" if pde == "heat" else "burgers/results")

    def read_table(name):
        with (directory / name).open(newline="") as f:
            return list(csv.DictReader(f))

    def config(row):
        group = row["group"]
        model = group.split("_")[0]
        method = "hybrid" if group.endswith("_muon_adam") else "adam"
        proj = float(row["muon_lr"]) if row["muon_lr"] else None
        return model, method, float(row["adam_lr"]), proj, 20000

    original = {config(row): row["group"] for row in read_table("selected_learning_rates.csv")
                if row["group"].startswith(("full_", "noflow_"))}
    if len(original) != 4:
        raise ValueError("Expected four published OFN settings")
    cached = {}
    for row in read_table("validation_lr.csv"):
        if row["group"] not in original.values():
            continue
        if row["score_status"] == "finite":
            if int(row["n_completed"]) != 3 or len(json.loads(row["seed_medians"])) != 3:
                raise ValueError("Incomplete archived validation score")
            cached[config(row)] = float(row["score"])
        elif row["score_status"] == "positive_infinity":
            cached[config(row)] = math.inf
        else:
            raise ValueError("Unknown validation status")
    return original, cached


def candidates(original):
    # Both published architectures select the same auxiliary Adam rate.
    bases = {cfg[2] for cfg in original}
    if bases != {.001}:
        raise ValueError("Archived base rates differ from the local search design")
    projections = sorted({cfg[3] for cfg in original if cfg[1] == "hybrid"})
    if len(projections) != 2:
        raise ValueError("Expected two distinct published projection rates")
    for model, method, base, proj in itertools.product(
            ("full", "noflow"), ("split", "hybrid"), (.0003, .001), projections):
        yield model, method, base, proj, 20000


def matched_settings(original):
    chosen = {}
    common_proj = next(cfg[3] for cfg in original if cfg[:2] == ("noflow", "hybrid"))
    for cfg in original:
        model, method = cfg[:2]
        chosen[f"published/{model}/{method}"] = cfg
        if method == "adam":
            chosen[f"common/{model}/adam"] = cfg
        else:
            chosen[f"common/{model}/hybrid"] = (model, "hybrid", .001, common_proj, 20000)
            chosen[f"common/{model}/split"] = (model, "split", .001, common_proj, 20000)
    return chosen


def selection(part, published, scores=None):
    chosen = {f"published/{cfg[0]}/{cfg[1]}": cfg for cfg in published}
    if part == "matched":
        return matched_settings(published)
    if part == "joint":
        if scores is None:
            raise ValueError("Finish tuning and selection for this PDE first")
        for model in MODELS[:2]:
            chosen[f"individual/{model}/adam"] = chosen[f"published/{model}/adam"]
            for method in ("split", "hybrid"):
                valid = [k for k,v in scores.items() if k[:2] == (model, method) and math.isfinite(v)]
                if not valid:
                    raise ValueError(f"No finite candidate for {model}/{method}")
                chosen[f"individual/{model}/{method}"] = min(valid, key=lambda k: (scores[k], k))
    elif part == "long":
        for cfg in published:
            chosen[f"long/{cfg[0]}/{cfg[1]}"] = (*cfg[:-1], 40000)
    elif part in ("raw", "gate"):
        models = ("full_raw", "noflow_raw") if part == "raw" else ("full_fixed", "noflow")
        for model, method in itertools.product(models, ("adam", "hybrid")):
            ref = chosen[f"published/{model.split('_')[0]}/{method}"]
            chosen[f"individual/{model}/{method}"] = (model, *ref[1:])
    else:
        raise ValueError(part)
    return chosen


def training_configs(selected, published):
    return sorted(set(selected.values()) - set(published))
