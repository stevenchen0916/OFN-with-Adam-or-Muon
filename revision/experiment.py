"""Run one independent experiment task inside an allocated Slurm job."""
import argparse
import fcntl
import itertools
import json
import math
import sys
from contextlib import contextmanager
from pathlib import Path
from design import ROOT, archive_inputs, candidates, selection, training_configs
from models_control import model_for, split_adam


@contextmanager
def exclusive(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX)
        yield


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pde", choices=("heat", "burgers"))
    parser.add_argument("part", choices=("smoke", "tune", "select", "matched", "joint", "raw", "gate", "long"))
    parser.add_argument("--index", type=int)
    parser.add_argument("--score", action="store_true")
    parser.add_argument("--count", action="store_true")
    a = parser.parse_args()
    pde, part = a.pde, a.part
    directory = ROOT / ("heat_formal_v3_16" if pde == "heat" else "burgers/BurgersProject/burgers_formal16")
    sys.path[:0] = [str(directory), str(ROOT/"heat_formal_v3_16"), str(ROOT/"fresh_test")]
    protocol = json.loads((directory/"protocol.json").read_text())
    published, cached = archive_inputs(pde)
    archive = ROOT / ("results" if pde=="heat" else "burgers/results")
    out = ROOT / "revision_runs" / pde
    chosen = {}
    saved = None
    grid = list(candidates(published))
    seeds = protocol["formal"]["seeds"]
    stage = "formal"
    if part == "smoke":
        stage = "smoke"
        jobs = [((m,o,.0003,None if o=="adam" else .001,2),289)
                for m,o in (("full","adam"),("full","split"),("noflow","hybrid"),
                            ("full_raw","hybrid"),("noflow_raw","adam"),("full_fixed","hybrid"))]
    elif part in ("tune","select"):
        stage = "tune"
        jobs = list(itertools.product([k for k in grid if k not in cached], protocol["tuning"]["seeds"]))
    else:
        if part == "joint":
            frozen = out/"selection.json"
            if not frozen.is_file():
                parser.error("Finish all tune batches and run select for this PDE before joint")
            saved = json.loads(frozen.read_text())
            chosen = {name:tuple(cfg) for name,cfg in saved["chosen"].items()}
        else:
            chosen = selection(part,published)
        jobs = list(itertools.product(training_configs(chosen,published), seeds))
    if a.count:
        print(len(jobs))
        return

    import engine
    import runtime as rt
    rt.configure(4)
    with exclusive(out/".init.lock"):
        first = not (out/"manifest.json").exists()
        rt.initialize(out)
        if first:
            rt.k.write(out/"resources.json",dict(workers=4,threads_per_worker=4,device="cpu"))
        context = dict(rt.context(out))
    context["revision_sources"] = {f:rt.k.sha(ROOT/"revision"/f) for f in
                                   ("experiment.py","design.py","models_control.py")}
    context["raw_layer_sha"] = rt.k.sha(ROOT/"heat_formal_v3_16/normalization_controls.py")
    context["published_tables"] = {f:rt.k.sha(archive/f) for f in ("selected_learning_rates.csv","validation_lr.csv")}
    if saved is not None and saved["context"] != context:
        raise RuntimeError("Frozen selection context differs from the training context")

    def location(cfg, seed, kind):
        model, method, base, proj, steps = cfg
        group = model.split("_")[0] + ("_adam" if method=="adam" else "_muon_adam")
        ident = rt.run_identity(dict(context,model=model,method=method),kind,group,seed,base,proj,steps)
        ident["horizon"] = steps
        return out/kind/rt.k.object_sha(ident), ident

    if part == "select":
        scores = {k:cached[k] for k in grid if k in cached}
        for cfg in grid:
            if cfg in scores:
                continue
            results = []
            for seed in protocol["tuning"]["seeds"]:
                path, ident = location(cfg,seed,"tune")
                row = rt.load_result(path,ident)
                if row is None:
                    raise RuntimeError(f"Missing tuning run {cfg} seed {seed}")
                results.append(row)
            score = rt.k.candidate_score(results)["score"]
            scores[cfg] = math.inf if score is None else score
        table = [dict(cfg=k,source="archive" if k in cached else "new",
                      score=v if math.isfinite(v) else None) for k,v in scores.items()]
        payload = dict(context=context,chosen=selection("joint",published,scores),validation_scores=table)
        with exclusive(out/".select.lock"):
            frozen = out/"selection.json"
            if frozen.exists() and rt.k.read(frozen) != json.loads(json.dumps(payload)):
                raise RuntimeError("Refusing to replace a different frozen selection")
            rt.k.write(frozen,payload)
        return
    if a.score:
        if not chosen:
            parser.error("Score one of matched, joint, raw, gate, long")
        from score import evaluate
        with exclusive(out/(".score_"+part+".lock")):
            evaluate(pde,part,out,archive,published,chosen,seeds,jobs,location,context)
        return
    if a.index is None or not 0 <= a.index < len(jobs):
        parser.error(f"Choose a training index from 0 to {len(jobs)-1}")
    cfg, seed = jobs[a.index]
    path, ident = location(cfg,seed,stage)
    if cfg[1]=="split":
        engine.make_optimizers = split_adam
    # A shared design point can appear in both joint and matched.
    with exclusive(path/".dispatch.lock"):
        result = engine.train(path,ident,factory=lambda g:model_for(cfg[0],g),routing_check=(stage=="smoke"))
    print(pde,part,a.index,cfg,seed,result["status"],flush=True)
    if stage=="smoke" and result["status"]!="completed":
        raise RuntimeError("Smoke check failed")


if __name__ == "__main__":
    main()
