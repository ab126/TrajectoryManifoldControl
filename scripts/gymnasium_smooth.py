"""Section 4 Pendulum study using frozen fidelity inputs and fresh paired banks."""
import argparse
from itertools import product
from pathlib import Path
import time

from scripts import gymnasium_fidelity as fidelity, gymnasium_study as study
from scripts.gymnasium_policy_search import fingerprint
from scripts.gymnasium_resources import configure_worker, worker_pools


def design_for(source):
    old = study.read_json(source/"manifest.json")["design"]
    system = old["systems"]["pendulum"]
    for fit in system["fits"]:
        if study.digest(Path(fit["path"])) != fit["sha256"]:
            raise ValueError("Changed Pendulum checkpoint")
    arms = {k: v for k,v in old["arms"].items() if k in ("pendulum-v3-qr","pendulum-v3-intrinsic")}
    base = dict(old["arms"]["pendulum-joint"], smooth=True, effort=10, required=False)
    variants = dict(joint={}, radial=dict(radial=True), chart=dict(anchor=True),
                    ambient=dict(anchor="ambient"), metric=dict(metric=True),
                    feedback=dict(anchor=True,feedback=True), oracle=dict(dynamics="oracle"),
                    oracle_feedback=dict(dynamics="oracle",feedback=True),
                    lbfgsb=dict(method="lbfgsb"), chart_metric=dict(anchor=True,metric=True))
    for name in ("radial","shifted","linear","perturbed","incumbent","all"):
        variants["start-"+name] = dict(start=name)
    for label, options in (("transitions",dict(transition_budget=1000)), ("clock",dict(seconds=.04))):
        for name in ("radial","all"):
            variants[label+"-"+name] = dict(start=name,**options)
    arms.update({"pendulum-"+k:dict(base,**v) for k,v in variants.items()})
    files = set(old["source"]) | {__file__, "scripts/gymnasium_smooth_starts.py"}
    seeds = {k:list(range(2631000+i*1000,2631000+i*1000+n)) for i,(k,n) in enumerate(
        (("probe",2),("development",4),("selection",4),("evaluation",50)))}
    return dict(systems=dict(pendulum=system),arms=arms,seeds=seeds,
                source={str(p):study.digest(Path(p)) for p in sorted(files)})


def run(root, source, confirm):
    root.mkdir(parents=True,exist_ok=True)
    design = design_for(source)
    rid = fingerprint(design)
    configure_worker()
    with study.writer(root):
        path = root/"manifest.json"
        if not path.exists():
            now = time.time()
            study.save_json(path,dict(run_id=rid,design=design,started=now,deadline=now+43200))
        manifest = study.read_json(path)
        if manifest["design"] != design or manifest["run_id"] != rid:
            raise ValueError("Changed study. Choose another output directory.")
        arms, seeds = design["arms"], design["seeds"]
        with worker_pools(("cpu",),8) as pools:
            def stage(split, cells):
                requests = list(product(cells,seeds[split]))
                cutoff = manifest["deadline"] - (0 if split=="evaluation" else 12960)
                rows = fidelity.stage(root,dict(manifest,extra=cells),pools["cpu"],split,requests,cutoff)
                if len(rows) != len(requests):
                    raise TimeoutError(split)
                return rows

            dev = stage("development",arms)
            if not confirm:
                return
            eligible = [k for k,c in arms.items() if c["kind"]=="joint" and c["dynamics"]=="learned"
                        and "seconds" not in c and "transition_budget" not in c]
            top = fidelity.order(design,dev,eligible,"development")[:3]
            selection = stage("selection",{k:arms[k] for k in top})
            best = fidelity.order(design,selection,top,"selection")[0]
            keys = {best,"pendulum-v3-qr","pendulum-joint","pendulum-radial","pendulum-v3-intrinsic"}
            locked = {k:arms[k] for k in sorted(keys)}
            for k in (best,"pendulum-v3-qr"):
                locked[k+"-fit1"] = dict(arms[k],fit=1)
            lock = dict(run_id=rid,finalist=best,selected=locked)
            path = root/"selected.json"
            if path.exists():
                if study.read_json(path) != lock:
                    raise ValueError("Selection changed")
            else:
                study.save_json(path,lock)
            rows = stage("evaluation",locked)
            study.save_json(root/"complete.json",dict(run_id=rid,episodes=len(rows)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output",type=Path)
    parser.add_argument("--source",type=Path,default=Path("saves/gymnasium-fidelity-v1"))
    parser.add_argument("--confirm",action="store_true")
    args = parser.parse_args()
    run(args.output,args.source,args.confirm)
