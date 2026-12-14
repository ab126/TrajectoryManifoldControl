"""Paired speed-feasibility follow-up, chosen from development diagnostics."""
import argparse
from functools import partial
from itertools import product
from pathlib import Path
import time

import torch

from scripts import gymnasium_fidelity as fidelity, gymnasium_refinement as refinement
from scripts.gymnasium_fidelity_policy import JointPathSolver
from scripts.gymnasium_fidelity_report import paired, summarize, table
from scripts.gymnasium_policy_search import fingerprint
from scripts.gymnasium_resources import execution, worker_pools
from scripts.gymnasium_study import digest, read_json, save_json, writer
from src.gym_tmc import TMCConfig
from src.tmc_geometry import path_energy, subdivide


class SpeedFeasiblePath(JointPathSolver):
    """Reject predicted speed excess at every scored deformation sample."""
    def cost(self, head, tail, point):
        decoded = self.decode(subdivide(self.nodes(head,tail,point),self.samples))
        states = decoded[...,self.config.horizon:].reshape(*decoded.shape[:-1],-1,6)
        limits = states.new_tensor([4*torch.pi,9*torch.pi])
        feasible = (states[...,-2:].abs()<=limits+1e-5).all(dim=(-1,-2,-3))
        return path_energy(decoded,self.weights).masked_fill(~feasible,torch.inf)


def job(root, manifest, key, seed):
    if time.time() >= manifest["deadline"]:
        return
    cell = manifest["arms"][key]
    system = manifest["system"]
    if key.endswith("-speed-guard"):
        cfg = TMCConfig(**cell["settings"])
        effective = dict(cell,horizon=cfg.horizon,knots=cfg.knots,mesh=None,budget="fixed",optimizer="existing")
        settings = dict(system,base={cell["objective"]:cell["settings"]},checkpoint=system["fits"][cell["fit"]])
        result = refinement.rollout(effective,settings,seed,
                                    policy_factory=partial(SpeedFeasiblePath,options=cell))
    else:
        result = fidelity.episode(cell,system,seed)
    path = refinement.path_for(root,"evaluation",key,seed)
    save_json(path,dict(run_id=manifest["run_id"],kind="evaluation",name=key,seed=seed,payload=result))


def run(root, campaign, workers):
    original = read_json(campaign/"manifest.json")
    design = original["design"]
    lock = read_json(campaign/"selected.json")
    chosen = lock["finalists"]["acrobot"]
    base = "acrobot-v3-qr"
    strict = chosen+"-speed-guard"
    seeds = list(range(2_425_000,2_425_050))
    if set(seeds).intersection(sum(design["seeds"].values(),[])):
        raise ValueError("Speed-feasibility seeds overlap the parent study")
    checked_sources = {**design["source"], __file__:digest(Path(__file__))}
    for path, sha in checked_sources.items():
        if digest(Path(path))!=sha:
            raise ValueError(f"Changed campaign source {path}")
    plan = dict(parent=original["run_id"],system=design["systems"]["acrobot"],
                arms={base:lock["selected"][base],chosen:lock["selected"][chosen],
                      strict:dict(lock["selected"][chosen],speed_guard=True)},
                deadline=original["deadline"],seeds=seeds,workers=workers,source=checked_sources)
    manifest = dict(plan,run_id=fingerprint(plan))
    root.mkdir(parents=True,exist_ok=True)
    execution("cpu",workers)
    with writer(root):
        path = root/"manifest.json"
        if path.is_file():
            if read_json(path)!=manifest:
                raise ValueError("Changed speed feasibility manifest")
        else:
            save_json(path,manifest)
        with worker_pools(("cpu",),workers) as pools:
            jobs = []
            for key, seed in product(manifest["arms"],seeds):
                p = refinement.path_for(root,"evaluation",key,seed)
                if not p.exists():
                    p.parent.mkdir(parents=True,exist_ok=True)
                    jobs.append(pools["cpu"].submit(job,root,manifest,key,seed))
            for future in jobs:
                future.result()
        group = {}
        for key in manifest["arms"]:
            group[key] = {seed:refinement.load_record(p,manifest["run_id"],"evaluation",key,seed)
                          for seed in seeds if (p:=refinement.path_for(root,"evaluation",key,seed)).exists()}
        comparison = []
        for key, rows in group.items():
            for seed,row in rows.items():
                if seed in group[base] and row["trajectory"]["states"][0]!=group[base][seed]["trajectory"]["states"][0]:
                    raise ValueError("Unpaired reset")
            if not rows:
                continue
            solves = [s for row in rows.values() for s in row["solves"]]
            excess = [s["model_speed_excess"] for s in solves if "model_speed_excess" in s]
            if key==strict and any(v>1.1e-5 for v in excess):
                raise ValueError("Path passed speed guard with excessive predicted speed")
            comparison.append(dict(arm=key,n=len(rows),success=sum(r["metrics"]["success"] for r in rows.values()),
                                   failures=sum(r["metrics"]["violations"] for r in rows.values()),
                                   excess_solves=sum(x>1e-5 for x in excess),audited_solves=len(excess),
                                   maximum_excess=max(excess,default=None)))
        table(root/"speed-feasibility.csv",comparison)
        table(root/"episodes-summary.csv",summarize({k:v for k,v in group.items() if v},"evaluation"))
        table(root/"paired.csv",paired(group))
        save_json(root/"result.json",dict(complete=all(len(v)==len(seeds) for v in group.values()),arms=comparison))
        print("Speed feasibility:",[(row["arm"],row["n"],row["success"],row["failures"]) for row in comparison])


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--campaign",type=Path,required=True)
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--workers",type=int,default=8)
    args = parser.parse_args()
    run(args.output,args.campaign,args.workers)
