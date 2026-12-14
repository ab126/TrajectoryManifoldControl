"""Run the locked Pendulum/Acrobot fidelity campaign on frozen v3 fits."""
import argparse
from functools import partial
from importlib.metadata import version
from itertools import product
from pathlib import Path
import time

import numpy as np
import torch

from scripts import gymnasium_refinement as refinement, gymnasium_study as study
from scripts.gymnasium_fidelity_policy import JointPathSolver
from scripts.gymnasium_fidelity_probes import acrobot_probe, derivative_probe, exact_example, geometry_probe, replanning_probe
from scripts.gymnasium_isolation import ObservedTMC
from scripts.gymnasium_isolation_dynamics import verify_oracle
from scripts.gymnasium_isolation_metrics import linear_recovery
from scripts.gymnasium_policy_search import fingerprint
from scripts.gymnasium_refinement_probes import model_for, reset
from scripts.gymnasium_resources import configure_worker, execution, worker_pools
from src.gym_systems import TASKS
from src.gym_tmc import TMCConfig

ARCHIVE = Path("saves/gymnasium-extension-full-v3-all/full")
SYSTEMS = ("pendulum", "acrobot")


class NativeComparator(ObservedTMC):
    def __call__(self, step, state):
        return TASKS["acrobot"].comparator(None, step, state)


def design_for(args):
    ref = study.read_json(args.reference / "manifest.json")["design"]
    seeds = dict(probe=[2_421_000], development=list(range(2_422_000,2_422_004)),
                 selection=list(range(2_423_000,2_423_004)), evaluation=list(range(2_424_000,2_424_050)))
    systems, cells = {}, {}
    for name in SYSTEMS:
        source = args.archive / name
        archive = study.read_json(source/"manifest.json")["design"]
        used = set()
        for bank in archive["seeds"].values():
            for group in bank:
                used.update(group if isinstance(group, list) else [group])
        if used.intersection(sum(seeds.values(), [])):
            raise ValueError("Seed bank overlaps the frozen checkpoint campaign")
        configs = {}
        fits = []
        for fit in (0,1):
            path = source / f"fit-{fit}" / "transition.pt"
            sha = study.digest(path)
            if study.read_json(path.with_name("training.json"))["checkpoint_sha256"] != sha:
                raise ValueError(f"Frozen fit failed hash audit: {path}")
            fits.append(dict(ref["systems"][name]["checkpoint"], path=str(path.resolve()), sha256=sha,
                             manifest=str((source/"manifest.json").resolve()),
                             manifest_sha256=study.digest(source/"manifest.json"), identity=sha))
        weights = None
        for v in (2,3):
            p = Path(f"docs/validation/gymnasium/full-v{v}/{name}/gymnasium_tmc_settings.json")
            row = study.read_json(p)
            if weights is not None and weights != row["weights"]:
                raise ValueError("Cannot reproduce v2/v3 with one set of state weights")
            weights = row["weights"]
            configs[str(v)] = row["planner"]
        systems[name] = dict(fits=fits, score=ref["systems"][name]["score"], weights=weights, settings=configs)

        def arm(label, kind, *, setting=3, objective="intrinsic", dynamics="learned", fit=0,
                required=False, settings=None, **options):
            config = dict(configs[str(setting)]["tmc_"+objective], **(settings or {}))
            cells[f"{name}-{label}"] = dict(system=name, kind=kind, dynamics=dynamics, objective=objective,
                                           fit=fit, settings=config, required=required, **options)

        arm("v2-qr","native",setting=2,objective="quadratic",required=True)
        arm("v3-qr","native",objective="quadratic",required=True)
        arm("v3-intrinsic","native",required=True)
        if name == "pendulum":
            full = dict(horizon=20,knots=20)
            for label, options in (("radial",{"radial":True}),("joint",{}),("anchored",{"anchor":True}),
                                   ("metric",{"metric":True}),("feedback",{"feedback":True}),
                                   ("warm",{"warm":True}),("lbfgsb",{"method":"lbfgsb"}),
                                   ("oracle",{"dynamics":"oracle"}),("dense",{"subdivision":4}),
                                   ("more-nodes",{"nodes":4,"subdivision":1})):
                arm(label,"joint",settings=full,required=label in ("radial","joint"),**options)
        else:
            arm("native-witness","witness",required=True)
            for label, options in (("joint",{}),("interpolated",{"interpolate":True}),("oracle",{"dynamics":"oracle"}),
                                   ("radial",{"radial":True}),("knots",{"settings":{"knots":5}})):
                arm(label,"joint",required=label in ("joint","interpolated","oracle"),**options)
            for group, keys in (("basis",("horizon","knots")),("cost",("terminal_factor","action_weight")),
                                ("search",("population","iterations","replan","wave_starts"))):
                v2 = configs["2"]["tmc_quadratic"]
                arm(f"v3-minus-{group}","native",objective="quadratic",settings={k:v2[k] for k in keys})
    historical = {}
    for path in sorted((args.refinement/"records/swingup/acrobot").glob("*.json")):
        payload = study.read_json(path)["payload"]
        if payload:
            historical[path.name] = dict(path=str(path.resolve()), sha256=study.digest(path), kind="refinement")
    for path in sorted((args.archive/"acrobot/fit-0").glob("tmc_quadratic-*.json")):
        row = study.read_json(path)
        if row["success_step"] is not None and row["terminated"]:
            historical["v3-"+path.name] = dict(path=str(path.resolve()), sha256=study.digest(path), kind="v3")
            if sum(v["kind"]=="v3" for v in historical.values()) == 2:
                break
    if len(historical) < 3:
        raise ValueError("Missing native positive controls")
    file_list = [
        *Path("scripts").glob("gymnasium_fidelity*.py"), *Path("src").glob("tmc_*.py"),
        *map(Path, ("scripts/gymnasium_refinement.py","scripts/gymnasium_refinement_probes.py",
                    "scripts/gymnasium_isolation.py","scripts/gymnasium_isolation_dynamics.py",
                    "scripts/gymnasium_policy_search.py","src/gym_tmc.py","src/gym_systems.py",
                    "src/gym_extension.py","src/gym_control_tasks.py","src/manifold_control.py"))]
    return dict(schema=1, systems=systems, arms=cells, seeds=seeds, witnesses=historical,
                hours=args.hours, workers=args.workers, host=study.provenance()["host"],
                versions={p:version(p) for p in ("torch","numpy","scipy","gymnasium")},
                source={str(p):study.digest(p) for p in sorted(file_list)})


def episode(cell, system, seed):
    cfg = TMCConfig(**cell["settings"])
    effective = dict(cell, horizon=cfg.horizon, knots=cfg.knots, mesh=None, budget="fixed", optimizer="existing")
    system = dict(system, base={cell["objective"]:cell["settings"]}, checkpoint=system["fits"][cell["fit"]])
    if cell["kind"] == "joint":
        factory = partial(JointPathSolver, options=cell)
    else:
        cls = NativeComparator if cell["kind"]=="witness" else ObservedTMC
        factory = partial(cls, optimizer="existing")
    return refinement.rollout(effective, system, seed, policy_factory=factory)


def make_policy(name, kind, system, seed, state=None, horizon=None):
    task = TASKS[name]
    cfg = dict(system["settings"]["3"]["tmc_intrinsic"])
    if horizon:
        cfg.update(horizon=horizon,knots=horizon)
    cfg = TMCConfig(**cfg)
    with task.make() as env:
        state = reset(name, env, seed) if state is None else state
        target, hold = task.control.reference(env.unwrapped,state.numpy())
        model = model_for(name, "oracle" if kind=="oracle" else "learned", cfg, {"checkpoint":system["fits"][0]})
        policy = JointPathSolver(model,task.control,system["weights"],target,hold,env.action_space,cfg,
                                 "intrinsic",seed,options=dict(system=name,interpolate=kind=="interpolated",
                                                              anchor=kind=="anchored"))
    return policy,state


def run_probe(name, seed, design, root):
    if name == "exact":
        return dict(linear=linear_recovery(), example=exact_example())
    if name.startswith("witness:"):
        source = design["witnesses"][name.partition(":")[2]]
        path = Path(source["path"])
        if study.digest(path) != source["sha256"]:
            raise ValueError("Changed witness bytes")
        row = study.read_json(path)
        witness = row["payload"] if source["kind"] == "refinement" else dict(
            actions=[a[0] for a in row["actions"]], states=row["states"], coordinates=row["case"]["coordinates"],
            negative_actions=np.random.default_rng(row["seed"]).integers(0,3,(12,len(row["actions"]))).tolist())
        system = design["systems"]["acrobot"]
        def factory(kind,h,state):
            return make_policy("acrobot",kind,system,seed,state,h)[0]
        witness_seed = row["seed"] if source["kind"]=="v3" else witness["seed"]
        def replanner(cls, objective, state):
            task = TASKS["acrobot"]
            cfg = TMCConfig(**system["settings"]["3"]["tmc_"+objective])
            with task.make() as env:
                target,hold = task.control.reference(env.unwrapped,state.numpy())
                model = model_for("acrobot","learned",cfg,{"checkpoint":system["fits"][0]})
                return cls(model,task.control,system["weights"],target,hold,env.action_space,cfg,
                           objective,seed,optimizer="existing")
        return dict(ranking=acrobot_probe(witness,factory,witness_seed),
                    replanning=replanning_probe(witness,replanner,witness_seed))
    if name.startswith("derivative:"):
        kind = name.split(":")[1]
        policy, state = make_policy("pendulum",kind,design["systems"]["pendulum"],seed)
        sampled = study.read_json(refinement.path_for(root,"development","pendulum-joint",
                                   design["seeds"]["development"][0]))["payload"]["trajectory"]["states"][::40]
        from src.tmc_coordinates import chart
        physical = [chart(torch.tensor(x),False) for x in sampled]
        head,tail,_,_ = policy.setup(state)
        interior = (head + (tail[:2]-head)*torch.linspace(.2,.8,4)[:,None])*policy.scale
        return derivative_probe(policy,physical,interior)
    system,kind = name.split(":")
    policy,state = make_policy(system,kind,design["systems"][system],seed)
    return geometry_probe(policy,state)


def job(root, manifest, kind, name, seed, cutoff):
    if time.time() >= cutoff:
        return
    design = manifest["design"]
    if kind == "probe":
        row = run_probe(name,seed,design,root)
    else:
        cell = design["arms"].get(name, manifest.get("extra",{}).get(name))
        row = episode(cell,design["systems"][cell["system"]],seed)
    path = refinement.path_for(root,kind,name,seed)
    study.save_json(path,dict(run_id=manifest["run_id"],kind=kind,name=name,seed=seed,payload=row))


def stage(root, manifest, pool, kind, requests, cutoff):
    results, futures = {}, []
    for name,seed in requests:
        path = refinement.path_for(root,kind,name,seed)
        if not path.exists():
            path.parent.mkdir(parents=True,exist_ok=True)
            futures.append(pool.submit(job,root,manifest,kind,name,seed,cutoff))
    for result in futures:
        result.result()
    resets = {}
    for name,seed in requests:
        path = refinement.path_for(root,kind,name,seed)
        if path.exists():
            row = refinement.load_record(path,manifest["run_id"],kind,name,seed)
            results[name,seed] = row
            if kind != "probe":
                key = row["cell"]["system"],seed
                head = row["trajectory"]["states"][0]
                if resets.setdefault(key,head) != head:
                    raise ValueError(f"Unpaired reset {key}")
    print(f"{kind}: {len(results)}/{len(requests)} complete",flush=True)
    return results


def order(design, rows, names, bank):
    def rank(name):
        m = [rows[name,s]["metrics"] for s in design["seeds"][bank]]
        return (-sum(r["success"] for r in m),sum(r["normalized_time"] for r in m),
                sum(r["normalized_tracking"] for r in m),name)
    return sorted(names,key=rank)


def run(args):
    from scripts.gymnasium_fidelity_report import report

    root = args.output
    root.mkdir(parents=True,exist_ok=True)
    if args.report_only:
        with study.writer(root):
            report(root,study.read_json(root/"manifest.json"))
        return
    design = design_for(args)
    rid = fingerprint(design)
    configure_worker()
    execution("cpu",args.workers)
    with study.writer(root):
        path = root/"manifest.json"
        if not path.exists():
            now = time.time()
            study.save_json(path,dict(run_id=rid,design=design,started=now,deadline=now+3600*args.hours))
        manifest = study.read_json(path)
        if manifest["run_id"] != rid or manifest["design"] != design:
            raise ValueError("Incompatible manifest. Use original sources and flags or a new output.")
        holdout = manifest["started"]+.7*3600*args.hours
        arms,seeds = design["arms"],design["seeds"]
        try:
            with worker_pools(("cpu",),args.workers) as pools:
                pool = pools["cpu"]
                if not (root/"oracle.json").exists():
                    study.save_json(root/"oracle.json",{n:verify_oracle(n, seeds["probe"][0]+100*i)
                                                       for i,n in enumerate(SYSTEMS)})
                probes = ["exact","pendulum:learned","pendulum:oracle","acrobot:learned","acrobot:interpolated",
                          "acrobot:oracle", *("witness:"+k for k in design["witnesses"])]
                stage(root,manifest,pool,"probe",list(product(probes,seeds["probe"])),holdout)
                req = list(product(arms,seeds["development"]))
                dev = stage(root,manifest,pool,"development",req,holdout)
                if len(dev) != len(req):
                    return
                stage(root,manifest,pool,"probe",list(product(("derivative:learned","derivative:anchored"),
                                                             seeds["probe"])),holdout)
                candidates = {n:order(design,dev,[key for key,c in arms.items()
                              if c["system"]==n and c["kind"]=="joint" and c["dynamics"]=="learned"],"development")[:3]
                              for n in SYSTEMS}
                req = list(product(sum(candidates.values(), []),seeds["selection"]))
                validation = stage(root,manifest,pool,"selection",req,holdout)
                if len(validation) != len(req):
                    return
                finalists = {n:order(design,validation,candidates[n],"selection")[0] for n in SYSTEMS}
                required = sorted({k for k,c in arms.items() if c["required"]}|set(finalists.values()))
                extra = {k+"-fit1":dict(arms[k],fit=1) for k in [*finalists.values(), *(n+"-v3-qr" for n in SYSTEMS)]}
                locked = dict(run_id=rid, finalists=finalists, selected={**{k:arms[k] for k in required},**extra})
                lock_file = root/"selected.json"
                if lock_file.exists():
                    if study.read_json(lock_file) != locked:
                        raise ValueError("Selection disagrees with saved lock")
                else:
                    study.save_json(lock_file,locked)
                requests = list(product(locked["selected"],seeds["evaluation"]))
                evaluation = stage(root,dict(manifest,extra=extra),pool,"evaluation",requests,manifest["deadline"])
                if len(evaluation)==len(requests):
                    study.save_json(root/"complete.json",dict(run_id=rid,episodes=len(evaluation)))
        finally:
            report(root,manifest)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--archive",type=Path,default=ARCHIVE)
    parser.add_argument("--reference",type=Path,default=Path("saves/gymnasium-refinement-v1"))
    parser.add_argument("--refinement",type=Path,default=Path("saves/gymnasium-refinement-v1"))
    parser.add_argument("--hours",type=float,default=12)
    parser.add_argument("--workers",type=int,default=8)
    parser.add_argument("--report-only",action="store_true")
    args = parser.parse_args()
    if not (np.isfinite(args.hours) and args.hours>0 and args.workers>0):
        parser.error("Use a positive deadline and worker count")
    run(args)


if __name__=="__main__":
    main()
