"""Verify campaign records and audit Pendulum feedback-plan feasibility transfer."""
import argparse
from pathlib import Path

import numpy as np
import torch

from scripts.gymnasium_fidelity import make_policy
from scripts.gymnasium_fidelity_report import records, summarize, table
from scripts.gymnasium_isolation_dynamics import physical_step
from scripts.gymnasium_resources import configure_worker
from scripts.gymnasium_study import digest, read_json, save_json
from scripts.gymnasium_policy_search import fingerprint
from src.tmc_coordinates import FeedbackDecoder, difference, feedback_gain


def transfer(design):
    """Continue the identical residual plan on each model and its shifted extension."""
    seed = design["seeds"]["probe"][0]
    rows = []
    for wrapper in ("learned","anchored"):
        policy,_ = make_policy("pendulum",wrapper,design["systems"]["pendulum"],seed)
        gain = feedback_gain(policy.step,policy.target,[1.,.0225],policy.config.action_weight)
        learned = FeedbackDecoder(policy.step,gain)
        native = FeedbackDecoder(lambda x,u:physical_step(x,u[...,0],True),gain)
        rng = torch.Generator().manual_seed(seed)
        for radius in (.005,.01,.025,.05,.1,.25,.5,1.):
            theta = torch.linspace(0,2*torch.pi,33)[:-1]
            x = radius * torch.stack((theta.cos(),theta.sin()),-1)
            for profile in ("terminal-feedback","free-residual"):
                w = torch.zeros(len(x),policy.config.horizon,1)
                if profile=="free-residual":
                    w[:,:-1] = .25*(2*torch.rand(w[:,:-1].shape,generator=rng)-1)
                a,u = learned(x,w)
                b,v = native(x,w)
                shift = torch.cat((w[:,1:],torch.zeros_like(w[:,:1])),dim=1)
                sa,su = learned(b[:,1],shift)
                sb,sv = native(b[:,1],shift)
                tracking = difference(a,b,False)
                shift_error = difference(sa,sb,False)
                power = lambda z: z[...,0].square()+.0225*z[...,1].square()
                p = policy.config.terminal_factor
                # Along the zero residual tail, evaluate decrease after the
                # original terminal state using the same bounded feedback.
                extend,native_u = native(b[:,-1],torch.zeros(len(x),1,1))
                slack = p*(power(b[:,-1])-power(extend[:,-1]))-power(b[:,-1])-policy.config.action_weight*native_u[:,0,0].square()
                rows.append(dict(wrapper=wrapper,profile=profile,radius=radius,states=len(x),
                                 max_native_torque=float(2*torch.cat((v,sv),dim=1).abs().max()),
                                 max_learned_torque=float(2*torch.cat((u,su),dim=1).abs().max()),
                                 min_native_speed_margin=float(8-torch.cat((b,sb),dim=1)[...,1].abs().max()),
                                 min_model_speed_margin=float(8-torch.cat((a,sa),dim=1)[...,1].abs().max()),
                                 max_forecast_error=float(tracking.norm(dim=-1).max()),
                                 max_shift_error=float(shift_error.norm(dim=-1).max()),
                                 max_action_change=float(2*(u-v).abs().max()),
                                 min_native_terminal_decrease=float(slack.min()),
                                 terminal_decrease_failures=int((slack<0).sum())))
    return rows


def verify(root):
    manifest = read_json(root/"manifest.json")
    design = manifest["design"]
    lock = read_json(root/"selected.json")
    completion = read_json(root/"complete.json")
    assert manifest["run_id"] == fingerprint(design) == lock["run_id"] == completion["run_id"]
    seeds = design["seeds"]
    assert len(set(sum(seeds.values(),[]))) == sum(map(len,seeds.values()))
    intervention_records = list(records(root,manifest,"probe"))
    assert len(intervention_records)==8+len(design["witnesses"])
    counts, evaluation, mtimes, calibration = {}, {}, {}, {}
    for split in ("development","selection","evaluation"):
        resets, group = {}, {}
        for key,seed,row in records(root,manifest,split):
            assert seed in seeds[split]
            expected = lock["selected"][key] if split=="evaluation" else design["arms"][key]
            for field,value in expected.items():
                assert row["cell"][field]==value
            assert row["config"]==expected["settings"]
            reset = row["trajectory"]["states"][0]
            idx = expected["system"],seed
            assert resets.setdefault(idx,reset)==reset
            assert row["metrics"]["executed_steps"] == len(row["trajectory"]["actions"])
            if expected["system"]=="acrobot":
                assert all(a[0] in (0,1,2) for a in row["trajectory"]["actions"])
            else:
                assert all(abs(a[0])<=2 for a in row["trajectory"]["actions"])
            if not row["metrics"]["success"]:
                assert row["metrics"]["time_steps"]==design["systems"][expected["system"]]["score"]["time_limit"]
            p = root/"records"/split/key/f"{seed}.json"
            if split=="evaluation":
                assert p.stat().st_mtime_ns >= (root/"selected.json").stat().st_mtime_ns
            mtimes[str(p)] = p.stat().st_mtime_ns
            group.setdefault(key,{})[seed] = row
        assert all(set(bank)==set(seeds[split]) for bank in group.values())
        counts[split] = sum(map(len,group.values()))
        if split=="evaluation":
            assert set(group)==set(lock["selected"]) and len(seeds[split])>=50
            evaluation = group
        if split=="development":
            for key, bank in group.items():
                solve_seconds = [sum(s["seconds"] for s in r["solves"]) for r in bank.values()]
                calibration[key] = dict(mean_solve_seconds_per_episode=float(np.mean(solve_seconds)))
    assert counts["development"]==len(design["arms"])*len(seeds["development"])
    assert counts["selection"]==6*len(seeds["selection"])
    assert counts["evaluation"]==completion["episodes"]
    for system in design["systems"].values():
        for checkpoint in system["fits"]:
            assert digest(Path(checkpoint["path"]))==checkpoint["sha256"]
            assert digest(Path(checkpoint["manifest"]))==checkpoint["manifest_sha256"]
    settings = dict(episodes=counts,probes=len(intervention_records),fits=sum(len(s["fits"]) for s in design["systems"].values()),
                    latest_record_seconds=(max(mtimes.values())/1e9-manifest["started"]),
                    calibration=calibration, evaluation=summarize(evaluation,"evaluation"))
    save_json(root/"verification.json",settings)
    rows = transfer(design)
    table(root/"feedback-transfer.csv",rows)
    assert all(r["max_native_torque"]<=2.000001 and r["max_learned_torque"]<=2.000001 for r in rows)
    return settings


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output",type=Path)
    args = parser.parse_args()
    configure_worker()
    result = verify(args.output)
    print(result["episodes"],"verified; max elapsed",round(result["latest_record_seconds"],1),"s")


if __name__=="__main__":
    main()
