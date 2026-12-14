"""Generate paired results and numerical diagnostics from completed records."""
from collections import defaultdict
import csv
import math

import numpy as np

from scripts.gymnasium_refinement import load_record
from scripts.gymnasium_study import read_json


def records(root, manifest, split):
    for path in sorted((root/"records"/split).glob("*/*.json")):
        yield path.parent.name,int(path.stem),load_record(path,manifest["run_id"],split,path.parent.name,int(path.stem))


def table(path, rows):
    if not rows:
        return
    with path.open("w") as f:
        writer = csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def mean(values):
    values = [v for v in values if v is not None and math.isfinite(v)]
    return float(np.mean(values)) if values else None


def display(x):
    return "—" if x is None else f"{x:.3g}"


def summarize(group, split):
    out = []
    for name, bank in sorted(group.items()):
        rows = list(bank.values())
        metrics = [r["metrics"] for r in rows]
        solves = [s for r in rows for s in r["solves"]]
        family = rows[0]["cell"]["dynamics"]
        if rows[0]["cell"]["kind"]=="witness":
            family = "native comparator"
        out.append(dict(split=split,arm=name,family=family,fit=rows[0]["cell"]["fit"],n=len(rows),
                        success=sum(m["success"] for m in metrics),
                        settled=mean([m["success_step"] for m in metrics]),
                        timeout_scored_steps=mean([m["time_steps"] for m in metrics]),
                        tracking=mean([m["normalized_tracking"] for m in metrics]),
                        effort=mean([m["input_effort"] for m in metrics]),
                        violations=sum(m["violations"] for m in metrics),
                        fallback=mean([m["fallback_fraction"] for m in metrics]),
                        forecast_4=mean([r["forecasts"].get("4",{}).get("primary") for r in rows])
                        if family!="native comparator" else None,
                        solve_p95_ms=float(np.percentile([s["seconds"] for s in solves],95)*1000) if solves else None,
                        objective_gain=mean([(s["warm"]-s["best"][-1])/max(1e-9,abs(s["warm"]))
                                             for s in solves if s["warm"] is not None and s["best"][-1] is not None]),
                        stationarity=mean([s.get("stationarity") for s in solves]),
                        projection_residual=mean([s.get("projection_residual") for s in solves]),
                        value_calls=mean([s["evaluations"] for s in solves]),
                        gradients=mean([s.get("gradients",0) for s in solves]),
                        transition_calls=mean([s.get("transitions",s["evaluations"]*r["config"]["horizon"]*
                                              (r["config"]["mesh"] if r["cell"]["objective"]=="intrinsic" else 1))
                                              for r in rows for s in r["solves"]]),
                        predicted_speed_excess=mean([s.get("model_speed_excess") for s in solves])))
    return out


def paired(group):
    out = []
    for name, bank in sorted(group.items()):
        base_name = name.split("-")[0]+"-v3-qr"+("-fit1" if name.endswith("-fit1") else "")
        if name == base_name or base_name not in group:
            continue
        base = group[base_name]
        seeds = sorted(set(bank)&set(base))
        if not seeds:
            continue
        for seed in seeds:
            if bank[seed]["trajectory"]["states"][0] != base[seed]["trajectory"]["states"][0]:
                raise ValueError("Cannot report unpaired resets")
        rng = np.random.default_rng(5059)
        draw = rng.integers(len(seeds),size=(4000,len(seeds)))
        left = [bank[s]["metrics"] for s in seeds]
        right = [base[s]["metrics"] for s in seeds]
        for metric in ("success","time_steps","normalized_tracking","input_effort"):
            d = np.array([a[metric]-b[metric] for a,b in zip(left,right)])
            lo,hi = np.quantile(d[draw].mean(1),[.025,.975])
            out.append(dict(arm=name,reference=base_name,n=len(d),metric=metric,difference=float(d.mean()),
                            ci_low=float(lo),ci_high=float(hi),wins=int(sum(d>0)),losses=int(sum(d<0))))
    return out


def report(root, manifest):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    groups = {}
    summary = []
    for split in ("development","selection","evaluation"):
        group = defaultdict(dict)
        for name,seed,row in records(root,manifest,split):
            group[name][seed] = row
        groups[split] = group
        summary.extend(summarize(group,split))
    differences = paired(groups["evaluation"])
    table(root/"episodes-summary.csv",summary)
    table(root/"paired.csv",differences)
    eval_rows = [r for r in summary if r["split"]=="evaluation"]
    lock = read_json(root/"selected.json") if (root/"selected.json").exists() else None
    complete = (root/"complete.json").exists()
    lines = ["# Pendulum and Acrobot fidelity study","",
             f"Status **{'complete' if complete else 'partial'}**. Run ID `{manifest['run_id']}`.","",
             "Frozen v3 fits, native paired resets and the original policy-search success criteria. "
             "Effort is summed squared applied action in N·m². Settling is first confirmed dwell or native goal hit, "
             "in simulator steps. The joint solver uses an extension-specific Acrobot objective.","",
             "| Split | Completed episodes |","|---|---:|"]
    lines.extend(f"| {s} | {sum(len(b) for b in g.values())} |" for s,g in groups.items())
    if lock:
        lines += ["","## Locked configuration selection",""]
        lines += [f"- {n} selected `{k}` on the independent selection bank." for n,k in lock["finalists"].items()]
    for family in ("learned","oracle","native comparator"):
        lines += ["",f"## {family.title()} confirmation","",
                  "| Controller | Success | Hit step | Timeout-scored steps | Tracking | Effort | Violations | p95 ms | Gain |",
                  "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
        for r in eval_rows:
            if r["family"]==family:
                cols = [f'{r["success"]}/{r["n"]}',*[display(r[k]) for k in
                        ("settled","timeout_scored_steps","tracking","effort","violations","solve_p95_ms","objective_gain")]]
                lines.append("| "+r["arm"]+" | "+" | ".join(cols)+" |")
    if differences:
        lines += ["","## Paired success relative to frozen v3 QR","",
                  "| Arm | Difference | 95% bootstrap interval | Discordant wins/losses |",
                  "|---|---:|---:|---:|"]
        for r in differences:
            if r["metric"]=="success":
                lines.append(f"| {r['arm']} | {r['difference']:+.1%} | {r['ci_low']:+.1%} to {r['ci_high']:+.1%} | "
                             f"{r['wins']}/{r['losses']} |")
    numeric, witness, gradients, replans = [], [], [], []
    for name,_seed,row in records(root,manifest,"probe"):
        if name=="exact":
            lines += ["","## Numerical fidelity","",
                      f"Linear QR recovery max absolute error {max(row['linear']['controller_errors'].values()):.3g}. "
                      f"Part III Example 1.5 exact energy {row['example']['exact']:.9g}, "
                      f"energy gap at 128 segments {row['example']['rows'][-1]['gap']:.3g}."]
        elif name.startswith("witness:"):
            witness.extend(row["ranking"])
            replans.extend(dict(witness=name,**r) for r in row["replanning"])
        elif name.startswith("derivative:"):
            gradients.extend(dict(wrapper=name.split(":")[1],**r) for r in row)
        else:
            numeric.extend(dict(case=name,reference=row["reference"],**v) for v in row["rows"])
    table(root/"quadrature.csv",numeric)
    table(root/"witness-ranking.csv",witness)
    table(root/"derivatives.csv",gradients)
    table(root/"suffix-replanning.csv",replans)
    if numeric:
        fig,ax = plt.subplots(figsize=(7,4))
        for name in sorted({r["case"] for r in numeric}):
            rows = [r for r in numeric if r["case"]==name]
            ax.loglog([r["intervals"] for r in rows],[abs(r["value"]/r["reference"]-1) for r in rows],
                      marker="o",label=name)
        ax.set(xlabel="Quadrature intervals at fixed path",ylabel="Relative energy error")
        ax.legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(root/"quadrature.png",dpi=150)
        plt.close(fig)
        lines += ["","[Quadrature convergence figure](quadrature.png)"]
    if witness:
        lines += ["","## Acrobot positive controls","",
                  "Verified native replay before scoring each suffix. Margin is minimum failed cost minus minimum successful cost. "
                  "A negative value means the objective preferred a failed sequence in that library.","",
                  "| Objective | Reachable libraries with both classes | Negative margins | Median rank of witness |",
                  "|---|---:|---:|---:|"]
        for obj in sorted({r["objective"] for r in witness}):
            rows = [r for r in witness if r["objective"]==obj and r["margin"] is not None]
            lines.append(f"| {obj} | {len(rows)} | {sum(r['margin']<0 for r in rows)} | {display(mean([r['rank'] for r in rows]))} |")
        lines += ["","| Optimizer | Candidate access | Native successes | Exact suffixes retained |",
                  "|---|---|---:|---:|"]
        for mode, objective in sorted({(r["mode"],r["objective"]) for r in replans}):
            group = [r for r in replans if r["mode"]==mode and r["objective"]==objective]
            lines.append(f"| {objective} | {mode} | {sum(r['native_hit'] is not None for r in group)}/{len(group)} | "
                         f"{sum(r['retains_prefix'] for r in group)} |")
        fig,ax = plt.subplots(figsize=(7,4))
        keys = [(k,o) for k in ("learned","interpolated","oracle") for o in ("qr","radial","profiled")]
        vals = [[r["margin"] for r in witness if (r["kind"],r["objective"])==key and r["margin"] is not None]
                for key in keys]
        ax.boxplot(vals)
        ax.set_xticks(range(1,len(keys)+1),[f"{k}\n{o}" for k,o in keys],rotation=35,ha="right")
        ax.axhline(0,c="0.5")
        ax.set_ylabel("Observed success margin")
        fig.tight_layout()
        fig.savefig(root/"witness-margin.png",dpi=150)
        plt.close(fig)
        lines += ["","[Witness margin figure](witness-margin.png)"]
    if gradients:
        lines += ["","## Sampled theory conditions",""]
        for wrapper in ("learned","anchored"):
            local = [r for r in gradients if r["wrapper"]==wrapper and r["domain"]=="local"]
            if local:
                lines.append(f"- {wrapper} minimum sampled terminal slack was "
                             f"{min(r['learned_slack'] for r in local):.4g} on the model and "
                             f"{min(r['oracle_slack'] for r in local):.4g} on the plant under the same learned gain.")
        lines += ["","These finite probes give empirical derivative, metric and speed-margin checks. "
                  "They leave uniform derivative coverage, local uniqueness, feasibility of terminal shifting, "
                  "and closed-loop stability uncertified."]
    lines += ["","## Artifacts","",
              "[Episode aggregates](episodes-summary.csv) · [Paired differences](paired.csv) · "
              "[Quadrature](quadrature.csv) · [Witness rankings](witness-ranking.csv) · "
              "[Derivative checks](derivatives.csv).",""]
    temp = root/"REPORT.tmp"
    temp.write_text("\n".join(lines))
    temp.replace(root/"REPORT.md")
