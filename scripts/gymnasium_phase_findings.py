"""Render a concise review document from verified fidelity campaign evidence."""
import argparse
import csv
from pathlib import Path
from textwrap import fill

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages

from scripts.gymnasium_study import read_json


def read_csv(path):
    with path.open() as stream:
        return list(csv.DictReader(stream))


def generate(root):
    verified = read_json(root/"verification.json")
    locked = read_json(root/"selected.json")
    summary = read_csv(root/"episodes-summary.csv")
    rankings = read_csv(root/"witness-ranking.csv")
    replans = read_csv(root/"suffix-replanning.csv")
    transfer = read_csv(root/"feedback-transfer.csv")
    derivative = read_csv(root/"derivatives.csv")
    mesh = read_csv(root/"quadrature.csv")
    oracle = read_json(root/"oracle.json")
    dev = {r["arm"]:r for r in summary if r["split"]=="development"}
    confirm = {r["arm"]:r for r in verified["evaluation"]}

    def rate(key, bank=confirm):
        row = bank[key]
        return f"{row['success']}/{row['n']}"

    def suffix(objective,mode):
        rows = [r for r in replans if r["objective"]==objective and r["mode"]==mode]
        return f"{sum(bool(r['native_hit']) for r in rows)}/{len(rows)}"

    def margin(objective):
        rows = [float(r["margin"]) for r in rankings if r["margin"] and r["objective"]==objective]
        return f"{sum(r<0 for r in rows)}/{len(rows)}"

    def numeric_ratio(prefix):
        values = [abs(float(r["value"])/float(r["reference"])-1) for r in mesh
                  if r["case"].startswith(prefix) and int(r["intervals"])==64]
        return f"{min(values):.2%} to {max(values):.2%}"

    def maximum(rows, key):
        return max(float(r[key]) for r in rows)

    def local_slack():
        return min(float(r["oracle_slack"]) for r in derivative if r["oracle_slack"])

    pend = locked["finalists"]["pendulum"]
    acro = locked["finalists"]["acrobot"]
    p = [
        ("Confirmation",f"Pendulum v3 QR reached {rate('pendulum-v3-qr')} on fit 0 and "
         f"{rate('pendulum-v3-qr-fit1')} on fit 1. The selected {pend} reached "
         f"{rate(pend)} and {rate(pend+'-fit1')}. Joint learned TMC reached {rate('pendulum-joint')} "
         f"against {rate('pendulum-radial')} for the prescribed radial path."),
        ("Optimization",f"In development, projected joint descent reached {rate('pendulum-joint',dev)}, "
         f"L-BFGS-B reached {rate('pendulum-lbfgsb',dev)}, anchored projection reached {rate('pendulum-metric',dev)}, "
         f"and warm multistart reached {rate('pendulum-warm',dev)}. These short runs share a cap on objective calls. "
         "Their realized runtime and backward-pass workload differ. The separate selection bank "
         "determined which arm advanced."),
        ("Quadrature",f"On fixed smooth chart curves, 64-interval energy errors were {numeric_ratio('pendulum')} "
         "for the initial Pendulum probe and "+numeric_ratio("acrobot")+" relative to the 16-point "
         "derivative reference for the Acrobot extensions. The Acrobot reference itself warrants refinement. "
         "Part III Example 1.5 reproduced the expected fourfold decrease in energy gap per mesh doubling. "
         "Quadrature convergence on a fixed curve leaves path-search accuracy to a separate check."),
        ("Sampled theory checks",f"The worst sampled Pendulum oracle terminal slack under the learned gain was "
         f"{local_slack():.3g}. There were {sum(int(r['terminal_decrease_failures']) for r in transfer)} "
         "failed terminal-decrease checks in the feedback transfer grid. Refer to the CSV for per-radius results. "
         "The negative slack precludes using this candidate terminal design as a local certificate."),
    ]
    a = [
        ("Confirmation",f"Acrobot v2 QR reached {rate('acrobot-v2-qr')} on the same fit and resets on which v3 QR reached "
         f"{rate('acrobot-v3-qr')}. The native comparator reached {rate('acrobot-native-witness')}. "
         f"Selected {acro} reached {rate(acro)} on fit 0 and {rate(acro+'-fit1')} on fit 1."),
        ("Which v3 changes mattered",f"On four development resets v3 QR reached {rate('acrobot-v3-qr',dev)}. "
         f"Reverting the cost group reached {rate('acrobot-v3-minus-cost',dev)}, the horizon/basis group "
         f"reached {rate('acrobot-v3-minus-basis',dev)}, and the search group reached "
         f"{rate('acrobot-v3-minus-search',dev)}. This small leave-one-group-out screen leaves interactions unresolved."),
        ("Objective alignment",f"Among libraries with a successful and a failed native plan, the objective preferred "
         f"a failure in {margin('qr')} QR, {margin('qr_masked')} termination-masked QR, "
         f"{margin('qr_goalset')} visited-goal-reference QR, {margin('radial')} radial and "
         f"{margin('profiled')} locally profiled comparisons. Counts include multiple horizons and models on the same witnesses."),
        ("Suffix access",f"Injected native suffixes achieved {suffix('quadratic','injected')} under QR and "
         f"{suffix('intrinsic','injected')} under intrinsic. Native replay reached "
         f"{suffix('intrinsic','native-replay')}. Each score concerns a plan replayed from a verified historical witness state."),
        ("Oracle check",f"Native one-step maximum observation error was {oracle['acrobot']['one_step_max']:.3g} "
         f"for Acrobot and {oracle['pendulum']['one_step_max']:.3g} for Pendulum. "
         "Acrobot interior torque behavior depends on the extension between measured native actions."),
    ]
    if (root/"mesh-fixed-curve.csv").exists():
        fixed = read_csv(root/"mesh-fixed-curve.csv")
        uniform = [r for r in fixed if r["mode"]=="uniform" and r["intervals"]=="64"]
        adaptive = [r for r in fixed if r["mode"]=="adaptive"]
        worst = maximum(uniform,"relative_energy_error")
        fd = maximum(fixed,"directional_fd_error")
        k = sum(float(r["setup_ms"])+float(r["value_gradient_ms"]) < float(u["value_gradient_ms"])
                for r,u in zip(adaptive,uniform))
        p.insert(3,("Accuracy gates",f"The larger Pendulum probe had up to {worst:.1%} error at 64 chord "
                    f"intervals, exceeding the 1% target. Float64 directional derivative error peaked at {fd:.2g}. "
                    f"Adaptive grids used 25–29 intervals and saved total setup-plus-evaluation time on {k}/{len(adaptive)} paths."))
    if (root/"acrobot-quadrature-reference.csv").exists():
        dense = read_csv(root/"acrobot-quadrature-reference.csv")
        late = {(r["dynamics"],r["subdivision"]):float(r["energy"]) for r in dense}
        error = [abs(late[k,"16"]/late[k,"64"]-1) for k in ("learned","interpolated","oracle")]
        a.insert(3,("Quadrature limit",f"Changing the high-order Acrobot integration from 16 to 64 subdivisions per "
                 f"path cell changed estimated energy by {min(error):.0%} to {max(error):.0%} relative to the "
                 "64-subdivision result. These paths fail the numerical accuracy gate."))
    if (root/"speed-feasibility"/"result.json").exists():
        speed = read_json(root/"speed-feasibility"/"result.json")
        if speed["complete"]:
            guard = next(r for r in speed["arms"] if r["arm"].endswith("-speed-guard"))
            unguarded = next(r for r in speed["arms"] if r["arm"]==acro)
            a.insert(3,("Speed guard",f"The sampled guard reduced excess-speed solves from "
                      f"{unguarded['excess_solves']} to {guard['excess_solves']}. Success was "
                      f"{unguarded['success']}/{unguarded['n']} without the guard and "
                      f"{guard['success']}/{guard['n']} with it. There were {guard['failures']} hard failures."))
    findings = [
        ("Pendulum","Retain v3 QR as the baseline and the radial arm as a diagnostic control. "
         "A future smooth-solver study can use the observed projected stationarity and equal-time comparisons "
         "to decide whether to spend additional effort profiling paths. Terminal slack should be checked under a "
         "candidate terminal design before invoking local closed-loop guarantees."),
        ("Acrobot","Retain v3 QR as the learned baseline and native energy pumping as the task-informed comparator. "
         "Prioritize goal alignment and the treatment of successful suffixes before a larger relaxed-intrinsic search. "
         "Treat the continuous torque extension as a modeling choice with explicit endpoint verification."),
        ("Budget and gate",f"The eight-worker campaign verified {verified['episodes']['evaluation']} paired confirmation "
         f"episodes after {verified['episodes']['development']} development and {verified['episodes']['selection']} "
         f"selection episodes. The last episode record landed after {verified['latest_record_seconds']/60:.1f} min. "
         "The full RL commands and approval sequence are in docs/validation/gymnasium/FIDELITY.md."),
    ]
    # Display locked fit-0 comparisons by plant, with distinct colors for
    # the source of dynamics or task knowledge.
    comparison, axes = plt.subplots(1,2,figsize=(8.6,4.6),sharex=True,layout="constrained")
    for system, ax in zip(("pendulum","acrobot"),axes):
        rows = [r for r in verified["evaluation"] if r["arm"].startswith(system+"-") and r["fit"]==0]
        labels = [r["arm"].removeprefix(system+"-") for r in rows]
        palette = {"learned":"#087673","oracle":"#c18634","native comparator":"#647c94"}
        ax.barh(labels,[100*r["success"]/r["n"] for r in rows],color=[palette[r["family"]] for r in rows])
        ax.invert_yaxis()
        ax.set(xlim=(0,100),xlabel="Native success (%)",title=system.capitalize())
        ax.grid(axis="x",alpha=.3)
        ax.set_axisbelow(True)
    comparison.savefig(root/"confirmed-success.png",dpi=160)
    plt.close(comparison)
    sections = [("Pendulum",p),("Acrobot",a),("Recommendations",findings)]
    text = ["# Pendulum and Acrobot fidelity findings",""]
    for title, rows in sections:
        text += [f"## {title}","",*[f"- **{label}.** {body}" for label,body in rows],""]
    (root/"FINDINGS.md").write_text("\n".join(text))
    with PdfPages(root/"FIDELITY_FINDINGS.pdf",metadata={"Title":"Pendulum and Acrobot fidelity findings",
                                                        "CreationDate":None,"ModDate":None}) as pdf:
        for title, rows in sections:
            fig = plt.figure(figsize=(8.25,11.7),facecolor="#fcfdfe")
            fig.text(.09,.954,"TMC  /  TWO-SYSTEM FIDELITY STUDY",color="#087673",size=11,weight="bold")
            fig.text(.09,.907,title,color="#15344f",size=27,weight="bold")
            y = .856
            for label,body in rows:
                formatted = fill(body,98)
                fig.text(.09,y,label,weight="bold",size=12,color="#087673",va="top")
                fig.text(.09,y-.026,formatted,size=10.5,color="#15344f",va="top",linespacing=1.45)
                y -= .056 + .018*len(formatted.splitlines())
            if title=="Acrobot" and y<.26:
                pdf.savefig(fig)
                plt.close(fig)
                fig = plt.figure(figsize=(8.25,11.7),facecolor="#fcfdfe")
                fig.text(.09,.92,"Acrobot witness rankings",color="#15344f",size=24,weight="bold")
                fig.text(.09,.86,"Negative margins indicate that a failed plan scored better.",size=11,color="#15344f")
                y = .79
            images = {"Pendulum":"quadrature.png","Acrobot":"witness-margin.png",
                      "Recommendations":"confirmed-success.png"}
            ax = fig.add_axes((.09,.06,.82,max(.10,y-.08)))
            ax.imshow(plt.imread(root/images[title]))
            ax.axis("off")
            pdf.savefig(fig)
            plt.close(fig)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output",type=Path)
    generate(parser.parse_args().output)
