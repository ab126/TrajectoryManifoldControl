"""Audit and illustrate the December 15 full Gymnasium policy-search runs."""
import csv
import json
from collections import Counter
from pathlib import Path
from textwrap import fill

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
import numpy as np

from scripts.gymnasium_policy_search import fingerprint
from scripts.gymnasium_study import digest

BASE = Path("saves/gymnasium-policy-search-full-v3/full")
TPE = BASE.parent.with_name(BASE.parent.name + "-tpe")
ARCHIVE = Path("saves/gymnasium-extension-full-v3-all/full")
OUT = Path("docs/validation/gymnasium")
METHODS = ("tmc_quadratic", "tmc_intrinsic")
ARMS = ("default", "random-global", "random-individual", "tpe-global", "tpe-individual")
LABEL = ("Default", "Random global", "Random local", "TPE global", "TPE local")
NAVY, TEAL, GOLD = "#16324b", "#00796b", "#ab591d"
COLORS = [NAVY, "#80b4ce", "#2874a6", "#d68946", TEAL]


def read(path):
    return json.loads(path.read_text())


def audit():
    baseline, adaptive = [read(p/"manifest.json") for p in (BASE, TPE)]
    assert adaptive["design"]["baseline_run_id"] == baseline["run_id"]
    assert read(TPE/"complete.json")["run_id"] == adaptive["run_id"]
    banks = [m["design"]["seeds"] for m in (baseline, adaptive)]
    assert banks[0]["tuning"] == banks[1]["tuning"]
    assert len(set(banks[0]["tuning"] + sum([b["validation"]+b["test"] for b in banks], []))) == 88
    counts, tests = [], {}
    for path, m in zip((BASE, TPE), (baseline, adaptive)):
        assert fingerprint(m["design"]) == m["run_id"]
        lock = path/"selected.json"
        assert read(lock)["run_id"] == m["run_id"]
        resets, splits = {}, Counter()
        for file in (path/"episodes").glob("*/*/*/*/*.json"):
            obj, name, config, split, filename = file.relative_to(path/"episodes").parts
            seed = int(Path(filename).stem)
            assert seed in m["design"]["seeds"][split]
            assert file.stat().st_mtime >= (path/"manifest.json").stat().st_mtime
            splits[split] += 1
            if split != "test":
                continue
            assert file.stat().st_mtime >= lock.stat().st_mtime
            row = read(file)
            assert (row["objective"], row["system"], row["config_id"], row["seed"], row["split"],
                    row["run_id"]) == (obj, name, config, seed, split, m["run_id"])
            assert resets.setdefault((name, seed), row["reset_id"]) == row["reset_id"]
            if path == TPE:
                tests[obj, name, config, seed] = row["metrics"]
        assert len(resets) == 360
        counts.append(splits)
    progress = read(TPE/"progress.json")
    assert progress["stage"] == "complete"
    assert all(progress["new_rows"][k] == v for k, v in counts[1].items())
    assert sum(s["complete"] for s in progress["studies"].values()) == 100
    configs = read(TPE/"configs.json")
    with (TPE/"test-summary.csv").open() as stream:
        summary = {(r["objective"],r["system"],r["arm"]): r for r in csv.DictReader(stream)}
    assert len(summary) == len(configs) == 120
    series, used = {}, set()
    for key, row in summary.items():
        obj, name, arm = key
        cfg = configs["/".join(key)]
        keys = [(obj,name,cfg["config_id"],s) for s in banks[1]["test"]]
        used.update(keys)
        series[key] = [tests[k] for k in keys]
        assert row["checkpoint_sha256"] == cfg["checkpoint"]["sha256"] == digest(Path(cfg["checkpoint"]["path"]))
        for metric in ("success","time_steps","normalized_tracking","input_effort","violations","fallback_fraction"):
            assert np.isclose(np.mean([m[metric] for m in series[key]]), float(row[metric]))
    assert used == set(tests)
    print("Verified", counts, "warm", progress["new_rows"]["warm"])
    return baseline["design"]["systems"], summary, configs, series


def page(title, subtitle, number):
    fig = plt.figure(figsize=(10, 11.7))
    fig.text(.065,.952,"TRAJECTORY MANIFOLD CONTROL    /    GYMNASIUM                                      EPISODE POLICY SEARCH    •    15 DEC 2026",
             color=TEAL, size=10, weight="bold")
    fig.text(.065,.898,title,color=NAVY,size=23,weight="bold")
    fig.text(.065,.866,subtitle,color=NAVY,size=11)
    fig.text(.065,.037,"STORMTROOPER     /     2be10199     •     FROZEN DYNAMICS",color=TEAL,size=9)
    fig.text(.92,.037,str(number),color=NAVY,size=10)
    return fig


def grid(fig, bounds, columns, rows, widths=None, size=9):
    ax = fig.add_axes(bounds)
    ax.axis("off")
    tab = ax.table(cellText=rows, colLabels=columns, cellLoc="center", colWidths=widths, bbox=[0,0,1,1])
    tab.auto_set_font_size(False)
    tab.set_fontsize(size)
    for (i,j), cell in tab.get_celld().items():
        cell.set_facecolor(NAVY if i == 0 else "#e7f2f3" if i%2 else "#f5f8fa")
        cell.set_edgecolor("white")
        cell.set_text_props(color="white" if i == 0 else NAVY, weight="bold" if i == 0 or j == 0 else "normal")


def paragraph(fig, y, title, text):
    fig.text(.065,y,title,color=TEAL,weight="bold",size=12,va="top")
    fig.text(.065,y-.026,fill(text,111),color=NAVY,va="top",size=10.5,linespacing=1.35)


def save(pdf, fig):
    pdf.savefig(fig)
    plt.close(fig)


def main():
    systems, results, configs, series = audit()
    names = list(systems)
    winners = read(TPE/"selected.json")["winners"]
    def hits(obj, name, arm):
        return sum(m["success"] for m in series[obj,name,arm])

    with PdfPages(OUT/"POLICY_SEARCH_RESULTS.pdf",metadata={"Title":"TMC episode policy search", "CreationDate":None}) as pdf:
        fig = page("What changed after tuning?", "12 systems   /   30 paired test resets per system   /   360 outcomes per objective and policy", 1)
        for i, obj in enumerate(METHODS):
            ax = fig.add_axes([.12+i*.445,.61,.37,.19])
            values = [sum(hits(obj,n,a) for n in names) for a in ARMS]
            bars = ax.bar(range(5),values,color=COLORS)
            ax.bar_label(bars,padding=3)
            ax.set(ylim=(0,120),xticks=range(5),xticklabels=["Base","RG","RL","TG","TL"],title=("Quadratic chord (QR)","Intrinsic")[i])
            ax.spines[["top","right"]].set_visible(False)
            ax.set_ylabel("Successful episodes")
        grid(fig,[.065,.38,.87,.17],["Policy","QR hits","QR time / cap","QR error","Intrinsic hits","Time / cap","Error"],
             [[LABEL[j]]+[v for obj in METHODS for v in [
                 sum(hits(obj,n,a) for n in names),
                 *[f"{np.mean([float(results[obj,n,a][k]) for n in names]):.3f}" for k in ("normalized_time","normalized_tracking")]]]
              for j,a in enumerate(ARMS)])
        paragraph(fig,.34,"Where the gains came from",
                  "Local TPE raised QR success from 89 to 98. All nine extra hits came from Swimmer. Intrinsic rose from 73 to 79, with three extra hits each on Mountain Car and Swimmer. Local random search tied TPE on QR and finished two hits behind on intrinsic.")
        paragraph(fig,.215,"What the comparison measures",
                  "RG and RL use random proposals. TG and TL use the combined random and TPE pool. G means a shared global choice and L means a local choice for each system. The adaptive runner reselected both pools on the same fresh validation bank. Each comparison uses the same 30 test resets within a system.")
        paragraph(fig,.102,"Tree-structured Parzen Estimator (TPE)",
                  "Optuna proposes new settings using models of settings from better-scoring and worse-scoring trials.")
        save(pdf,fig)
        fig = page("What the runners reused", "The random run took about 10 minutes. Adaptive tuning and confirmation took another 8 minutes.",2)
        grid(fig,[.065,.71,.87,.11],["Run","Tuning","Validation","Test","New episodes","Reused tuning"],
             [["Random","2,304","5,328","1,770","9,402","0"],["Adaptive","2,600","2,784","2,220","7,604","2,240"]])
        paragraph(fig,.67,"Why the jobs finished quickly",
                  "Both searches used frozen fit-0 models and eight CPU workers. Random search evaluated 24 proposals per objective on four tuning seeds. TPE imported compatible scores and added 25 shared and 25 distributed proposals per objective. Each effective configuration ran once per system, objective, split and seed. Multiple policies can select the same configuration.")
        paragraph(fig,.515,"What the v3 label means",
                  "Ten plants use the v3 archive’s model weights. Mountain Car and Reacher use the legacy archive. The runner loads standard full-profile planner settings and varies horizon and input weight. The original v3 campaign used plant-specific settings, three fits and a 10 × 10 coverage grid. Its 900 outcomes per controller provide historical context only.")
        paragraph(fig,.37,"Independent tests",
                  "Random test seeds 1302000–1302029 produced 90 / 101 / 100 QR hits and 64 / 61 / 65 intrinsic hits for default / global / local. The adaptive run used validation seeds 2500000–2500011 and test seeds 2501000–2501029. All remaining pages use that second test bank for paired results.")
        paragraph(fig,.225,"Reading the plant pages",
                  "H is the horizon and R is the normalized input cost coefficient. Time is mean steps to confirmation, charging failures the full cap. Error is normalized tracking. Effort sums squared applied inputs. Viol. counts hard failures. Fallback is the average episode fraction. Latency is pooled p95 search time. Curves show cumulative confirmed successes.")
        save(pdf,fig)
        other_changes = []
        for index,name in enumerate(names,3):
            system = systems[name]
            archive = ARCHIVE/name
            old = read(archive/"gymnasium_tmc_settings.json") if archive.is_dir() else None
            if old:
                with (archive/"episodes.csv").open() as stream:
                    history = list(csv.DictReader(stream))
            fig = page(system["environment"], f"Paired confirmation    /    {name}    /    {system['score']['time_limit']} steps maximum",index)
            rows, changes = [], []
            for i,obj in enumerate(METHODS):
                ax = fig.add_axes([.115+.445*i,.62,.36,.19])
                base = system["baseline"][obj]
                if old:
                    prior = old["planner"][obj]
                    assert old["weights"] == system["state_weights"]
                    displayed = {"horizon","knots","action_weight","terminal_factor","population","iterations","replan","mesh"}
                    changes_text = ", ".join(f"{k} {v} → {base[k]}" for k,v in prior.items()
                                             if k not in displayed and v != base[k])
                    if changes_text:
                        other_changes.append([name, ("QR","Intrinsic")[i], fill(changes_text, 85)])
                    past = [int(r["success"]) for r in history if r["method"]==obj]
                    assert len(past)==900
                    assert digest(archive/"fit-0/transition.pt")==results[obj,name,"default"]["checkpoint_sha256"]
                    changes.append([("QR","Intrinsic")[i],f"{sum(past)}/900"]+
                                   [f"{prior[k]} → {base[k]}" if prior[k]!=base[k] else str(base[k])
                                    for k in ("horizon","knots","action_weight","terminal_factor","population","iterations","replan","mesh")])
                for j,arm in enumerate(ARMS):
                    r = results[obj,name,arm]
                    episodes = series[obj,name,arm]
                    steps = sorted(m["success_step"] for m in episodes if m["success"])
                    ax.step([0,*steps,system["score"]["time_limit"]],[0,*range(1,len(steps)+1),len(steps)],
                            where="post",color=COLORS[j],label=LABEL[j],lw=2,ls=["-",":","--","-.", "-"][j])
                    rows.append([("QR","Intrinsic")[i],LABEL[j],r["horizon"],f"{float(r['input_weight']):.3g}",len(steps),
                                 *[f"{float(r[k]):.3g}" for k in ("time_steps","normalized_tracking","input_effort")],
                                 sum(m["violations"] for m in episodes),f"{float(r['fallback_fraction']):.1%}",
                                 f"{float(r['pooled_p95_solve_ms']):.2f}"])
                ax.set(ylim=(-1,31),xlim=(0,system["score"]["time_limit"]),xlabel="Simulator step",title=("QR","Intrinsic")[i])
                ax.set_ylabel("Confirmed / 30")
                ax.grid(alpha=.18)
                if i==0:
                    fig.legend(*ax.get_legend_handles_labels(),loc="center",bbox_to_anchor=(.5,.553),ncol=5,frameon=False,fontsize=9)
            grid(fig,[.05,.30,.90,.23],["Loss","Policy","H","R","Hits","Time","Error","Effort","Viol.","Fallback","p95 ms"],rows,
                 [.095,.15,.05,.105,.055,.075,.075,.095,.07,.115,.115],8.5)
            if old:
                fig.text(.065,.265,"Archived v3 → search default    /    single values indicate matching settings",color=TEAL,size=11,weight="bold")
                grid(fig,[.05,.165,.9,.08],["Loss","v3 hits","H","Knots","R","Terminal","Pop.","Rounds","Stride","Mesh"],changes,size=8)
            else:
                paragraph(fig,.26,"Legacy checkpoint","This system used the earlier Gymnasium model archive. The ten-system v3 coverage campaign excluded this plant.")
            origins = [winners[o][name]["tpe"]["winner"]["origin"] for o in METHODS]
            diffs = [np.array([m["success"] for m in series[o,name,"tpe-individual"]])-np.array(
                [m["success"] for m in series[o,name,"default"]]) for o in METHODS]
            fig.text(.065,.125,"Local TPE versus default    /    paired gains and losses",weight="bold",color=TEAL,size=11)
            for i,d in enumerate(diffs):
                fig.text(.065,.099-.021*i,f"{('QR','Intrinsic')[i]}   •   {sum(d>0)} gains, {sum(d<0)} losses    •    selected proposal came from {origins[i].upper() if origins[i]=='tpe' else 'random search'}",size=10,color=NAVY)
            save(pdf,fig)
        fig = page("Additional planner changes", "Archived v3 → full policy-search default    /    differences beyond the plant tables", 15)
        grid(fig,[.055,.39,.89,.42],["System","Loss","Other settings"],other_changes,[.18,.12,.70],7.6)
        paragraph(fig,.34,"How to interpret Acrobot and Hopper",
                  "Acrobot’s v3 QR achieved 824/900. Its search default shortened the horizon from 25 to 15, cut the input blocks from 25 to 5 and reduced the terminal multiplier from 100 to 4. Hopper’s v3 QR achieved 896/900. In the new bank all 30 Hopper local TPE QR episodes ended with a hard violation. Several planner settings and the evaluation design changed together.")
        paragraph(fig,.18,"Which proposals survived validation",
                  "The local TPE pool selected a random-search proposal on seven QR systems and ten intrinsic systems. It selected a newly proposed point on five QR and two intrinsic systems. Both pools used the same validation and test seeds. The diagonal state weights matched v3 on all ten shared systems.")
        save(pdf,fig)


if __name__ == "__main__":
    main()
