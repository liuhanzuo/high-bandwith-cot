"""Validate exported evidence and rebuild tables/figures without GPU access."""
import argparse, ast, csv, hashlib, json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT=Path(__file__).resolve().parent
ARMS=["A","B","C","D","E","F","G","B-SCR","G-SCR"]
DESIGNS={
 "A":(1,"standard","expanded"),"B":(2,"independent","compressed"),
 "C":(2,"serial","expanded"),"D":(2,"serial","compressed"),
 "E":(4,"serial","expanded"),"F":(4,"serial","compressed"),
 "G":(4,"independent","compressed"),"B-SCR":(2,"independent","compressed"),
 "G-SCR":(4,"independent","compressed")}
COLORS={"A":"#333333","B":"#0F4D92","C":"#42949E","D":"#9A4D8E",
        "E":"#3775BA","F":"#B64342","G":"#628E39","B-SCR":"#0F4D92","G-SCR":"#B64342"}

def write_csv(name, rows):
    fields=list(dict.fromkeys(k for row in rows for k in row))
    with (ROOT/name).open("w",encoding="utf-8",newline="") as handle:
        writer=csv.DictWriter(handle,fieldnames=fields)
        writer.writeheader();writer.writerows(rows)

def validate():
    manifest=json.loads((ROOT/"provenance/export-manifest.json").read_text(encoding="utf-8"))
    for entry in manifest["files"]:
        data=(ROOT/entry["file"]).read_bytes()
        assert len(data)==entry["bytes"],entry["file"]
        assert hashlib.sha256(data).hexdigest()==entry["sha256"],entry["file"]
    reports={}
    for arm in ARMS:
        report=json.loads((ROOT/"raw"/arm/"report.json").read_text(encoding="utf-8"))
        args=report["args"]
        assert args["steps"]==500 and args["seed"]==0
        assert args["prompts_per_step"]==32 and args["group_size"]==8
        assert args["k"]==DESIGNS[arm][0]
        assert [r["step"] for r in report["history"]]==list(range(1,501)),arm
        assert [r["step"] for r in report["dev_evaluations"]]==list(range(0,501,50)),arm
        for split in ["test_final","test_best_dev"]:
            metric=report[split]
            assert metric["count"]==1319
            assert abs(metric["accuracy"]*1319-round(metric["accuracy"]*1319))<1e-8
        assert report["test_final"]["step"]==500
        best=max(report["dev_evaluations"],key=lambda row:row["accuracy"])
        assert best["step"]==report["best_dev_step"]==report["test_best_dev"]["step"]
        assert all(r["count"]==200 for r in report["dev_evaluations"])
        assert not any(r["skipped"] for r in report["history"]),arm
        if arm.endswith("SCR"):
            hist=report["history"]
            assert report["optimizer_updates"]==sum(r["optimizer_updated"] for r in hist)
            assert report["total_attempted_pairs"]==sum(r["attempted_pairs"] for r in hist)==64000
            assert report["total_parent_pairs"]==sum(r["successful_parent_pairs"] for r in hist)
            assert report["total_successful_triples"]==sum(r["successful_triples"] for r in hist)
            for row in hist:
                assert row["attempted_pairs"]==128
                assert row["optimizer_updated"]==(row["successful_triples"]>0)
                assert row["cross_reward_mean"]==row["successful_triples"]/128
        reports[arm]=report
    for path in (ROOT/"code").rglob("*.py"):
        ast.parse(path.read_text(encoding="utf-8"),filename=str(path))
    print("PASS: file hashes, 9 complete histories, dev-only selection, test counts, SCR credit counts, Python syntax")
    return reports

def table(headers, rows):
    return "\n".join(["| "+" | ".join(headers)+" |",
                      "| "+" | ".join(["---"]*len(headers))+" |"]+
                     ["| "+" | ".join(map(str,row))+" |" for row in rows])

def summarize(reports):
    summary=[];curves=[];dev=[]
    for arm,report in reports.items():
        final,best=report["test_final"],report["test_best_dev"]
        k,writer,reader=DESIGNS[arm]
        updates=(report["optimizer_updates"] if arm.endswith("SCR") else
                 sum(bool(row["informative_rollouts"]) and not row["skipped"] for row in report["history"]))
        row=dict(arm=arm,k=k,writer=writer,reader=reader,
                 objective="cross_product" if arm.endswith("SCR") else "outcome_group_centered",
                 seed=0,sampling_steps=500,optimizer_updates=updates,test_count=1319,
                 final_step=500,final_correct=round(final["accuracy"]*1319),
                 final_accuracy=final["accuracy"],final_mean_forward_steps=final["mean_forward_steps"],
                 final_mean_tokens=final["mean_tokens"],final_tokens_per_step=final["tokens_per_step"],
                 final_unfinished=final["unfinished"],best_dev_step=report["best_dev_step"],
                 best_dev_accuracy=max(r["accuracy"] for r in report["dev_evaluations"]),
                 selected_test_accuracy=best["accuracy"],selected_mean_forward_steps=best["mean_forward_steps"],
                 selected_mean_tokens=best["mean_tokens"],selected_unfinished=best["unfinished"],
                 source_output=report["args"]["output_dir"])
        for key in ["total_attempted_pairs","total_parent_pairs","total_successful_triples"]:
            if key in report:row[key]=report[key]
        summary.append(row)
        curves.extend(dict(arm=arm,**entry) for entry in report["history"])
        dev.extend(dict(arm=arm,**entry) for entry in report["dev_evaluations"])
    (ROOT/"summary.json").write_text(json.dumps(summary,indent=2)+"\n",encoding="utf-8")
    write_csv("summary.csv",summary);write_csv("training.csv",curves);write_csv("dev.csv",dev)
    rows=[[r["arm"],f'{r["k"]} / {r["writer"]} / {r["reader"]}',f'{100*r["final_accuracy"]:.2f}%',
           f'{r["final_mean_forward_steps"]:.2f}',f'{r["final_mean_tokens"]:.2f}',
           f'{100*r["final_unfinished"]:.2f}%'] for r in summary]
    selected=[[r["arm"],r["best_dev_step"],f'{100*r["best_dev_accuracy"]:.2f}%',
               f'{100*r["selected_test_accuracy"]:.2f}%',f'{r["selected_mean_forward_steps"]:.2f}',
               f'{r["selected_mean_tokens"]:.2f}'] for r in summary]
    scr=[[r["arm"],r["sampling_steps"],r["optimizer_updates"],r["total_attempted_pairs"],
          r["total_parent_pairs"],r["total_successful_triples"],
          f'{100*r["total_successful_triples"]/r["total_attempted_pairs"]:.3f}%',
          f'{100*r["total_successful_triples"]/r["total_parent_pairs"]:.2f}%']
         for r in summary if r["arm"].endswith("SCR")]
    text="# Result tables\n\nGenerated from the unchanged per-arm reports by build_results.py.\n\n"
    text+="## Fixed final checkpoint: step 500\n\n"
    text+=table(["Arm","K / writer / reader","Step-500 test accuracy","Mean backbone calls",
                 "Mean tokens","Unfinished"],rows)+"\n\n"
    text+="## Checkpoint selected on the 200-question dev set\n\n"
    text+="Highest dev accuracy; ties keep the earliest checkpoint. Test accuracy is never used for selection. G-SCR step 0 is the SFT initialization.\n\n"
    text+=table(["Arm","Selected step","Dev accuracy","Test accuracy","Mean backbone calls","Mean tokens"],selected)+"\n\n"
    text+="## Recombination signal across the complete run\n\n"
    text+=table(["Arm","Sampling steps","Optimizer updates","Pair attempts","Both parents correct",
                 "All three correct","Triples / attempts","Triples / correct parent pairs"],scr)+"\n\n"
    text+="Conditional child success is measured on on-policy successful-parent pairs, not an independent held-out crossover benchmark. No successful-parent pair means an undefined conditional rate, not zero failure.\n"
    (ROOT/"TABLES.md").write_text(text,encoding="utf-8")
    return summary

def moving(values,window=20):
    values=np.asarray(values,dtype=float)
    return np.asarray([values[max(0,i-window+1):i+1].mean() for i in range(len(values))])

def clean(ax):
    ax.spines[["top","right"]].set_visible(False)
    ax.grid(axis="y",alpha=.16);ax.set_axisbelow(True)

def save(fig,name):
    folder=ROOT/"figures";folder.mkdir(exist_ok=True)
    fig.tight_layout(pad=1.5)
    for extension in ["png","svg"]:
        path=folder/f"{name}.{extension}"
        kwargs={"metadata":{"Date":None}} if extension=="svg" else {}
        fig.savefig(path,dpi=300,bbox_inches="tight",**kwargs)
        if extension=="svg":
            content="\n".join(line.rstrip() for line in path.read_text(encoding="utf-8").splitlines())+"\n"
            with path.open("w",encoding="utf-8",newline="\n") as handle:handle.write(content)
    plt.close(fig)

def figures(reports,summary):
    plt.rcParams.update({"font.family":"sans-serif","font.sans-serif":["Arial","Helvetica","DejaVu Sans"],
        "font.size":11,"axes.titlesize":12,"axes.labelsize":11,"axes.linewidth":1.3,
        "lines.linewidth":2,"svg.fonttype":"none","pdf.fonttype":42,"legend.frameon":False,
        "savefig.facecolor":"white","svg.hashsalt":"GJY-HBC-small-B-20261203"})
    fig,axes=plt.subplots(1,2,figsize=(12,4.4))
    x=np.arange(len(ARMS));colors=[COLORS[a] for a in ARMS]
    bars=axes[0].bar(x,[100*r["final_accuracy"] for r in summary],color=colors,edgecolor="white")
    for bar,arm in zip(bars,ARMS):
        if arm.endswith("SCR"):bar.set_hatch("//")
        axes[0].text(bar.get_x()+bar.get_width()/2,bar.get_height()+1.3,
                     f"{bar.get_height():.1f}",ha="center",fontsize=9)
    axes[0].set(xticks=x,xticklabels=ARMS,ylabel="GSM8K test accuracy (%)",ylim=(0,100),
                title="(a) Fixed checkpoint: RL sampling step 500")
    axes[0].tick_params(axis="x",labelrotation=35)
    for row in summary:
        arm=row["arm"];fwd=row["final_mean_forward_steps"];acc=100*row["final_accuracy"]
        axes[1].scatter(fwd,acc,color=COLORS[arm],s=64,
                        marker="D" if arm.endswith("SCR") else "o")
        axes[1].annotate(arm,(fwd,acc),xytext=(-18,8) if arm=="A" else (5,7),
                         textcoords="offset points",fontsize=10)
    axes[1].set(xlabel="Mean backbone calls / test question",ylabel="GSM8K test accuracy (%)",
                xlim=(0,165),ylim=(0,100),title="(b) Calls versus accuracy (not wall-clock speed)")
    for ax in axes:clean(ax)
    save(fig,"final_results")
    fig,axes=plt.subplots(2,2,figsize=(12,7.3),sharex=True)
    for i,group in enumerate([["A","B","C","D"],["E","F","G"]]):
        for arm in group:
            report=reports[arm];hist=report["history"];evals=report["dev_evaluations"]
            axes[i,0].plot([r["step"] for r in hist],moving([r["reward_mean"] for r in hist]),
                           label=arm,color=COLORS[arm])
            axes[i,1].plot([r["step"] for r in evals],[100*r["accuracy"] for r in evals],
                           label=arm,color=COLORS[arm],marker="o",markersize=3)
        axes[i,0].set(ylabel="Training answer success rate",ylim=(0,1),
                       title=f"({'a' if i==0 else 'c'}) Ordinary RL reward, trailing mean of 20")
        axes[i,1].set(ylabel="Dev accuracy (%)",ylim=(0,100),
                       title=f"({'b' if i==0 else 'd'}) Greedy dev evaluation (200 questions)")
        for ax in axes[i]:clean(ax);ax.legend(ncol=len(group));ax.set_xlim(0,500)
    for ax in axes[1]:ax.set_xlabel("RL sampling step")
    save(fig,"ordinary_training")
    fig,axes=plt.subplots(2,2,figsize=(12,7.3))
    for arm in ["B","B-SCR","G","G-SCR"]:
        rows=reports[arm]["dev_evaluations"]
        axes[0,0].plot([r["step"] for r in rows],[100*r["accuracy"] for r in rows],
                       label=arm,color=COLORS[arm],
                       linestyle="--" if arm.endswith("SCR") else "-",marker="o",markersize=3)
    axes[0,0].set(ylabel="Dev accuracy (%)",ylim=(0,100),title="(a) Same-architecture objective comparisons")
    for arm in ["B-SCR","G-SCR"]:
        hist=reports[arm]["history"];steps=[r["step"] for r in hist];color=COLORS[arm]
        axes[0,1].plot(steps,moving([r["cross_reward_mean"] for r in hist]),label=arm,color=color)
        axes[1,0].plot(steps,np.cumsum([r["optimizer_updated"] for r in hist]),label=arm,color=color)
        xs=[];ys=[]
        for start in range(0,500,20):
            rows=hist[start:start+20];den=sum(r["successful_parent_pairs"] for r in rows)
            xs.append(rows[-1]["step"])
            ys.append(sum(r["successful_triples"] for r in rows)/den if den else np.nan)
        axes[1,1].plot(xs,ys,label=arm,color=color,marker="o",markersize=3)
    axes[0,1].set(ylabel="Triple successes / all pair attempts",ylim=(0,1),
                   title="(b) Actual SCR reward, trailing mean of 20")
    axes[1,0].plot([0,500],[0,500],color="#777777",linestyle=":",label="One update / step")
    axes[1,0].set(ylabel="Cumulative optimizer updates",ylim=(0,520),
                   title="(c) Sampling steps versus parameter updates")
    axes[1,1].set(ylabel="Child success | both parents correct",ylim=(0,1.05),
                   title="(d) On-policy, pooled in 20-step windows")
    for ax in axes.flat:
        clean(ax);ax.legend(fontsize=9);ax.set(xlabel="RL sampling step",xlim=(0,500))
    save(fig,"recombination_training")

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--check-only",action="store_true")
    args=parser.parse_args()
    reports=validate()
    if not args.check_only:
        summary=summarize(reports);figures(reports,summary)
        print("Wrote summary.json, summary.csv, training.csv, dev.csv, TABLES.md and three PNG/SVG figure pairs")

if __name__=="__main__":main()
