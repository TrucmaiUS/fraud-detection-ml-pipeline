"""Purposeful static figures built only from published aggregate evidence."""

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from analysis.common import NUMERIC

COLORS = ["#247a94", "#c55b35"]
UNITS = {"handshake_ms":"Milliseconds", "scan_duration_ms":"Milliseconds", "session_duration_s":"Seconds",
         "retry_count":"Count", "visible_network_count":"Count", "process_count":"Count", "hour_of_day":"Hour",
         "sensor_consistency":"Consistency (unspecified scale)", "battery_level":"Battery level (source scale)",
         "storage_free_ratio":"Ratio", "ram_used_ratio":"Ratio", "step_ratio":"Ratio"}


def charts(directory):
    directory = Path(directory)
    audit = json.loads((directory/"audit.json").read_text())
    splits = json.loads((directory/"splits.json").read_text())
    output = directory/"figures"
    output.mkdir(exist_ok=True)
    plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                         "figure.facecolor": "white", "axes.titlesize": 10})

    def save(fig, name):
        fig.savefig(output/f"{name}.png", dpi=150, bbox_inches="tight", metadata={"Software": "Matplotlib"})
        plt.close(fig)

    fig, axes = plt.subplots(5, 3, figsize=(13,16), constrained_layout=True)
    for name, ax in zip(NUMERIC, axes.flat):
        h = audit["histograms"][name]
        edges = np.array(h["edges"])
        for label in (0, 1):
            counts = np.array(h[f"label{label}"])
            ax.stairs(counts/counts.sum(), edges, color=COLORS[label], label=f"label {label}")
        ax.set(title=name, ylabel="Fraction per bin", xlabel=UNITS.get(name,"Value (unspecified units)"))
    axes[0,0].legend()
    fig.suptitle("Structured fields: class-conditional histograms\nEach class normalized separately; missing values excluded; bins cover full training range", fontsize=13)
    save(fig, "structured_distributions")

    fig, axes = plt.subplots(1,2,figsize=(13,5), constrained_layout=True)
    for prefix, ax, title in zip(("sensor_present:", "permission:"), axes, ("Sensor presence", "Permission presence")):
        names = sorted(name for name in audit["train"]["categorical"] if name.startswith(prefix))
        x = np.arange(len(names))
        for label in (0,1):
            shares = []
            for name in names:
                by = audit["train"]["categorical"][name]["by_class"]
                column = "positive" if label else "negative"
                numerator = sum(v[column] for key,v in by.items() if float(key)==1)
                denominator = sum(v[column] for v in by.values())
                shares.append(numerator/denominator)
            ax.bar(x+(label-.5)*.36, shares, .36, label=f"label {label}", color=COLORS[label])
        ax.set(title=title, ylabel="Fraction of class sessions", ylim=(0,1))
        ax.set_xticks(x, [n.removeprefix(prefix) for n in names], rotation=50, ha="right")
        ax.legend()
    fig.suptitle("Raw-field coverage describes associations; absence is not a fraud rule", fontsize=13)
    save(fig, "raw_coverage")

    fig, axes = plt.subplots(1,2,figsize=(13,5), constrained_layout=True)
    for key, prefix, ax in zip(("sensor_cooccurrence", "permission_cooccurrence"), ("sensor_present:","permission:"),axes):
        matrix = pd.DataFrame(audit["train"][key]["jaccard"]).sort_index().sort_index(axis=1)
        im = ax.imshow(matrix, vmin=0,vmax=1,cmap="Blues")
        labels = [n.removeprefix(prefix) for n in matrix.index]
        ax.set_xticks(range(len(labels)),labels,rotation=55,ha="right")
        ax.set_yticks(range(len(labels)),labels)
        ax.set_title(key.replace("_", " "))
        fig.colorbar(im, ax=ax, label="Jaccard: intersection / union", shrink=.7)
    save(fig, "cooccurrence")

    fig, axes = plt.subplots(1,3,figsize=(14,4), constrained_layout=True)
    for dataset, color in zip(("train","stream"),COLORS):
        temporal = audit[dataset]["temporal"]
        for key, ax, title in zip(("utc_hour","hour_of_day"),axes[:2],("UTC hour from event_ts","Structured hour_of_day")):
            counts = temporal[key]["counts"]
            pairs = sorted((float(k),v) for k,v in counts.items() if k != "<missing>")
            x = np.array([k for k,v in pairs])
            y = np.array([v for k,v in pairs],dtype=float)
            ax.plot(x,y/y.sum(),label=dataset,color=color)
            ax.set(title=title,xlabel="Hour",ylabel="Session fraction",xticks=range(0,24,4))
        counts = temporal["offset_modulo24_counts"]
        x = np.array(sorted(float(k) for k in counts))
        y = np.array([counts[str(v)] for v in x],dtype=float)
        axes[2].plot(x,y/y.sum(),label=dataset,color=color)
    axes[2].set(title="(structured hour - UTC hour) mod 24",xlabel="Descriptive offset (hours)",ylabel="Session fraction")
    axes[0].legend()
    fig.suptitle("Separate temporal sources: offset is descriptive, with no timezone or spoofing interpretation",fontsize=12)
    save(fig, "temporal_provenance")

    fig, axes = plt.subplots(1,2,figsize=(13,4.5), constrained_layout=True)
    counts = audit["accounts"]["top_positive_account_counts_ranked"][:6]+[audit["accounts"]["outside_top6_positives"]]
    axes[0].bar(range(7),counts,color=[COLORS[1]]*6+[COLORS[0]])
    axes[0].set_xticks(range(7),[f"Rank {i}" for i in range(1,7)]+["Other 134"],rotation=35)
    axes[0].set(title="Positive-session concentration",ylabel="Positive sessions",xlabel="Anonymous rank; other accounts combined")
    names = ["handshake_ms", "sensor_consistency", "noise_a", "noise_b", "noise_c", "ua_major"]
    values = [audit["train"]["dependence"][n]["between_account_variance_fraction"] for n in names]
    axes[1].barh(names, values,color=COLORS[0])
    axes[1].set(title="Between-account share of observed variance",xlabel="1 - within-account SS / total SS",xlim=(0,1))
    fig.suptitle("Session imbalance and limited independent positive-account diversity are different problems",fontsize=12)
    save(fig, "account_dependence")

    fig, ax = plt.subplots(figsize=(11,9),constrained_layout=True)
    columns = list(NUMERIC)+["sensor_count","permission_count","ua_major","utc_hour"]
    matrix = pd.DataFrame(audit["train"]["spearman"]).loc[columns,columns]
    im=ax.imshow(matrix,vmin=-1,vmax=1,cmap="RdBu_r")
    ax.set_xticks(range(len(columns)),columns,rotation=60,ha="right",fontsize=7)
    ax.set_yticks(range(len(columns)),columns,fontsize=7)
    ax.set_title("Training Spearman redundancy (pairwise finite observations; no feature selection)")
    fig.colorbar(im,ax=ax,label="Spearman rho")
    save(fig,"relationships")

    fig, axes = plt.subplots(2,2,figsize=(12,7),constrained_layout=True)
    for name,ax in zip(("noise_a","sensor_consistency","handshake_ms","process_count"),axes.flat):
        h=audit["histograms"][name]
        for dataset,color in zip(("train","stream"),COLORS):
            counts=np.array(h[dataset],dtype=float)
            denominator=audit[dataset]["numeric"][name]["all"]["finite"]
            ax.stairs(counts/denominator, h["edges"],label=dataset,color=color)
        ax.set(title=name,xlabel=UNITS.get(name,"Value (unspecified units)"),ylabel="Fraction per bin")
    axes[0,0].legend()
    fig.suptitle("Train-stream input differences (training-range bins; tails outside range are tabulated)\nDescriptive only, no stream labels or causal attribution",fontsize=12)
    save(fig,"train_stream")

    fig, axes=plt.subplots(1,2,figsize=(14,5),constrained_layout=True)
    records=splits["candidates"]
    labels=[f'{r["split"]}/{r["fold"]}' for r in records]
    values=[r["validation"]["prevalence"] for r in records]
    axes[0].bar(range(len(values)),values,color=[COLORS[0] if r["account_overlap"]==0 else COLORS[1] for r in records])
    positives=audit["integrity"]["train"]["labels"]["1"]
    total=audit["integrity"]["train"]["logical_records"]
    axes[0].axhline(positives/total,color="black",lw=1,ls="--",label="Overall prevalence")
    axes[0].set_xticks(range(len(values)),labels,rotation=70,ha="right",fontsize=7)
    axes[0].set(title="Validation prevalence; orange indicates account overlap",ylabel="Positive fraction")
    axes[0].legend()
    selected=[r for r in records if r["split"] in ("S02","S03","S08")]
    x=np.arange(len(selected))
    axes[1].bar(x,[r["validation"]["positive_heavy_accounts_present"] for r in selected],color=COLORS[1])
    axes[1].set_xticks(x,[f'{r["split"]}/{r["fold"]}' for r in selected],rotation=50,ha="right")
    axes[1].set(title="Heavy positive accounts in validation",ylabel="Account count",yticks=range(7))
    save(fig,"split_composition")
    print("Aggregate figures:", len(list(output.glob("*.png"))))


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",default="reports/phase1")
    charts(parser.parse_args().out)
