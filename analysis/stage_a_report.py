"""Render accepted Stage A aggregates only; never fit or score an estimator."""

from pathlib import Path
import argparse
import json
import statistics

import matplotlib.pyplot as plt


def generate(directory):
    directory = Path(directory)
    result = json.loads((directory/"results.json").read_text())
    prepared = json.loads((directory/"effective_parameters.json").read_text())
    labels = {"M01": "Dummy", "M02": "Logistic Regression", "M03": "Random Forest", "M04": "HistGradientBoosting", "M08": "MLP"}
    models = list(labels)
    rows = result["rows"]
    if result["status_counts"] != {"PASS": 15, "FAIL": 0, "NOT_RUN": 0, "INCOMPATIBLE": 0}:
        raise ValueError("Incomplete/failed registry: inspect results.json; this comparison requires all fifteen PASS fits")
    warning_count = sum(len(row["warnings"]) for row in rows)
    convergence_warnings = sum(row["convergence"]["convergence_warning"] for row in rows)
    lines = ["# Stage A: controlled model family screening", "",
        "All 15 intended A10 I00/F01 fits completed: **15 PASS, 0 FAIL, 0 NOT RUN, 0 INCOMPATIBLE**. "
        f"Warnings: {warning_count}; fits with convergence warnings: {convergence_warnings}. Exact saved S03 partitions, A9 production extraction "
        "and model-specific preprocessing were used. Phase 3 remains **IN PROGRESS**; this is a Stage A review package, "
        "not final model selection or a runnable streaming submission.", "",
        "## Per-fold and aggregate results", "",
        "Average Precision (AP) is primary, ROC-AUC secondary. R@1% means the exact empirical maximum recall "
        "at FPR <= 1% using whole score ties, integer feasibility and the approved threshold tie-break. "
        "It is a descriptive held-out diagnostic; none of its thresholds is a serving threshold.", "",
        "| Candidate | AP mean ± sample SD | ROC-AUC mean ± sample SD | R@1% mean ± sample SD | Three-fold fit wall (s) |",
        "|---|---:|---:|---:|---:|"]
    for model in models:
        aggregate = result["aggregate"][model]
        values = [aggregate[key] for key in ("average_precision", "roc_auc", "recall_at_fpr_le_0.01")]
        format_value = lambda value: f"{value['mean']:.6f} ± {value['sample_sd_ddof1']:.6f}" if value["status"] == "REPORTED" else "NOT_REPORTED"
        total = sum(row["timings"].get("estimator_fit", {}).get("wall_seconds", 0) for row in rows if row["model_id"] == model)
        lines.append(f"| {model} {labels[model]} | " + " | ".join(format_value(v) for v in values) + f" | {total:.3f} |")
    lines += ["", "Means are unweighted across the same three folds. Sample SD uses ddof=1 and is descriptive, "
        "not a confidence interval. All three finite PASS values are required; no failed fold is silently omitted.", "",
        "| Candidate / fold | Status | AP | ROC-AUC | R@1% | FP / negatives | Diagnostic threshold | Fit wall (s) | Iterations | Warnings |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for row in rows:
        if row["status"] != "PASS":
            lines.append(f"| {row['model_id']} / {row['fold']} | {row['status']} | — | — | — | — | — | — | — | {row.get('reason')} |")
            continue
        metrics, conv = row["metrics"], row["convergence"]
        diagnostic = metrics["recall_at_fpr_le_0.01"]
        threshold = diagnostic["threshold"]
        threshold = f"{threshold:.6g}" if isinstance(threshold, (float, int)) else threshold
        iterations = conv.get("n_iter_", "100 trees" if row["model_id"] == "M03" else "—")
        if isinstance(iterations, list): iterations = "/".join(str(n) for n in iterations)
        lines.append(f"| {row['model_id']} / {row['fold']} | PASS | {metrics['average_precision']:.6f} | {metrics['roc_auc']:.6f} | "
            f"{diagnostic['recall']:.6f} | {diagnostic['false_positives']} / {diagnostic['negative']} | {threshold} | "
            f"{row['timings']['estimator_fit']['wall_seconds']:.3f} | {iterations} | {len(row['warnings'])} |")
    lines += ["", "![Per-fold comparison](comparison.png)", "",
        "Each point is one original validation fold; segments show the unweighted mean, not an interval. "
        "LR leads AP on all three folds. Fold 2 has the lowest AP for all four predictive candidates. "
        "HGB has slightly higher ROC-AUC than LR on fold 2 while substantially lower AP, illustrating why "
        "the approved metrics answer different questions. The shared fold difficulty does not identify its cause.", "",
        "| Fold | Train rows / positives / accounts | Validation rows / positives / accounts | Positive-containing validation accounts | Prevalence | FPR step |",
        "|---|---:|---:|---:|---:|---:|"]
    for row in [r for r in rows if r["model_id"] == "M01"]:
        c = row["composition"]
        train, valid = c["train"], c["validation"]
        lines.append(f"| {row['fold']} | {train['sessions']} / {train['positive']} / {train['accounts']} | "
                     f"{valid['sessions']} / {valid['positive']} / {valid['accounts']} | {valid['positive_containing_accounts']} | "
                     f"{valid['positive']/valid['sessions']:.4%} | {1/valid['negative']:.8f} |")
    lines += ["", "The Dummy's constant prior gives AP equal to each validation prevalence, ROC-AUC 0.5 and R@1% 0; "
        "predict-none is the only feasible candidate for its single tied score. Similar positive counts do not imply "
        "equal independent positive-account support (11/19/24). The six dominant positive accounts and only 63 "
        "positives outside them remain major generalization limitations. No subgroup predictive diagnostic was run.", "",
        "## Configuration, convergence and integrity", "",
        "The versioned [A10 configuration](../../../configs/experiments.stage_a.v1.json) fixes one setting per family. "
        "[Complete effective parameters](effective_parameters.json), including defaults and runtime/hardware, were written "
        f"at `{prepared['created_utc_before_predictive_fits']}` before the first classifier fit. LR uses sklearn 1.8 "
        "`l1_ratio=0.0`, C=1, without passing deprecated `penalty`; the full parameter snapshot still contains the "
        "library's default `penalty='deprecated'` sentinel. RF n_jobs=1; HGB has categorical_features=None and "
        "early_stopping=False; MLP early_stopping=False. All applicable seeds are 42. I00 uses no sample/class weights or resampling.", "",
        "LR finished in 43/38/46 iterations without convergence warnings. HGB used the fixed 100 iterations. "
        "MLP stopped in 38/37/37 iterations using its training-loss tolerance/no-improvement rule, below max_iter=200; "
        "its internal validation scores are absent and early_stopping=False. Training minibatch shuffle is not a validation split. "
        "No settings were changed in response to results, and no pilots/retries added predictive fits. "
        "These are end-to-end approach comparisons with A9 model-specific preprocessing; differences cannot be attributed solely to model family.", "",
        "Every fold fits a fresh A9 preprocessor only on its training indices, then separately transforms training and original "
        "validation rows. The predictor boundary excludes IDs, labels, groups and operational metadata. Exact source/config/"
        "runtime/order/assignment bindings, row/account separation and both-class support were verified without regeneration. "
        "All 15 records preserve original partition order, complete score length and unchanged preprocessing state after transform. "
        "Mapped class-1 scores are floating, finite and in [0,1], with no clipping or replacement. "
        "The runner never reads the stream CSV. Invalid fit/output invariants abort a run with an explicit failed fold and remaining NOT_RUN entries.", "",
        "Independent new experiment tests: **41 PASS** (4.27 s), covering class mapping/output validation, constant-score "
        "Dummy, independently specified AP/ROC expectations, exact FPR boundaries/ties/support, complete-fold aggregation "
        "and training-only/frozen-order spies. The accepted 160 feature/analysis tests were not rerun. An additional private "
        "stdlib cross-check recomputes metrics from retained original-order held-out predictions and checks row identities, "
        "class/group support, fingerprints and all 15 private bundle/prediction files. This is not independent external review.", "",
        "Intermediate fold preprocessors/estimators and held-out predictions are retained privately for exact later paired reuse. "
        "The inference-only interface has no fitting/training imports; this is not a final serving artifact or full T08 "
        "final-artifact score parity/round-trip result. No stream replay or hidden-stream metric exists.", "",
        "## Observed cost and remaining-work estimates", "",
        f"Environment: Linux x86-64 / Python {prepared['runtime']['python']} / scikit-learn {prepared['runtime']['scikit-learn']}; "
        f"CPU model `{prepared['hardware_and_cpu_control']['cpu_model']}`. Container quota 1 CPU (`cpu.max=100000 100000`), "
        "OMP/OpenBLAS/MKL/NumExpr limits 1, threadpoolctl limit 1, RF n_jobs=1, sequential fits. "
        "Sixteen logical CPUs are visible but the container quota is one. No serving latency or production SLA is measured.", "",
        f"Measured runner window: **{result['total_run_wall_seconds']:.3f} s**, including binding checks, shared extraction, preprocessing, "
        "fits, validation scoring, metrics, private serialization and per-fold IO. Initial directory creation, Docker/import startup "
        "and final aggregate-result writes are outside this timer. "
        f"Binding verification: {result['setup_timings']['frozen_binding_verification']['wall_seconds']:.3f} s; "
        f"training extraction: {result['setup_timings']['shared_training_extraction']['wall_seconds']:.3f} s. "
        "Estimator-fit time excludes these other phases. Initial first-fold costs and median fold fit costs follow.", "",
        "| Candidate | First fit wall (s) | Median fit wall (s) | Total fit process CPU (s) |",
        "|---|---:|---:|---:|"]
    for model in models:
        fit_rows = [r for r in rows if r["model_id"] == model]
        walls = [r["timings"]["estimator_fit"]["wall_seconds"] for r in fit_rows]
        cpus = sum(r["timings"]["estimator_fit"]["process_cpu_seconds"] for r in fit_rows)
        lines.append(f"| {model} | {walls[0]:.3f} | {statistics.median(walls):.3f} | {cpus:.3f} |")
    selected = [r for r in rows if r["model_id"] in ("M02", "M04")]
    baseline_fit = sum(r["timings"]["estimator_fit"]["wall_seconds"] for r in selected)
    lr_fit = sum(r["timings"]["estimator_fit"]["wall_seconds"] for r in rows if r["model_id"] == "M02")
    hgb_fit = sum(r["timings"]["estimator_fit"]["wall_seconds"] for r in rows if r["model_id"] == "M04")
    lines += ["", "Engineering/setup before the first run is recorded separately in the internal handoff; it is not model compute. "
        f"For proposed LR+HGB, the observed six I00 fits total {baseline_fit:.3f} s. A rough row-count-linear estimate "
        f"for 18 I01–I03 fits is about {baseline_fit*(1+1.2+.21):.1f} s of classifier fitting: weighting ~1×, ROS ~1.20× rows, "
        "RUS ~0.21× rows. This is a planning scale only: weighting may alter optimization, sampling may alter trees, "
        "and preprocessing/IO/engineering/review are excluded. Budget minutes for execution/verification rather than promising these seconds.", "",
        f"Five additional LR ablation variants across three folds would scale to about {5*lr_fit:.2f} s of fit time "
        f"at the current full-feature cost; an optional HGB second family about {5*hgb_fit:.1f} s. Feature removal changes "
        "optimization/dimension, so those are not measured ablation costs. Stage D reuses fitted models; Stage E adds "
        "actual serialization/load/single-record measurements. Neither has been executed or budget-certified here. "
        "Preserve Part 2/3 and engineering/review buffer; no HPO or family expansion is justified by inexpensive fits.", "",
        "## Recommendations for review — not execution approval", "",
        "Recommend **M02 LR + M04 HGB** for I01–I03: LR has the strongest AP on every fold, good ROC-AUC and low cost; "
        "HGB adds a nonlinear tree family with native numeric missing handling, better overall AP/ROC-AUC than RF and lower "
        "fit cost than RF/MLP here. MLP is the strongest alternative by AP (second overall) with smaller AP SD than HGB, "
        "but contributes less family/representation diversity beside LR and costs more than HGB. RF remains a feasible "
        "alternative, not an incompatibility. Screening I00 does not prove a non-shortlisted model cannot benefit from imbalance treatment.", "",
        "Proposed Stage B: balanced training sample weights N/(2*N_class), using original training labels only, mean weight 1; "
        "do not also apply native class_weight. Proposed ROS/RUS minority/majority ratio=0.25, seed42. Fit A9 preprocessing "
        "on original training rows, transform, then weight/resample training representation only. Validation stays original, "
        "unweighted and unresampled. These change the training objective/prior and do not establish calibrated real-world probabilities. "
        "Do not execute without the next authorization.", "",
        "Proposed Stage C: LR as one F00–F05 representative; optional HGB second family only after budget review. "
        "Reuse F01 only for exact model/imbalance/config/fold/seed/preprocessing identity. Remove every dependent value/mask/encoding "
        "for an ablated group. Eligibility must use valid first identity plus substantive sources still represented by retained features, "
        "not removed groups, metadata or imputation. If any original train/validation record loses eligibility, report infeasible "
        "coverage and stop for policy review; never silently drop/change evaluation rows. Accepted aggregates show all training "
        "handshake_ms values observed-valid, and all F00–F05 retain it, so full original coverage is expected from those aggregates; "
        "this is a readiness inference, not an executed predictive ablation.", "",
        "Proposed Stage D: same fitted held-out models with verified blank timestamp, truncated sensor JSON, malformed handshake/retry "
        "patterns; report original/masked recovery coverage and paired metrics/score changes, with matched coverage if needed. "
        "Proposed Stage E: actual shortlist serving/load/size/serialization/round-trip comparison. I04/I05 remain conditional; "
        "F06/subgroup predictive diagnostics remain separately reviewable and unauthorized.", "",
        "## Reproduction and limits", "",
        "From the repository root with the pinned experiment image and supplied train/existing saved S03 inputs:", "",
        "```sh", "make experiment-test", "make stage-a INPUT_DIR=data PRIVATE_DIR=../internal-evidence/phase1 EXPERIMENT_PRIVATE_DIR=../internal-evidence/phase3 STAGE_A_REPORT_DIR=../reproduced-stage-a-results",
        "make stage-a-report STAGE_A_REPORT_DIR=../reproduced-stage-a-results", "```", "",
        "A fresh report directory is mandatory; the runner refuses to overwrite accepted reports. The report target reads aggregates "
        "only and cannot train. Exact per-fold status/configuration/warnings/timings/support and fingerprints are in "
        "[results.json](results.json). No final model/imbalance choice, refit, final artifact, Stage B-E or Phase 4 is authorized by Stage A. "
        "These are development grouped-CV results after label-aware EDA and model-family screening, not untouched-test, "
        "future-time or hidden-stream performance. High synthetic-data AP does not remove account concentration, distribution "
        "shift, calibration or malformed-input reliability uncertainty. Stop for independent review and the user's next authorization.", ""]
    (directory/"review.md").write_text("\n".join(lines), encoding="utf-8")
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    palette = ["#247B8E", "#E7A33E", "#6E64A5"]
    for ax, key, title in [(axes[0], "average_precision", "Average Precision (primary)"), (axes[1], "roc_auc", "ROC-AUC (secondary)")]:
        for i, model in enumerate(models):
            values = [r["metrics"][key] for r in rows if r["model_id"] == model and r["status"] == "PASS"]
            for fold_index, value in enumerate(values):
                ax.scatter(i+(fold_index-1)*.12, value, color=palette[fold_index], s=40,
                           label=f"Fold {fold_index+1}" if i == 0 else None)
            if len(values) == 3: ax.hlines(statistics.mean(values), i-.23, i+.23, color="#273F47", linewidth=2)
        ax.set(xticks=range(len(models)), xticklabels=["Dummy", "LR", "RF", "HGB", "MLP"],
               xlabel="Fixed I00/F01 candidate", ylabel=title, title=title, ylim=(0, 1.04))
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].legend(title="Points: original folds", loc="lower right")
    fig.suptitle("Stage A: same frozen S03 folds; segments are unweighted means (not intervals)")
    fig.tight_layout()
    fig.savefig(directory/"comparison.png", dpi=150)
    plt.close(fig)
    print("Rendered aggregate-only Stage A report and comparison figure")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report-dir", default="reports/phase3/stage_a")
    generate(parser.parse_args().report_dir)
