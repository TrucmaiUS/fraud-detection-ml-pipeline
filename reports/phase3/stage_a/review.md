# Stage A: controlled model family screening

All 15 intended A10 I00/F01 fits completed: **15 PASS, 0 FAIL, 0 NOT RUN, 0 INCOMPATIBLE**. Warnings: 0; fits with convergence warnings: 0. Exact saved S03 partitions, A9 production extraction and model-specific preprocessing were used. Phase 3 remains **IN PROGRESS**; this is a Stage A review package, not final model selection or a runnable streaming submission.

## Per-fold and aggregate results

Average Precision (AP) is primary, ROC-AUC secondary. R@1% means the exact empirical maximum recall at FPR <= 1% using whole score ties, integer feasibility and the approved threshold tie-break. It is a descriptive held-out diagnostic; none of its thresholds is a serving threshold.

| Candidate | AP mean ± sample SD | ROC-AUC mean ± sample SD | R@1% mean ± sample SD | Three-fold fit wall (s) |
|---|---:|---:|---:|---:|
| M01 Dummy | 0.042040 ± 0.000810 | 0.500000 ± 0.000000 | 0.000000 ± 0.000000 | 0.008 |
| M02 Logistic Regression | 0.894352 ± 0.062468 | 0.983979 ± 0.008796 | 0.838307 ± 0.108751 | 0.234 |
| M03 Random Forest | 0.811787 ± 0.084300 | 0.964480 ± 0.017057 | 0.741406 ± 0.188458 | 9.724 |
| M04 HistGradientBoosting | 0.837885 ± 0.099210 | 0.981005 ± 0.009452 | 0.807547 ± 0.134639 | 4.979 |
| M08 MLP | 0.871397 ± 0.067854 | 0.978041 ± 0.012148 | 0.822830 ± 0.109611 | 6.757 |

Means are unweighted across the same three folds. Sample SD uses ddof=1 and is descriptive, not a confidence interval. All three finite PASS values are required; no failed fold is silently omitted.

| Candidate / fold | Status | AP | ROC-AUC | R@1% | FP / negatives | Diagnostic threshold | Fit wall (s) | Iterations | Warnings |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| M01 / 1 | PASS | 0.041456 | 0.500000 | 0.000000 | 0 / 4925 | +infinity | 0.003 | — | 0 |
| M01 / 2 | PASS | 0.042964 | 0.500000 | 0.000000 | 0 / 4856 | +infinity | 0.002 | — | 0 |
| M01 / 3 | PASS | 0.041699 | 0.500000 | 0.000000 | 0 / 4941 | +infinity | 0.003 | — | 0 |
| M02 / 1 | PASS | 0.958541 | 0.992675 | 0.934272 | 49 / 4925 | 0.418342 | 0.105 | 43 | 0 |
| M02 / 2 | PASS | 0.833761 | 0.975087 | 0.720183 | 45 / 4856 | 0.53503 | 0.067 | 38 | 0 |
| M02 / 3 | PASS | 0.890753 | 0.984176 | 0.860465 | 45 / 4941 | 0.0478628 | 0.062 | 46 | 0 |
| M03 / 1 | PASS | 0.895712 | 0.983868 | 0.915493 | 43 / 4925 | 0.28 | 3.277 | 100 trees | 0 |
| M03 / 2 | PASS | 0.727118 | 0.957786 | 0.541284 | 39 / 4856 | 0.35 | 3.313 | 100 trees | 0 |
| M03 / 3 | PASS | 0.812531 | 0.951785 | 0.767442 | 42 / 4941 | 0.16 | 3.133 | 100 trees | 0 |
| M04 / 1 | PASS | 0.922055 | 0.991767 | 0.924883 | 43 / 4925 | 0.311274 | 1.703 | 100 | 0 |
| M04 / 2 | PASS | 0.728501 | 0.977199 | 0.660550 | 44 / 4856 | 0.223676 | 1.710 | 100 | 0 |
| M04 / 3 | PASS | 0.863100 | 0.974049 | 0.837209 | 49 / 4941 | 0.00289419 | 1.566 | 100 | 0 |
| M08 / 1 | PASS | 0.936359 | 0.989885 | 0.915493 | 44 / 4925 | 0.5255 | 2.267 | 38 | 0 |
| M08 / 2 | PASS | 0.800981 | 0.965610 | 0.701835 | 47 / 4856 | 0.45563 | 2.259 | 37 | 0 |
| M08 / 3 | PASS | 0.876850 | 0.978627 | 0.851163 | 44 / 4941 | 0.00408189 | 2.231 | 37 | 0 |

![Per-fold comparison](comparison.png)

Each point is one original validation fold; segments show the unweighted mean, not an interval. LR leads AP on all three folds. Fold 2 has the lowest AP for all four predictive candidates. HGB has slightly higher ROC-AUC than LR on fold 2 while substantially lower AP, illustrating why the approved metrics answer different questions. The shared fold difficulty does not identify its cause.

| Fold | Train rows / positives / accounts | Validation rows / positives / accounts | Positive-containing validation accounts | Prevalence | FPR step |
|---|---:|---:|---:|---:|---:|
| 1 | 10230 / 433 / 93 | 5138 / 213 / 47 | 11 | 4.1456% | 0.00020305 |
| 2 | 10294 / 428 / 94 | 5074 / 218 / 46 | 19 | 4.2964% | 0.00020593 |
| 3 | 10212 / 431 / 93 | 5156 / 215 / 47 | 24 | 4.1699% | 0.00020239 |

The Dummy's constant prior gives AP equal to each validation prevalence, ROC-AUC 0.5 and R@1% 0; predict-none is the only feasible candidate for its single tied score. Similar positive counts do not imply equal independent positive-account support (11/19/24). The six dominant positive accounts and only 63 positives outside them remain major generalization limitations. No subgroup predictive diagnostic was run.

## Configuration, convergence and integrity

The versioned [A10 configuration](../../../configs/experiments.stage_a.v1.json) fixes one setting per family. [Complete effective parameters](effective_parameters.json), including defaults and runtime/hardware, were written at `2026-12-08T13:10:24.350818+00:00` before the first classifier fit. LR uses sklearn 1.8 `l1_ratio=0.0`, C=1, without passing deprecated `penalty`; the full parameter snapshot still contains the library's default `penalty='deprecated'` sentinel. RF n_jobs=1; HGB has categorical_features=None and early_stopping=False; MLP early_stopping=False. All applicable seeds are 42. I00 uses no sample/class weights or resampling.

LR finished in 43/38/46 iterations without convergence warnings. HGB used the fixed 100 iterations. MLP stopped in 38/37/37 iterations using its training-loss tolerance/no-improvement rule, below max_iter=200; its internal validation scores are absent and early_stopping=False. Training minibatch shuffle is not a validation split. No settings were changed in response to results, and no pilots/retries added predictive fits. These are end-to-end approach comparisons with A9 model-specific preprocessing; differences cannot be attributed solely to model family.

Every fold fits a fresh A9 preprocessor only on its training indices, then separately transforms training and original validation rows. The predictor boundary excludes IDs, labels, groups and operational metadata. Exact source/config/runtime/order/assignment bindings, row/account separation and both-class support were verified without regeneration. All 15 records preserve original partition order, complete score length and unchanged preprocessing state after transform. Mapped class-1 scores are floating, finite and in [0,1], with no clipping or replacement. The runner never reads the stream CSV. Invalid fit/output invariants abort a run with an explicit failed fold and remaining NOT_RUN entries.

Independent new experiment tests: **41 PASS** (4.27 s), covering class mapping/output validation, constant-score Dummy, independently specified AP/ROC expectations, exact FPR boundaries/ties/support, complete-fold aggregation and training-only/frozen-order spies. The accepted 160 feature/analysis tests were not rerun. An additional private stdlib cross-check recomputes metrics from retained original-order held-out predictions and checks row identities, class/group support, fingerprints and all 15 private bundle/prediction files. This is not independent external review.

Intermediate fold preprocessors/estimators and held-out predictions are retained privately for exact later paired reuse. The inference-only interface has no fitting/training imports; this is not a final serving artifact or full T08 final-artifact score parity/round-trip result. No stream replay or hidden-stream metric exists.

## Observed cost and remaining-work estimates

Environment: Linux x86-64 / Python 3.12.16 / scikit-learn 1.8.0; CPU model `AMD Ryzen 7 8845H w/ Radeon 780M Graphics`. Container quota 1 CPU (`cpu.max=100000 100000`), OMP/OpenBLAS/MKL/NumExpr limits 1, threadpoolctl limit 1, RF n_jobs=1, sequential fits. Sixteen logical CPUs are visible but the container quota is one. No serving latency or production SLA is measured.

Measured runner window: **40.278 s**, including binding checks, shared extraction, preprocessing, fits, validation scoring, metrics, private serialization and per-fold IO. Initial directory creation, Docker/import startup and final aggregate-result writes are outside this timer. Binding verification: 1.135 s; training extraction: 5.215 s. Estimator-fit time excludes these other phases. Initial first-fold costs and median fold fit costs follow.

| Candidate | First fit wall (s) | Median fit wall (s) | Total fit process CPU (s) |
|---|---:|---:|---:|
| M01 | 0.003 | 0.003 | 0.008 |
| M02 | 0.105 | 0.067 | 0.236 |
| M03 | 3.277 | 3.277 | 9.726 |
| M04 | 1.703 | 1.703 | 4.976 |
| M08 | 2.267 | 2.259 | 6.761 |

Engineering/setup before the first run is recorded separately in the internal handoff; it is not model compute. For proposed LR+HGB, the observed six I00 fits total 5.213 s. A rough row-count-linear estimate for 18 I01–I03 fits is about 12.6 s of classifier fitting: weighting ~1×, ROS ~1.20× rows, RUS ~0.21× rows. This is a planning scale only: weighting may alter optimization, sampling may alter trees, and preprocessing/IO/engineering/review are excluded. Budget minutes for execution/verification rather than promising these seconds.

Five additional LR ablation variants across three folds would scale to about 1.17 s of fit time at the current full-feature cost; an optional HGB second family about 24.9 s. Feature removal changes optimization/dimension, so those are not measured ablation costs. Stage D reuses fitted models; Stage E adds actual serialization/load/single-record measurements. Neither has been executed or budget-certified here. Preserve Part 2/3 and engineering/review buffer; no HPO or family expansion is justified by inexpensive fits.

## Recommendations for review — not execution approval

Recommend **M02 LR + M04 HGB** for I01–I03: LR has the strongest AP on every fold, good ROC-AUC and low cost; HGB adds a nonlinear tree family with native numeric missing handling, better overall AP/ROC-AUC than RF and lower fit cost than RF/MLP here. MLP is the strongest alternative by AP (second overall) with smaller AP SD than HGB, but contributes less family/representation diversity beside LR and costs more than HGB. RF remains a feasible alternative, not an incompatibility. Screening I00 does not prove a non-shortlisted model cannot benefit from imbalance treatment.

Proposed Stage B: balanced training sample weights N/(2*N_class), using original training labels only, mean weight 1; do not also apply native class_weight. Proposed ROS/RUS minority/majority ratio=0.25, seed42. Fit A9 preprocessing on original training rows, transform, then weight/resample training representation only. Validation stays original, unweighted and unresampled. These change the training objective/prior and do not establish calibrated real-world probabilities. Do not execute without the next authorization.

Proposed Stage C: LR as one F00–F05 representative; optional HGB second family only after budget review. Reuse F01 only for exact model/imbalance/config/fold/seed/preprocessing identity. Remove every dependent value/mask/encoding for an ablated group. Eligibility must use valid first identity plus substantive sources still represented by retained features, not removed groups, metadata or imputation. If any original train/validation record loses eligibility, report infeasible coverage and stop for policy review; never silently drop/change evaluation rows. Accepted aggregates show all training handshake_ms values observed-valid, and all F00–F05 retain it, so full original coverage is expected from those aggregates; this is a readiness inference, not an executed predictive ablation.

Proposed Stage D: same fitted held-out models with verified blank timestamp, truncated sensor JSON, malformed handshake/retry patterns; report original/masked recovery coverage and paired metrics/score changes, with matched coverage if needed. Proposed Stage E: actual shortlist serving/load/size/serialization/round-trip comparison. I04/I05 remain conditional; F06/subgroup predictive diagnostics remain separately reviewable and unauthorized.

## Reproduction and limits

From the repository root with the pinned experiment image and supplied train/existing saved S03 inputs:

```sh
make experiment-test
make stage-a INPUT_DIR=data PRIVATE_DIR=../internal-evidence/phase1 EXPERIMENT_PRIVATE_DIR=../internal-evidence/phase3 STAGE_A_REPORT_DIR=../reproduced-stage-a-results
make stage-a-report STAGE_A_REPORT_DIR=../reproduced-stage-a-results
```

A fresh report directory is mandatory; the runner refuses to overwrite accepted reports. The report target reads aggregates only and cannot train. Exact per-fold status/configuration/warnings/timings/support and fingerprints are in [results.json](results.json). No final model/imbalance choice, refit, final artifact, Stage B-E or Phase 4 is authorized by Stage A. These are development grouped-CV results after label-aware EDA and model-family screening, not untouched-test, future-time or hidden-stream performance. High synthetic-data AP does not remove account concentration, distribution shift, calibration or malformed-input reliability uncertainty. Stop for independent review and the user's next authorization.
