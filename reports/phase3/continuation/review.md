# Phase 3 B–E: bounded continuation review

**48 new classifier fits PASS (18 imbalance + 30 ablation); 0 FAIL, 0 NOT RUN, 0 INCOMPATIBLE.** Both approved ablation representatives completed within the budget guard. Stage A I00/F01 results and bundles were reused after checksum, configuration, original-index/identity/label and frozen-binding verification. No Stage A retraining occurred. Subgroups, stress and serving added zero classifier fits. Phase 3 remains **IN PROGRESS**; final model/imbalance approval, refit and final-artifact verification are pending.

The fixed [A11 protocol](../../../configs/experiments.continuation.v1.json) retains the A10 estimator settings, A9 preprocessing, 69-slot canonical schema and three frozen S03 folds. [Effective B/C settings](bc_effective_config.json) were captured before fits. Only original training partitions fit medians/scalers/category vocabulary; transformations preserve original validation order. No stream data, calibration, serving threshold, HPO or hidden inner validation was used. All 48 fits had zero warnings and no convergence warning.

## Stage B: imbalance

I01 assigns original-fold sample weights N/(2×N_class), mean 1, with no native class_weight. I02 RandomOverSampler duplicates minority rows with replacement (no shrinkage); I03 RandomUnderSampler selects majority rows without replacement. Both use minority/majority ratio 0.25 and seed 42. Preprocessing is fitted on original rows, then training representations alone are weighted/resampled. Validation distribution and source indices are unchanged.

| Configuration | AP mean ± sample SD | ROC-AUC mean ± sample SD | R@1% mean ± sample SD | Paired ΔAP mean ± SD | Fit wall, 3 folds (s) |
|---|---:|---:|---:|---:|---:|
| LR I00 | 0.894352 ± 0.062468 | 0.983979 ± 0.008796 | 0.838307 ± 0.108751 | 0.000000 ± 0.000000 | reused |
| LR I01 | 0.870824 ± 0.068964 | 0.980409 ± 0.011578 | 0.813585 ± 0.114438 | -0.023527 ± 0.006550 | 0.346 |
| LR I02 | 0.896322 ± 0.048656 | 0.983850 ± 0.009194 | 0.852054 ± 0.084813 | 0.001971 ± 0.017104 | 0.373 |
| LR I03 | 0.876638 ± 0.061417 | 0.980570 ± 0.010656 | 0.827290 ± 0.091739 | -0.017714 ± 0.015903 | 0.048 |
| HGB I00 | 0.837885 ± 0.099210 | 0.981005 ± 0.009452 | 0.807547 ± 0.134639 | 0.000000 ± 0.000000 | reused |
| HGB I01 | 0.789445 ± 0.155571 | 0.976304 ± 0.011917 | 0.756787 ± 0.183792 | -0.048440 ± 0.058832 | 5.388 |
| HGB I02 | 0.776515 ± 0.188997 | 0.978489 ± 0.009534 | 0.740333 ± 0.258448 | -0.061370 ± 0.093298 | 6.126 |
| HGB I03 | 0.781961 ± 0.180022 | 0.978999 ± 0.009620 | 0.746198 ± 0.218145 | -0.055925 ± 0.084876 | 2.800 |

Unweighted means and sample SD (ddof=1) describe three finite paired fold values; SD is not a confidence interval. R@1% is the approved empirical diagnostic using integer FPR feasibility and whole score ties. Diagnostic thresholds are never serving thresholds.

| Configuration / fold | Status | AP | ROC-AUC | R@1% | ΔAP / ΔROC / ΔR versus I00 |
|---|---|---:|---:|---:|---:|
| M02-I00 / 1 | REUSED | 0.958541 | 0.992675 | 0.934272 | +0.000000 / +0.000000 / +0.000000 |
| M02-I00 / 2 | REUSED | 0.833761 | 0.975087 | 0.720183 | +0.000000 / +0.000000 / +0.000000 |
| M02-I00 / 3 | REUSED | 0.890753 | 0.984176 | 0.860465 | +0.000000 / +0.000000 / +0.000000 |
| M02-I01 / 1 | PASS | 0.942148 | 0.992174 | 0.920188 | -0.016394 / -0.000501 / -0.014085 |
| M02-I01 / 2 | PASS | 0.804490 | 0.969028 | 0.692661 | -0.029271 / -0.006059 / -0.027523 |
| M02-I01 / 3 | PASS | 0.865835 | 0.980024 | 0.827907 | -0.024917 / -0.004152 / -0.032558 |
| M02-I02 / 1 | PASS | 0.950152 | 0.993310 | 0.929577 | -0.008389 / +0.000635 / -0.004695 |
| M02-I02 / 2 | PASS | 0.855473 | 0.974948 | 0.761468 | +0.021712 / -0.000139 / +0.041284 |
| M02-I02 / 3 | PASS | 0.883342 | 0.983291 | 0.865116 | -0.007411 / -0.000885 / +0.004651 |
| M02-I03 / 1 | PASS | 0.945895 | 0.992335 | 0.929577 | -0.012646 / -0.000340 / -0.004695 |
| M02-I03 / 2 | PASS | 0.828798 | 0.971567 | 0.752294 | -0.004963 / -0.003520 / +0.032110 |
| M02-I03 / 3 | PASS | 0.855220 | 0.977809 | 0.800000 | -0.035533 / -0.006367 / -0.060465 |
| M04-I00 / 1 | REUSED | 0.922055 | 0.991767 | 0.924883 | +0.000000 / +0.000000 / +0.000000 |
| M04-I00 / 2 | REUSED | 0.728501 | 0.977199 | 0.660550 | +0.000000 / +0.000000 / +0.000000 |
| M04-I00 / 3 | REUSED | 0.863100 | 0.974049 | 0.837209 | +0.000000 / +0.000000 / +0.000000 |
| M04-I01 / 1 | PASS | 0.903705 | 0.990009 | 0.882629 | -0.018349 / -0.001758 / -0.042254 |
| M04-I01 / 2 | PASS | 0.612270 | 0.968381 | 0.545872 | -0.116231 / -0.008818 / -0.114679 |
| M04-I01 / 3 | PASS | 0.852360 | 0.970522 | 0.841860 | -0.010740 / -0.003527 / +0.004651 |
| M04-I02 / 1 | PASS | 0.906818 | 0.989365 | 0.924883 | -0.015237 / -0.002401 / +0.000000 |
| M04-I02 / 2 | PASS | 0.559754 | 0.971579 | 0.444954 | -0.168747 / -0.005621 / -0.215596 |
| M04-I02 / 3 | PASS | 0.862974 | 0.974523 | 0.851163 | -0.000126 / +0.000473 / +0.013953 |
| M04-I03 / 1 | PASS | 0.904562 | 0.989717 | 0.892019 | -0.017493 / -0.002050 / -0.032864 |
| M04-I03 / 2 | PASS | 0.575282 | 0.971113 | 0.495413 | -0.153218 / -0.006086 / -0.165138 |
| M04-I03 / 3 | PASS | 0.866038 | 0.976168 | 0.851163 | +0.002938 / +0.002119 / +0.013953 |

![Paired imbalance effects](imbalance.png)

LR ROS has a small mean AP increase (+0.001971) concentrated in fold 2; AP falls in folds 1 and 3. Its low-FPR recall improves in folds 2 and 3, with a small decline in fold 1. LR balanced weighting and undersampling lower AP on all folds. Every HGB treatment lowers mean AP; its largest degradation remains fold 2. There is no consistent ranking improvement across all folds. These changes are more than a claim about score location: AP/ROC measure ranking, whereas the held-out low-FPR optimum is a separate diagnostic. No score is claimed calibrated; weighting/resampling changes the training objective/class prior and may change score interpretation.

| Fold / treatment (same sampling for both families) | Original neg / pos | Result neg / pos | Achieved ratio | Unique original sessions | Unique accounts | Duplicate rows | Dominant-six positive share, before → after | Max-account positive share, before → after | Dominant-six objective weight share |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 / I01 | 9797 / 433 | 9797 / 433 | 0.044197 | 10230 | 93 | 0 | 88.453% → 88.453% | 25.866% → 25.866% | 44.456% |
| 2 / I01 | 9866 / 428 | 9866 / 428 | 0.043381 | 10294 | 94 | 0 | 89.953% → 89.953% | 29.439% → 29.439% | 45.210% |
| 3 / I01 | 9781 / 431 | 9781 / 431 | 0.044065 | 10212 | 93 | 0 | 92.343% → 92.343% | 29.234% → 29.234% | 46.432% |
| 1 / I02 | 9797 / 433 | 9797 / 2449 | 0.249974 | 10230 | 93 | 2016 | 88.453% → 86.893% | 25.866% → 25.316% | 17.745% |
| 2 / I02 | 9866 / 428 | 9866 / 2466 | 0.249949 | 10294 | 94 | 2038 | 89.953% → 90.024% | 29.439% → 29.927% | 18.375% |
| 3 / I02 | 9781 / 431 | 9781 / 2445 | 0.249974 | 10212 | 93 | 2014 | 92.343% → 92.311% | 29.234% → 27.198% | 18.878% |
| 1 / I03 | 9797 / 433 | 1732 / 433 | 0.250000 | 2165 | 93 | 0 | 88.453% → 88.453% | 25.866% → 25.866% | 17.968% |
| 2 / I03 | 9866 / 428 | 1712 / 428 | 0.250000 | 2140 | 94 | 0 | 89.953% → 89.953% | 29.439% → 29.439% | 18.411% |
| 3 / I03 | 9781 / 431 | 1724 / 431 | 0.250000 | 2155 | 93 | 0 | 92.343% → 92.343% | 29.234% → 29.234% | 18.840% |

Requested ROS/RUS ratio is 0.25; integer class counts can make ROS slightly lower than 0.25. Oversampling adds no independent sessions/accounts and retains the dominant-positive-account concentration; duplicated positives do not constitute additional independent evidence. Its maximum account share of training rows rises from about 1.36% to 5.19–6.10%, while the largest account share among positives changes only modestly (fold 2 increases from 29.44% to 29.93%; folds 1/3 decrease). Dominant-six objective mass rises from about 4.2–4.4% to 17.7–18.9% under ROS, and to 44.5–46.4% under balanced weights. Thus unchanged unique-account support does not resolve account concentration. Balanced class weights are not account-aware weights. Exact counts, sampler parameters, weight ranges, account support and timing are in [B/C results](bc_results.json).

## Stage C: feature contribution

I00 is retained for both families. F00 keeps structured numeric/categorical fields; F01 is the full baseline; F02/F03/F04/F05 remove sensor/timestamp/permission/UA-derived groups respectively. Dependent values, fixed masks, encodings and provenance are removed together. Structured sensor_consistency remains a structured feature. Every variant retained substantive-source eligibility for all original training and validation rows, before imputation. No evaluation row was dropped.

| Configuration | AP mean ± SD | ROC-AUC mean ± SD | R@1% mean ± SD | Paired ΔAP versus full | Paired ΔROC | Paired ΔR |
|---|---:|---:|---:|---:|---:|---:|---:|
| M02-F00 | 0.878060 ± 0.057543 | 0.976948 ± 0.013705 | 0.833599 ± 0.100365 | -0.016292 ± 0.016982 | -0.007031 ± 0.006410 | -0.004708 ± 0.013889 |
| M02-F01 | 0.894352 ± 0.062468 | 0.983979 ± 0.008796 | 0.838307 ± 0.108751 | 0.000000 ± 0.000000 | 0.000000 ± 0.000000 | 0.000000 ± 0.000000 |
| M02-F02 | 0.853125 ± 0.091509 | 0.975408 ± 0.014596 | 0.801539 ± 0.158307 | -0.041227 ± 0.029383 | -0.008571 ± 0.006891 | -0.036768 ± 0.049619 |
| M02-F03 | 0.897661 ± 0.057662 | 0.984171 ± 0.009302 | 0.849038 ± 0.095785 | 0.003309 ± 0.006005 | 0.000191 ± 0.000517 | 0.010731 ± 0.014094 |
| M02-F04 | 0.889461 ± 0.068536 | 0.984062 ± 0.009068 | 0.839872 ± 0.110836 | -0.004890 ± 0.006075 | 0.000082 ± 0.000337 | 0.001565 ± 0.002711 |
| M02-F05 | 0.912506 ± 0.041648 | 0.985780 ± 0.006617 | 0.879827 ± 0.073177 | 0.018155 ± 0.022741 | 0.001800 ± 0.002216 | 0.041520 ± 0.036215 |
| M04-F00 | 0.862381 ± 0.037417 | 0.972099 ± 0.017761 | 0.844274 ± 0.083034 | 0.024496 ± 0.065565 | -0.008906 ± 0.008689 | 0.036726 ± 0.064220 |
| M04-F01 | 0.837885 ± 0.099210 | 0.981005 ± 0.009452 | 0.807547 ± 0.134639 | 0.000000 ± 0.000000 | 0.000000 ± 0.000000 | 0.000000 ± 0.000000 |
| M04-F02 | 0.742821 ± 0.190904 | 0.969838 ± 0.016351 | 0.685031 ± 0.310094 | -0.095064 ± 0.095561 | -0.011168 ± 0.008591 | -0.122516 ± 0.177193 |
| M04-F03 | 0.807634 ± 0.145046 | 0.981068 ± 0.008971 | 0.769256 ± 0.192191 | -0.030252 ± 0.048734 | 0.000063 ± 0.001527 | -0.038291 ± 0.063271 |
| M04-F04 | 0.829696 ± 0.113003 | 0.979744 ± 0.009970 | 0.787662 ± 0.168791 | -0.008189 ± 0.015916 | -0.001261 ± 0.001155 | -0.019885 ± 0.040130 |
| M04-F05 | 0.901072 ± 0.024803 | 0.982712 ± 0.009472 | 0.881098 ± 0.038116 | 0.063187 ± 0.078106 | 0.001707 ± 0.004397 | 0.073551 ± 0.098011 |

| Configuration / fold | Status | AP | ROC-AUC | R@1% | Paired ΔAP / ΔROC / ΔR | Encoded dimension |
|---|---|---:|---:|---:|---:|---:|
| M02-F00 / 1 | PASS | 0.943157 | 0.992557 | 0.929577 | -0.015385 / -0.000118 / -0.004695 | 43 |
| M02-F00 / 2 | PASS | 0.833979 | 0.966889 | 0.729358 | +0.000218 / -0.008199 / +0.009174 | 43 |
| M02-F00 / 3 | PASS | 0.857044 | 0.971398 | 0.841860 | -0.033709 / -0.012778 / -0.018605 | 43 |
| M02-F02 / 1 | PASS | 0.944140 | 0.991881 | 0.938967 | -0.014401 / -0.000794 / +0.004695 | 79 |
| M02-F02 / 2 | PASS | 0.761130 | 0.964083 | 0.628440 | -0.072630 / -0.011004 / -0.091743 | 79 |
| M02-F02 / 3 | PASS | 0.854105 | 0.970260 | 0.837209 | -0.036648 / -0.013916 / -0.023256 | 79 |
| M02-F03 / 1 | PASS | 0.958626 | 0.993304 | 0.929577 | +0.000084 / +0.000629 / -0.004695 | 137 |
| M02-F03 / 2 | PASS | 0.843998 | 0.974708 | 0.743119 | +0.010237 / -0.000379 / +0.022936 | 137 |
| M02-F03 / 3 | PASS | 0.890358 | 0.984500 | 0.874419 | -0.000394 / +0.000324 / +0.013953 | 137 |
| M02-F04 / 1 | PASS | 0.959716 | 0.992904 | 0.938967 | +0.001175 / +0.000229 / +0.004695 | 123 |
| M02-F04 / 2 | PASS | 0.822785 | 0.974784 | 0.720183 | -0.010976 / -0.000303 / +0.000000 | 123 |
| M02-F04 / 3 | PASS | 0.885883 | 0.984497 | 0.860465 | -0.004870 / +0.000321 / +0.000000 | 123 |
| M02-F05 / 1 | PASS | 0.958532 | 0.992520 | 0.948357 | -0.000009 / -0.000155 / +0.014085 | 139 |
| M02-F05 / 2 | PASS | 0.877421 | 0.979294 | 0.802752 | +0.043660 / +0.004206 / +0.082569 | 139 |
| M02-F05 / 3 | PASS | 0.901566 | 0.985526 | 0.888372 | +0.010813 / +0.001350 / +0.027907 | 139 |
| M04-F00 / 1 | PASS | 0.902443 | 0.991264 | 0.934272 | -0.019612 / -0.000502 / +0.009390 | 28 |
| M04-F00 / 2 | PASS | 0.828339 | 0.968839 | 0.770642 | +0.099838 / -0.008360 / +0.110092 | 28 |
| M04-F00 / 3 | PASS | 0.856362 | 0.956195 | 0.827907 | -0.006738 / -0.017854 / -0.009302 | 28 |
| M04-F02 / 1 | PASS | 0.872585 | 0.988143 | 0.924883 | -0.049470 / -0.003623 / +0.000000 | 46 |
| M04-F02 / 2 | PASS | 0.523618 | 0.956681 | 0.334862 | -0.204883 / -0.020518 / -0.325688 | 46 |
| M04-F02 / 3 | PASS | 0.832262 | 0.964688 | 0.795349 | -0.030839 / -0.009361 / -0.041860 | 46 |
| M04-F03 / 1 | PASS | 0.913878 | 0.991427 | 0.910798 | -0.008177 / -0.000339 / -0.014085 | 75 |
| M04-F03 / 2 | PASS | 0.642384 | 0.975977 | 0.550459 | -0.086116 / -0.001222 / -0.110092 | 75 |
| M04-F03 / 3 | PASS | 0.866639 | 0.975801 | 0.846512 | +0.003539 / +0.001752 / +0.009302 | 75 |
| M04-F04 / 1 | PASS | 0.918663 | 0.990827 | 0.915493 | -0.003392 / -0.000940 / -0.009390 | 68 |
| M04-F04 / 2 | PASS | 0.702549 | 0.976898 | 0.596330 | -0.025952 / -0.000301 / -0.064220 | 68 |
| M04-F04 / 3 | PASS | 0.867876 | 0.971507 | 0.851163 | +0.004776 / -0.002543 / +0.013953 | 68 |
| M04-F05 / 1 | PASS | 0.928735 | 0.991509 | 0.920188 | +0.006680 / -0.000257 / -0.004695 | 76 |
| M04-F05 / 2 | PASS | 0.880816 | 0.983943 | 0.844037 | +0.152316 / +0.006744 / +0.183486 | 76 |
| M04-F05 / 3 | PASS | 0.893666 | 0.972685 | 0.879070 | +0.030565 / -0.001364 / +0.041860 | 76 |

![Controlled ablation effects](ablation.png)

Sensor removal reduces AP for both models on every fold. Full versus structured-only is model-dependent: full LR improves mean AP, while HGB structured-only exceeds full HGB on average because of fold 2. Removing UA version increases HGB AP on all folds and LR AP on folds 2/3; LR fold 1 changes by −0.000009. The HGB fold-2 increase is particularly large. Timestamp and permission effects are smaller and mixed. This is incremental contribution under fixed estimators/preprocessing and these development folds, not causality or universal feature importance. Ablation changes representation dimensions and optimization behavior. No feature schema or final submission scope was changed: all four raw feature groups remain deliberately represented. F06 was not executed.

## Retrospective account-concentration diagnostic

**Exploratory and label-aware:** the six accounts were fixed from Phase 1 positive counts before subgroup metrics. This is neither independent test performance nor causal evidence. Existing F01 predictions only: five Stage A I00 models and six Stage B treatments, 99 fold/group evaluations, zero retraining. AP depends strongly on prevalence; subgroup AP values should be read with their base rates and small positive support.

| Fold / subgroup | Rows | Positive / negative | Prevalence | Accounts | Positive-containing accounts | FPR step |
|---|---:|---:|---:|---:|---:|---:|
| 1 / all | 5138 | 213 / 4925 | 4.1456% | 47 | 11 | 0.000203 |
| 1 / dominant_six | 226 | 200 / 26 | 88.4956% | 2 | 2 | 0.038462 |
| 1 / outside_dominant_six | 4912 | 13 / 4899 | 0.2647% | 45 | 9 | 0.000204 |
| 2 / all | 5074 | 218 / 4856 | 4.2964% | 46 | 19 | 0.000206 |
| 2 / dominant_six | 223 | 198 / 25 | 88.7892% | 2 | 2 | 0.040000 |
| 2 / outside_dominant_six | 4851 | 20 / 4831 | 0.4123% | 44 | 17 | 0.000207 |
| 3 / all | 5156 | 215 / 4941 | 4.1699% | 47 | 24 | 0.000202 |
| 3 / dominant_six | 205 | 185 / 20 | 90.2439% | 2 | 2 | 0.050000 |
| 3 / outside_dominant_six | 4951 | 30 / 4921 | 0.6059% | 45 | 22 | 0.000203 |

| Configuration / subgroup | AP mean ± SD | ROC-AUC mean ± SD | R@1% mean ± SD |
|---|---:|---:|---:|
| M01-I00-all | 0.042040 ± 0.000810 | 0.500000 ± 0.000000 | 0.000000 ± 0.000000 |
| M01-I00-dominant_six | 0.891762 ± 0.009362 | 0.500000 ± 0.000000 | NOT_REPORTED |
| M01-I00-outside_dominant_six | 0.004276 ± 0.001712 | 0.500000 ± 0.000000 | 0.000000 ± 0.000000 |
| M02-I00-all | 0.894352 ± 0.062468 | 0.983979 ± 0.008796 | 0.838307 ± 0.108751 |
| M02-I00-dominant_six | 0.989098 ± 0.008789 | 0.929303 ± 0.048418 | NOT_REPORTED |
| M02-I00-outside_dominant_six | 0.168850 ± 0.159871 | 0.869897 ± 0.050249 | 0.283761 ± 0.159394 |
| M02-I01-all | 0.870824 ± 0.068964 | 0.980409 ± 0.011578 | 0.813585 ± 0.114438 |
| M02-I01-dominant_six | 0.986230 ± 0.010279 | 0.915621 ± 0.051516 | NOT_REPORTED |
| M02-I01-outside_dominant_six | 0.168043 ± 0.124655 | 0.855933 ± 0.061226 | 0.250427 ± 0.143001 |
| M02-I02-all | 0.896322 ± 0.048656 | 0.983850 ± 0.009194 | 0.852054 ± 0.084813 |
| M02-I02-dominant_six | 0.988355 ± 0.010203 | 0.925911 ± 0.053695 | NOT_REPORTED |
| M02-I02-outside_dominant_six | 0.179288 ± 0.133291 | 0.869354 ± 0.064517 | 0.283761 ± 0.159394 |
| M02-I03-all | 0.876638 ± 0.061417 | 0.980570 ± 0.010656 | 0.827290 ± 0.091739 |
| M02-I03-dominant_six | 0.987103 ± 0.010105 | 0.914249 ± 0.061179 | NOT_REPORTED |
| M02-I03-outside_dominant_six | 0.165380 ± 0.144326 | 0.855552 ± 0.056203 | 0.261538 ± 0.146154 |
| M03-I00-all | 0.811787 ± 0.084300 | 0.964480 ± 0.017057 | 0.741406 ± 0.188458 |
| M03-I00-dominant_six | 0.980222 ± 0.005084 | 0.872738 ± 0.028466 | NOT_REPORTED |
| M03-I00-outside_dominant_six | 0.048106 ± 0.033415 | 0.730128 ± 0.043798 | 0.158120 ± 0.130602 |
| M04-I00-all | 0.837885 ± 0.099210 | 0.981005 ± 0.009452 | 0.807547 ± 0.134639 |
| M04-I00-dominant_six | 0.981395 ± 0.006202 | 0.886168 ± 0.032351 | NOT_REPORTED |
| M04-I00-outside_dominant_six | 0.072875 ± 0.057610 | 0.856700 ± 0.036816 | 0.143590 ± 0.075500 |
| M04-I01-all | 0.789445 ± 0.155571 | 0.976304 ± 0.011917 | 0.756787 ± 0.183792 |
| M04-I01-dominant_six | 0.980861 ± 0.010016 | 0.884904 ± 0.050000 | NOT_REPORTED |
| M04-I01-outside_dominant_six | 0.049320 ± 0.038331 | 0.823431 ± 0.051381 | 0.152564 ± 0.136651 |
| M04-I02-all | 0.776515 ± 0.188997 | 0.978489 ± 0.009534 | 0.740333 ± 0.258448 |
| M04-I02-dominant_six | 0.979521 ± 0.013223 | 0.877921 ± 0.070042 | NOT_REPORTED |
| M04-I02-outside_dominant_six | 0.064081 ± 0.057443 | 0.845470 ± 0.018365 | 0.163675 ± 0.131498 |
| M04-I03-all | 0.781961 ± 0.180022 | 0.978999 ± 0.009620 | 0.746198 ± 0.218145 |
| M04-I03-dominant_six | 0.986296 ± 0.002218 | 0.906973 ± 0.004149 | NOT_REPORTED |
| M04-I03-outside_dominant_six | 0.091188 ± 0.100616 | 0.847292 ± 0.026905 | 0.154701 ± 0.067953 |
| M08-I00-all | 0.871397 ± 0.067854 | 0.978041 ± 0.012148 | 0.822830 ± 0.109611 |
| M08-I00-dominant_six | 0.988994 ± 0.006416 | 0.918315 ± 0.046306 | NOT_REPORTED |
| M08-I00-outside_dominant_six | 0.142796 ± 0.109348 | 0.847955 ± 0.061804 | 0.272650 ± 0.151702 |

![Subgroup AP and prevalence context](subgroups.png)

Outside the dominant six, LR I00 AP is 0.350762 / 0.050693 / 0.105095 across folds (mean 0.168850), HGB I00 mean AP is 0.072875 and MLP I00 is 0.142796. Only 13/20/30 outside positives support these fold estimates. LR outside ROC-AUC also falls to 0.869897 and low-FPR recall to 0.283761, versus 0.983979 and 0.838307 overall; the concern therefore extends beyond the subgroup prevalence effect on AP. LR ROS outside AP is 0.179288, with the same mean low-FPR recall as I00 and no clear resolution of sparse support. This exposes a material generalization limitation obscured by aggregate AP, and does not establish performance on a new independent account population. The dominant-six subgroup has fewer than 100 negatives per fold, so its low-FPR diagnostic is explicitly NOT_REPORTED rather than optimized at inadequate resolution. Per-fold support and metrics for every configuration are retained in [subgroups.json](subgroups.json).

## Stage D: recovery robustness without refit

LR I00 and HGB I00 are required. LR ROS is the sole added treatment under the predeclared material-competitiveness rule (mean AP loss ≤0.01 plus improved low-FPR recall on at least two folds, or AP improvement on every fold). No HGB treatment qualified. [Selection evidence](diagnostic_selection.json) was written before stress. Each single corruption affects every original validation session separately: event_ts becomes blank; sensor_payload loses its final character; handshake_ms becomes N/A; retry_count becomes "-". These raw fields are re-extracted by production code; no transformed-column masking or classifier/preprocessor fitting occurs.

All four scenarios retained eligibility and genuine finite [0,1] scores for all 15,368 out-of-fold sessions per configuration. All three fold models retained unchanged fitted state. The 36 scenario/fold evaluations used 184,416 genuine corrupted-input scores. Matched-sample and full-original comparisons coincide because coverage is complete. Original raw values were valid for these four fields; expected missingness elsewhere remains as originally observed. Truncated JSON is not reconstructed: the sensor group becomes unavailable, with other sources supporting eligibility.

| Configuration / scenario | Corrupted AP mean ± SD | Paired ΔAP mean ± SD | Paired ΔROC mean ± SD | Paired ΔR mean ± SD |
|---|---:|---:|---:|---:|
| M02-I00-blank_timestamp | 0.896243 ± 0.058964 | 0.001892 ± 0.003843 | 0.000066 ± 0.000599 | 0.006123 ± 0.009630 |
| M02-I00-invalid_handshake | 0.782539 ± 0.139024 | -0.111813 ± 0.083904 | -0.010865 ± 0.007320 | -0.138516 ± 0.110537 |
| M02-I00-invalid_retry | 0.842870 ± 0.100189 | -0.051481 ± 0.037979 | -0.005646 ± 0.004774 | -0.073966 ± 0.043354 |
| M02-I00-truncated_sensor | 0.853767 ± 0.089593 | -0.040585 ± 0.027185 | -0.008726 ± 0.007132 | -0.049115 ± 0.054614 |
| M02-I02-blank_timestamp | 0.896913 ± 0.046793 | 0.000590 ± 0.002056 | -0.000068 ± 0.000434 | -0.004716 ± 0.009336 |
| M02-I02-invalid_handshake | 0.775778 ± 0.098555 | -0.120544 ± 0.062632 | -0.013193 ± 0.005467 | -0.158902 ± 0.076961 |
| M02-I02-invalid_retry | 0.846076 ± 0.076469 | -0.050246 ± 0.028131 | -0.006086 ± 0.004865 | -0.069328 ± 0.043533 |
| M02-I02-truncated_sensor | 0.867275 ± 0.065522 | -0.029047 ± 0.016888 | -0.007725 ± 0.006014 | -0.040062 ± 0.026898 |
| M04-I00-blank_timestamp | 0.837665 ± 0.094722 | -0.000221 ± 0.005452 | -0.000135 ± 0.000412 | 0.007559 ± 0.023234 |
| M04-I00-invalid_handshake | 0.663944 ± 0.229893 | -0.173941 ± 0.133000 | -0.013134 ± 0.008193 | -0.273682 ± 0.268038 |
| M04-I00-invalid_retry | 0.805743 ± 0.107324 | -0.032142 ± 0.009177 | -0.003499 ± 0.002861 | -0.050974 ± 0.015446 |
| M04-I00-truncated_sensor | 0.757845 ± 0.152651 | -0.080040 ± 0.058645 | -0.012505 ± 0.006418 | -0.085878 ± 0.121402 |

| Configuration / fold / scenario | Eligible / original | ΔAP | ΔROC | ΔR | Mean signed score Δ | Mean absolute score Δ | P95 absolute score Δ | Maximum absolute score Δ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| M02-I00 / 1 / blank_timestamp | 5138 / 5138 | -0.000921 | +0.000530 | -0.004695 | -0.000297 | 0.002763 | 0.014650 | 0.116708 |
| M02-I00 / 2 / blank_timestamp | 5074 / 5074 | +0.006271 | -0.000611 | +0.013761 | -0.001405 | 0.003214 | 0.016579 | 0.139186 |
| M02-I00 / 3 / blank_timestamp | 5156 / 5156 | +0.000325 | +0.000278 | +0.009302 | +0.000463 | 0.001909 | 0.004981 | 0.162670 |
| M04-I00 / 1 / blank_timestamp | 5138 / 5138 | -0.001700 | -0.000245 | -0.014085 | -0.001160 | 0.001563 | 0.001394 | 0.315042 |
| M04-I00 / 2 / blank_timestamp | 5074 / 5074 | +0.005819 | +0.000321 | +0.032110 | -0.000217 | 0.001442 | 0.002813 | 0.200971 |
| M04-I00 / 3 / blank_timestamp | 5156 / 5156 | -0.004780 | -0.000480 | +0.004651 | +0.000201 | 0.000897 | 0.000114 | 0.244113 |
| M02-I02 / 1 / blank_timestamp | 5138 / 5138 | -0.001197 | +0.000304 | -0.014085 | +0.000832 | 0.004753 | 0.029004 | 0.117843 |
| M02-I02 / 2 / blank_timestamp | 5074 / 5074 | +0.002836 | -0.000545 | +0.004587 | +0.000143 | 0.003187 | 0.018372 | 0.106308 |
| M02-I02 / 3 / blank_timestamp | 5156 / 5156 | +0.000132 | +0.000037 | -0.004651 | +0.000294 | 0.002932 | 0.013388 | 0.164011 |
| M02-I00 / 1 / truncated_sensor | 5138 / 5138 | -0.013879 | -0.000682 | -0.004695 | -0.009995 | 0.015363 | 0.065699 | 0.796718 |
| M02-I00 / 2 / truncated_sensor | 5074 / 5074 | -0.068224 | -0.011222 | -0.110092 | -0.019378 | 0.023149 | 0.126061 | 0.917997 |
| M02-I00 / 3 / truncated_sensor | 5156 / 5156 | -0.039651 | -0.014274 | -0.032558 | -0.014288 | 0.014757 | 0.023750 | 0.897330 |
| M04-I00 / 1 / truncated_sensor | 5138 / 5138 | -0.060547 | -0.005698 | -0.032864 | +0.015197 | 0.015777 | 0.053599 | 0.813307 |
| M04-I00 / 2 / truncated_sensor | 5074 / 5074 | -0.145950 | -0.018445 | -0.224771 | +0.020814 | 0.021293 | 0.109633 | 0.983375 |
| M04-I00 / 3 / truncated_sensor | 5156 / 5156 | -0.033624 | -0.013372 | +0.000000 | +0.010729 | 0.010846 | 0.011253 | 0.930351 |
| M02-I02 / 1 / truncated_sensor | 5138 / 5138 | -0.010069 | -0.001081 | -0.009390 | -0.073009 | 0.073009 | 0.648242 | 0.995422 |
| M02-I02 / 2 / truncated_sensor | 5074 / 5074 | -0.042417 | -0.009296 | -0.059633 | -0.019602 | 0.030828 | 0.204047 | 0.885140 |
| M02-I02 / 3 / truncated_sensor | 5156 / 5156 | -0.034657 | -0.012798 | -0.051163 | -0.040909 | 0.040909 | 0.159696 | 0.994772 |
| M02-I00 / 1 / invalid_handshake | 5138 / 5138 | -0.069364 | -0.006488 | -0.070423 | -0.018294 | 0.019931 | 0.087927 | 0.948485 |
| M02-I00 / 2 / invalid_handshake | 5074 / 5074 | -0.208458 | -0.019316 | -0.266055 | -0.017245 | 0.018509 | 0.071658 | 0.995392 |
| M02-I00 / 3 / invalid_handshake | 5156 / 5156 | -0.057616 | -0.006791 | -0.079070 | -0.014668 | 0.015193 | 0.017018 | 0.963301 |
| M04-I00 / 1 / invalid_handshake | 5138 / 5138 | -0.095053 | -0.009176 | -0.136150 | -0.020700 | 0.024069 | 0.079690 | 0.948737 |
| M04-I00 / 2 / invalid_handshake | 5074 / 5074 | -0.327497 | -0.022554 | -0.582569 | -0.004958 | 0.021687 | 0.085413 | 0.917709 |
| M04-I00 / 3 / invalid_handshake | 5156 / 5156 | -0.099274 | -0.007671 | -0.102326 | -0.010820 | 0.014150 | 0.001497 | 0.966705 |
| M02-I02 / 1 / invalid_handshake | 5138 / 5138 | -0.098767 | -0.010866 | -0.117371 | -0.023912 | 0.030037 | 0.170114 | 0.969709 |
| M02-I02 / 2 / invalid_handshake | 5074 / 5074 | -0.191158 | -0.019439 | -0.247706 | -0.017292 | 0.020604 | 0.095607 | 0.971694 |
| M02-I02 / 3 / invalid_handshake | 5156 / 5156 | -0.071707 | -0.009275 | -0.111628 | -0.014089 | 0.016462 | 0.057420 | 0.995033 |
| M02-I00 / 1 / invalid_retry | 5138 / 5138 | -0.015830 | -0.000747 | -0.032864 | -0.010088 | 0.012569 | 0.058101 | 0.762451 |
| M02-I00 / 2 / invalid_retry | 5074 / 5074 | -0.091423 | -0.010284 | -0.119266 | -0.014469 | 0.016828 | 0.083885 | 0.829157 |
| M02-I00 / 3 / invalid_retry | 5156 / 5156 | -0.047191 | -0.005906 | -0.069767 | -0.009425 | 0.010243 | 0.016691 | 0.745647 |
| M04-I00 / 1 / invalid_retry | 5138 / 5138 | -0.021846 | -0.000903 | -0.042254 | -0.002852 | 0.006169 | 0.008484 | 0.844548 |
| M04-I00 / 2 / invalid_retry | 5074 / 5074 | -0.039457 | -0.006566 | -0.068807 | -0.005121 | 0.008373 | 0.014094 | 0.788390 |
| M04-I00 / 3 / invalid_retry | 5156 / 5156 | -0.035124 | -0.003029 | -0.041860 | -0.004978 | 0.006647 | 0.000784 | 0.903477 |
| M02-I02 / 1 / invalid_retry | 5138 / 5138 | -0.021427 | -0.001132 | -0.023474 | -0.011561 | 0.020095 | 0.132348 | 0.622160 |
| M02-I02 / 2 / invalid_retry | 5074 / 5074 | -0.077636 | -0.010857 | -0.110092 | -0.015292 | 0.021054 | 0.137199 | 0.875874 |
| M02-I02 / 3 / invalid_retry | 5156 / 5156 | -0.051677 | -0.006271 | -0.074419 | -0.010024 | 0.012690 | 0.053351 | 0.742889 |

![Raw-input recovery stress](robustness.png)

Finite-score recovery preserves availability, not predictive reliability. Missing handshake has the largest AP loss (LR I00 −0.111813; HGB I00 −0.173941); truncated sensors also hurt both families, retry loss is material, and timestamp loss is small/mixed. LR ROS does not eliminate this sensitivity. These controlled single-corruption scenarios are not a production corruption frequency/distribution or hidden-stream performance estimate. Scenario source states, missingness, coverage and full per-fold metrics are in [robustness.json](robustness.json).

## Stage E: intermediate serving evidence

The same actual LR/HGB/MLP I00 bundles plus LR ROS were evaluated on 64 deterministically evenly spaced original validation records per fold. Eight warmup calls precede three repetitions: 192 timed calls per bundle, 12 bundles, 2,304 measured calls. The same 192 unique original validation sessions are reused across four configurations: 768 configuration/fold sample uses (the serving JSON field distinct_fold_sample_records counts these uses, not globally distinct sessions). The raw-record → extraction/eligibility → typed canonical frame → fitted preprocessing → classifier score boundary includes all component timers and excludes CSV parsing, dataset-level identity reservation, queue/sink/logging, imports and model load. This is a bounded sequential benchmark, not streaming throughput or a production SLA. Three repeated loads measure warm OS-cache joblib.load, excluding startup/imports.

| Configuration / fold | E2E median / P95 (ms) | Classifier-only median (ms) | Artifact bytes | Load median (ms) | Serialization (ms) | Max batch-single score difference |
|---|---:|---:|---:|---:|---:|---:|
| M02-I00 / 1 | 84.402 / 107.785 | 0.335 | 10544 | 18.779 | 23.923 | 1.94e-16 |
| M02-I00 / 2 | 80.625 / 103.283 | 0.327 | 10564 | 16.336 | 29.683 | 8.88e-16 |
| M02-I00 / 3 | 85.348 / 104.517 | 0.326 | 10574 | 15.198 | 32.411 | 3.33e-16 |
| M04-I00 / 1 | 80.346 / 101.582 | 1.790 | 181452 | 40.665 | 63.519 | 0 |
| M04-I00 / 2 | 77.306 / 97.037 | 1.809 | 179868 | 43.841 | 52.436 | 0 |
| M04-I00 / 3 | 75.814 / 97.336 | 1.832 | 178100 | 39.916 | 51.706 | 0 |
| M08-I00 / 1 | 82.440 / 103.814 | 0.361 | 368093 | 35.128 | 42.301 | 7.77e-16 |
| M08-I00 / 2 | 79.916 / 103.506 | 0.379 | 367726 | 36.601 | 48.463 | 1.67e-15 |
| M08-I00 / 3 | 76.039 / 103.879 | 0.354 | 368336 | 39.472 | 41.070 | 8.88e-16 |
| M02-I02 / 1 | 78.534 / 105.911 | 0.315 | 10548 | 14.371 | 21.117 | 3.89e-16 |
| M02-I02 / 2 | 83.501 / 103.897 | 0.320 | 10560 | 19.627 | 22.926 | 2.22e-16 |
| M02-I02 / 3 | 75.835 / 100.606 | 0.305 | 10573 | 14.462 | 30.195 | 3.33e-16 |

![Inference components](serving.png)

Component bars are means from the same measured calls; their sum equals end-to-end mean. Typed frame construction and validation/preprocessing costs are visible separately from classifier computation. Finite bounded measurements include scheduler variation; no latency guarantee is inferred. Actual compressed serialization round-trips preserve scores; batch and single-record predictions match retained original scores at rtol=atol=1e-12 and do not mutate fitted state. Measurements used a shared development host while a dependency image was downloading/building; the inference container had a fixed one-CPU quota, but host-wide CPU/I/O exclusivity was not enforced. Treat timings as observed exploratory costs.

The isolated serving image verified **768 actual sample scores across 12 bundles**, with batch/single parity and no training orchestration import. The dependency closure adds approved exact pandas 3.1.2, python-dateutil 4.0.0 and tzdata 2026.6 because A9 typed frames require pandas, and explicitly pins the already-approved cloudpickle 3.1.3 dependency of joblib. sklearn/numpy/scipy/joblib/threadpoolctl pins and the base digest remain unchanged. imbalanced-learn, pytest and matplotlib are absent. [Isolated proof](isolated_serving.json), [serving measurements](serving.json) and [timing configuration](serving_effective_config.json) describe the exact boundaries. This closes intermediate-bundle compatibility only; full final-artifact T08, final dependency manifest and streaming/runtime tests remain pending.

## Final model review recommendation

**Recommend LR I00 with the approved full F01 representation, subject to explicit user approval before final refit.** It combines strong three-fold AP/ROC/low-FPR recall, lower AP instability than HGB, inexpensive fitting, a small transparent linear estimator and reproducible preprocessing. Its coefficients remain conditional associations after scaling/encoding, not causal explanations. The full evidence does not justify extra resampling complexity for a small, inconsistent AP gain: LR ROS is the nearest alternative (slightly better mean AP and low-FPR recall, largely fold-2 driven) but duplicates concentrated accounts and remains recovery-sensitive. HGB I00 offers nonlinear/native-NaN behavior but weaker full-feature AP/stability, especially fold 2, and larger handshake/sensor stress losses. MLP I00 remains a viable ranking alternative with stronger AP than HGB and verified intermediate serving feasibility, at the cost of less direct interpretability and a more complex optimizer; no new MLP training or unauthorized imbalance study was run.

Selection uses no arbitrary composite or highest-AP-only rule. The most consequential limitation is sparse, weaker performance outside the dominant-positive accounts, followed by meaningful predictive degradation despite successful parser recovery. F05 mean AP (LR 0.912506; HGB 0.901072) exceeds the corresponding full-feature baselines; those ablations were not shortlisted for stress/serving and remove the UA-derived group required by the retained full-feature direction. The UA ablation result is a feature hypothesis/review consideration, not permission to alter final F01. Grouped development CV is selection-biased after repeated comparisons; there is no untouched test, future-time/hidden-stream evidence, calibrated probability claim or approved operational threshold.

## Execution, verification and next gate

B/C runner wall: 64.059s; classifier-fit wall sum: 35.917s. Raw stress wall: 24.243s; serving benchmark wall: 202.161s. Binding/extraction/import/Docker/build/test/report/publication costs are separate from fit timing. AMD Ryzen 7 8845H, Linux x86-64, Python 3.12.16, sklearn 1.8.0; one Docker CPU quota, one BLAS/OpenMP thread and sequential execution prevent nested parallelism. Per-fit wall/process CPU, iterations, effective parameters and account composition are retained in the JSON evidence.

**86 synthetic tests PASS** (41 accepted experiment regression tests + 45 A11 tests), including independently specified weight/sampling counts, provenance removal, subgroup support, raw corruption, matched coverage, train-only fitting and single-score/serialization parity. Initial test-development failures were assertion errors (sensor-name substring and manifest key), corrected without production semantic changes. Accepted EDA/notebook/Phase2 verification/Stage A fits were not rerun. Independent arithmetic checks of retained new predictions and publication checks are recorded in the internal handoff. No fit retries with altered settings occurred.

Reproduction uses supplied private training data, existing exact frozen S03/account table, retained accepted Stage A private bundles/predictions and the approved experiment image; public synthetic tests need none of these private inputs. See [reproduction instructions](../../../docs/phase3_continuation.md). Private inputs/assignments/predictions/intermediate bundles and both Vietnamese notebooks are excluded from publication.

**Next gate:** independent review of this package, then explicit approval of the final model/imbalance strategy and final refit/artifact task. No final refit, final serving artifact, Phase 4 runtime, I04/I05/F06, recruiter submission or additional experiment scope was executed.
