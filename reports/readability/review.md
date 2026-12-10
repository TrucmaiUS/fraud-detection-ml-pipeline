# Reading the evidence through the notebooks

The six walkthroughs now connect each question to evidence, interpretation and an engineering
choice. This is a presentation revision of retained aggregate results and executed synthetic
examples. It changes no model, feature meaning, runtime behavior or historical numerical report.

All 34 previously displayed figure views were reviewed. The current edition contains 40 views:
the EDA panels were divided into more readable pages, and two retained performance comparisons
were made visible as figures. Every current view was inspected as a rendered image together
with its surrounding discussion. A view can contain several axes; the count is of complete
figures rather than individual panels. Companion language editions use identical executable
code and figure outputs; only the English notebooks are public.

| Notebook | Previous → current views | What the reader can now see directly |
|---|---:|---|
| [01 Data understanding](../../notebooks/01_data_audit_and_eda.ipynb) | 9 → 13 | Class medians/support, coverage percentages, co-occurrence values, account concentration and unequal positive-account support |
| [02 Features](../../notebooks/02_feature_engineering_and_preprocessing.ipynb) | 9 → 9 | Slot counts, missingness denominators, eight small recovered cases, imputed/scaled values and model-specific dimensions |
| [03 Model selection](../../notebooks/03_model_training_and_evaluation.ipynb) | 6 → 6 | Exact account counts, AP means, signed treatment changes, the selected UA configuration and both corruption AP values |
| [04 Streaming](../../notebooks/04_streaming_pipeline.ipynb) | 2 → 2 | Delivery responsibilities and the executed 1 clean / 4 recovered / 4 failed outcomes |
| [05 Reliability/performance](../../notebooks/05_reliability_and_performance.ipynb) | 4 → 5 | Component milliseconds, paired optimization endpoints, throughput, latency boundaries and backpressure effects |
| [06 Monitoring/extensions](../../notebooks/06_intelligent_monitoring_and_extensions.ipynb) | 4 → 5 | Novelty AUC, warning numerators/denominators, signed exact contributions and a failed performance objective |

## Figure changes and their evidence

### Data understanding: thirteen views

Three pages now show the fifteen numeric distributions with exact retained medians and finite
sample sizes. Class histograms use the same bins but separate class normalization. The full
Spearman heatmap keeps its −1 to +1 scale and prints only stronger off-diagonal relationships
to avoid unreadable dense text. Coverage bars print each class percentage. Separate sensor
and permission Jaccard heatmaps print all 164 cells with contrasting text and labeled colorbars.

Temporal lines annotate their peaks rather than every point. Account concentration prints
positive-session counts and shares, alongside between-account variance shares. Four training–
stream histograms print their medians/support. A diagnostic subset labels signed correlations
and variance shares. The split study now uses readable candidate names and an additional view
showing the selected folds' positive-account support. These are descriptive observations,
not causality, feature selection from the heatmap or an untouched evaluation.

Sources: [audit](../phase1/audit.json), [split feasibility](../phase1/splits.json).
Presentation: [EDA figures](../../analysis/eda_readability.py).

### Features: nine views

The extraction diagram has a clear reading order. Schema counts, missing-cell percentages,
sensor reporting percentages and matrix dimensions carry direct labels. The quality view
prints 4,422 clean / 8 recovered / 0 ineligible stream records so its tiny recovered segment
cannot be read as zero. Those are feature-stage counts, not newly computed risk scores.

The imputation example labels observed/imputed values, signed scaled values and training
statistics. Cyclic coordinates retain meaningful hour/weekday labels; the small one-hot heatmap
keeps all binary cell labels. The fit-before-split diagram still contrasts the correct and
leaky workflows. The full-UA 145-input study is explicitly distinguished from the selected
141-input model. These conceptual diagrams were not given invented quantitative labels.

Sources: [feature schema](../../configs/feature_schema.v1.json),
[retained feature verification](../phase2/verification.json), and the declared synthetic
fixtures in the notebook. No classifier or actual-data transform is fitted.

### Model selection: six views

Account bars print training and validation counts. Family and UA point plots print mean AP;
error bars are **descriptive sample SD across three development folds**, not confidence
intervals. Class treatments use human-readable names, signed changes and visible zero
references, with both families shown. The small LR oversampling improvement remains visible.

The major-only configuration is marked by a star and an explicit comparison with no UA:
the mean advantage is only about 0.00076 AP. The discussion explains why this bounded choice
retains source information without claiming statistical superiority. Positive-account
weighting retains its negative result. Corruption pairs print both AP values and their
selected-minus-reference differences; the conclusion is restricted to the four tested cases.

Sources: [family screen](../phase3/stage_a/results.json),
[class treatments/ablations](../phase3/continuation/bc_results.json),
[UA and corruption comparisons](../phase5/a14/results.json),
[positive-account weighting](../phase5/a15a/results.json).

### Streaming: two views

The architecture title explains what the bounded queue separates. The outcome bars print
counts from the executed fictional replay, including its small clean group. The surrounding
text explains genuine scores, empty failed risk fields, computed-versus-flushed counters,
incrementality, the completion race and cooperative cancellation. Diagram geometry remains
conceptual rather than implying measured throughput or durable delivery.

Source: the notebook's synthetic calls to the actual streaming coordinator and trusted artifact.

### Reliability and performance: five views

Component bars print milliseconds, while their discussion prevents summing overlapping
diagnostic boundaries. A new paired plot shows both retained before/after means for numeric
and one-hot major candidates in every fold. Throughput prints both means and the computed
2.540× matched ratio, with descriptive run SD. Latency prints P50/P95 for both applications
in separate labeled inference and end-to-end panels. Queue sensitivity prints all three P95
values so the small paced and capacity-one observations remain readable beside the large buffer.

Sources: [component profile](../phase5/a14/component_profile.json),
[paired diagnostic](../phase5/a14/candidate_performance.json),
[matched application summary](../phase5/release/benchmark_summary.json).
No benchmark or full replay was repeated for this revision.

### Monitoring and extensions: five views

The risk/novelty quadrants intentionally remain a conceptual illustration with no observed
points, counts or business thresholds. Novelty bars now print both methods' AUC and a chance
reference, exposing poor numeric-shift separation. Monitoring prints warning checks and
their denominators for controlled changes and legitimate unseen-account observations.
Exact explanation bars label positive and negative logit contributions on their common
scale; tiny positive terms remain readable without magnifying them misleadingly.

A new figure exposes the standalone NumPy microbenchmark's 13.10% median reduction against
its fixed 15% objective. The text preserves that failure and distinguishes it from later
context reuse and full optional throughput. Neither replaces verified default scoring.

Sources: [extension study](../phase7/study.json), [diagnostics](../phase7/diagnostics.json),
[microbenchmark](../phase7/microbenchmark.json),
[retained synthetic explanation](../final_integration/synthetic_demo.json).

## Narrative and statistical boundaries

All analytical Markdown was reviewed and rewritten around the reader's question rather than
development chronology. There are 121 Markdown cells per language. Transitions explain why
the next comparison is needed; interpretations connect selected numerical evidence to a
technical implication and its limits. Operational identifiers remain only for source traceability.

The discussion keeps grouped development separate from independent testing, fold/run SD from
statistical confidence, a risk score from a calibrated probability, novelty from confirmed
fraud and distribution warnings from predictive degradation. It also preserves unfavorable
subgroup results, numeric-shift misses, benign-rollout alerts and incomplete temporal histories.

The original historical figures and reports are intentionally unchanged. The new notebook
views read their aggregates instead of regenerating evidence. Within the notebooks, conceptual
geometry, binary one-hot meanings and cyclic relationships were retained where already useful;
only their readability and context were improved. Histograms label support/medians rather than
every bin, temporal lines label key peaks, and dense correlation cells are selectively labeled.

## Reproduction and verification

Run `make walkthrough-notebooks` in the pinned experiment environment. The presentation builder
uses the existing synthetic exercises and aggregate readers, blocks classifier fitting and
does not fit actual-data novelty references. It also compiles every code cell and validates
the saved notebook schema. Translations are supplied externally and remain outside publication.

All twelve notebooks ran in fresh kernels: 174 code cells total, zero error outputs. All six
language pairs have identical executable code and outputs after normalizing only ephemeral
temporary-directory names; figure PNGs match exactly. Independently reconstructed source
values match 245 captured numerical labels, with display rounding checked. Dense heatmap,
median, support and conceptual annotations were also reviewed in source and rendered form.

Targeted regression passed 192 tests; both release artifact checks passed. Runtime source,
configuration, dependencies, CI, fitted artifacts, frozen bindings, supplied files and all
historical aggregate reports remain unchanged. See the scoped machine-readable
[local verification record](verification.json). The existing
[CI workflow](https://github.com/TrucmaiUS/fraud-detection-ml-pipeline/actions/workflows/verification.yml)
checks the published revision separately.
