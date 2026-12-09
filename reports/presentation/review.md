# Presentation and technical walkthrough review

This update changes documentation, learning-notebook generation and presentation figures.
Runtime source, fitted artifacts, feature semantics, frozen evaluation contracts, dependencies,
Docker targets and CI are unchanged from the verified integrated technical release
`84070b8125b624f610523fb78af66a61364a9cd8`. The preserved core checkpoint remains
`0eb47de9e190d4ee3ee5b15ffa067416058e2006`. No classifier or actual-data novelty model was fit;
historical experiments, replays and benchmark matrices were not repeated for presentation.

## Visual review and changes

All 22 pre-existing public report PNGs and every notebook visualization were reviewed.
Historical report figures and numerical JSON reports retain their original bytes. They have
different stage-specific palettes; uniform recoloring would obscure provenance without adding
evidence. New notebook figures and separate presentation exports share DejaVu Sans, readable
type sizes, white backgrounds and accessible blue/orange accents, with green/purple/gray for
additional labeled categories. Titles state the evidence boundary; labels/position/markers
provide distinctions beyond color. Bars retain zero baselines; signed changes retain zero
reference lines; point comparisons show their numeric axes. Fold/run SD is descriptive, not CI.

| Existing material | Review and resulting presentation |
|---|---|
| `phase1/figures/structured_distributions`, `raw_coverage`, `cooccurrence`, `relationships` | Retained observed distributions/associations. Full-size originals remain available from notebook 01; separate class normalization and descriptive interpretation are explicit. |
| `phase1/figures/temporal_provenance`, `train_stream` | Retained separate temporal sources and unlabeled distribution comparisons; no timezone/spoofing or hidden-accuracy interpretation. |
| `phase1/figures/account_dependence`, `feature_highlights`, `split_composition` | Retained anonymous account-dependence/split diagnostics; new concise concentration summary below. |
| `phase3/stage_a/comparison` | Retained actual fold points/mean segments. Notebook 03 highlights LR among gray alternatives; fold SD is labeled. |
| `phase3/continuation/imbalance`, `ablation`, `robustness`, `serving`, `subgroups` | Retained paired changes, controlled corruption and measured component boundaries. Notebook 03 explains treatments/ablations and their limitations. |
| `phase5/a14/fold_comparison`, `corruption_comparison`, `performance_diagnosis` | Retained grouped candidate/robustness/diagnostic observations. Selected major-only candidate gains a distinct star marker; legends no longer overlap notebook bars. |
| `phase5/a15a/matched_performance` | Retained candidate-only ABBA result; notebook 03 adds a negative weighting-result chart, separate from latency. |
| `phase5/release/matched_application_benchmark` | Retained controlled application evidence; new throughput/queue-latency summary below with full measurement boundary. |
| `phase7/novelty_diagnostics`, `application_cost` | Retained positive and negative extension evidence. Notebook 06 adds shift-membership AUC, warning counts, conceptual risk/novelty and synthetic exact contributions. |
| Notebook 02's nine diagrams/charts | Shared palette/typography, synthetic versus observed labels preserved, sensor legend outside data. Original feature-stage dimensions remain historical, not the selected 141-input layout. |
| Notebooks 03–05 | Shared rendering style, selected-model accent/marker, legends outside crowded plots; source data and numerical findings unchanged. |

Report paths in the table are relative to `reports/` and omit `.png` for readability.
Historical multi-panel EDA figures are dense by design; open the full-resolution original
for detailed labels. They were not recomputed merely to match a new theme.

## Separate synthesis figures and sources

| Presentation export | Retained source and interpretation |
|---|---|
| [Data concentration](figures/data_concentration.png) / [SVG](figures/data_concentration.svg) | [Observed training audit](../phase1/audit.json): 646/15,368 positives, 583/646 in six accounts; remaining 63 positives in 48 positive-containing accounts. |
| [Serving trade-offs](figures/serving_tradeoffs.png) / [SVG](figures/serving_tradeoffs.svg) | [Controlled benchmark summary](../phase5/release/benchmark_summary.json): three full runs/release, CPU1/queue64/unthrottled, mean throughput and descriptive SD; mean exact per-run inference/end-to-end P95. Not a new benchmark or isolated optimization effect. |

Recreate only these presentation files with `python -m analysis.presentation` inside the
pinned experiment environment, with `reports/presentation/figures` writable. PNG exports use
240 DPI and SVG retains scalable text. Jupyter inline images use 140 DPI. Historical report
files are separate and are not written by this module.

## Notebook reading order and execution

Read [01 data](../../notebooks/01_data_audit_and_eda.ipynb) →
[02 features](../../notebooks/02_feature_engineering_and_preprocessing.ipynb) →
[03 evaluation](../../notebooks/03_model_training_and_evaluation.ipynb) →
[04 streaming](../../notebooks/04_streaming_pipeline.ipynb) →
[05 reliability/performance](../../notebooks/05_reliability_and_performance.ipynb) →
[06 monitoring](../../notebooks/06_intelligent_monitoring_and_extensions.ipynb).
The first two retain historical research narratives with current reading/concept notes;
later notebooks connect implementation, retained evidence, interpretation and decisions.

Notebook 06 explains robust-distance and Isolation Forest methods, numeric-shift failure,
window monitoring, recurring signatures versus validated fraud clusters, exact LR contributions,
direct NumPy/context-reuse findings, temporal leakage in behavioral history and final optional
integration. Its conceptual quadrants and individual explanation are clearly synthetic.
It loads public aggregates and the existing classifier; novelty/reference fit APIs are blocked.

All six English notebooks and their local translated counterparts executed in fresh kernels
under the pinned Linux/Python 3.12.16 experiment runtime: 156 code cells total, no error outputs,
no classifier fits and no new novelty-reference fits. English notebooks contain 25 embedded
figures; notebook 01 links nine retained report figures. Executable code is identical across
each pair; outputs agree after normalizing ephemeral temporary-directory names. The translated
files and personal study/run guides remain private and are not required by public reproduction.

```sh
make dev-build
make walkthrough-notebooks
```

The target now executes all six English walkthroughs. Notebook 02 uses tiny synthetic
preprocessing fits to explain medians/scaling/encoding; no actual-data preprocessing or
classifier training occurs. Historical aggregate reports are read, not regenerated.

## Targeted validation and preserved technical evidence

- Fresh notebook execution, schema validation, sequential execution counts and rendered
  image/table inspection; EN/translation code and output equivalence.
- 192 relevant regression checks passed (analysis, features, preprocessing and integration/profile
  boundaries), 0 failed, in 21.66s. Existing artifact-check and release-check both passed.
- Documentation/local-link, public-identifier/secret-pattern, exact-ignore/untracked and
  protected-byte checks are recorded in [verification.json](verification.json).
- The existing CI workflow remains unchanged and runs the complete regression suite,
  both trusted artifact checks and synthetic core/optional demos on publication.

The unchanged technical release's full 520-test/fresh full-stream/CI evidence is retained
in the [integration review](../final_integration/review.md); operational performance evidence
remains in the [matched benchmark](../phase5/release/benchmark.md). This presentation update
does not claim a fresh actual-data replay, retraining, benchmark or new generalization result.

Persistent limitations remain: positive-account concentration, repeated development selection,
no untouched temporal/hidden-label test, uncalibrated scores, novelty misses/benign rollout
alerts, trusted-joblib assumptions, growing identity state, cooperative cancellation and
flush without durability. Personal acceptance and actual recruiter submission remain separate.
