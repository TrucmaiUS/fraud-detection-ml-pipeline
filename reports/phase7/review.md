# Phase 7 extension decision package

**Status: implementation and bounded evaluation complete; awaiting independent review and explicit extension integration decisions.** Main remains the accepted submission-ready `0eb47de9e190d4ee3ee5b15ffa067416058e2006`. No merge, default change, classifier refit, artifact overwrite or recruiter submission has occurred. Both A12 and U01 artifacts and protected production source/configuration bytes are preserved.

## Recommendation

Integrate CI/synthetic demo and on-demand exact LR explanations first, subject to review. Keep distribution monitoring opt-in with documented warning criteria. Retain robust novelty as an **advisory investigation prototype**, not a validated fraud detector: it misses the preregistered numeric shift and flags benign version rollouts. Do not add Isolation Forest or automatic density-cluster alerts to the default path; the added complexity has not shown sufficient benefit here. Behavioral features remain feasibility work.

Validated-context reuse makes combined optional extensions practical without changing U01 risk scores. It is an extension-only candidate for review, not automatic approval to replace the verified serving implementation. Stand-alone NumPy inference failed its own 15% microbenchmark gate, so maintaining a second transform solely for its small isolated gain is not recommended. No further optimization or modeling search was opened.

## Implemented components and invariants

- Private-data-free GitHub Actions: pinned Docker builds, full regressions, both artifact integrity checks, synthetic 9-row demo, plus explicit extension incremental/signal smoke target.
- Separate robust-reference and Isolation Forest novelty methods, reference-relative ranks, low-reference-risk/high-novelty observations and bounded multi-account source-signature recurrence.
- Frozen-reference histogram/missingness/unknown-category/quality/risk/novelty monitoring with minimum support, repeated-evidence and cooldown rules.
- Exact additive classifier logit contributions, provenance groups and executed public synthetic examples.
- A separate NumPy U01 transform and one-record validated-context reuse; all 69 canonical slots, joint constraints, public validation, 141-coordinate order and positive-class score adapter remain enforced.
- Bounded prior-only behavioral history prototype and actual ordering/completeness audit, without stateful classifier training.

Mandatory `scores.csv` columns, original identity reservations, eligibility and core fatal/recovery policies are unchanged. Optional observations do not assert terminal delivery. Final advisory work is isolated before terminal CSV flush so the original C6 timestamps remain correct. Optional dispatch, component, diagnostic and close failures cannot mask a primary sink/root failure. SIGINT/SIGTERM use the same flag-based graceful-drain contract. No stream-derived learning or fitting occurs during serving.

## Account-disjoint novelty results

All 15,368 original validation sessions retain their exact frozen S03 indices, labels and account separation. Each outer training partition supplies 80% proper-reference and 20% calibration accounts, seed 42; calibration is capped at 2,048 rows. The two fixed methods and 1% upper-tail rank criterion were recorded before execution. Labels enter only retrospective diagnostics. Accepted U01 fold bundles are checksum-bound to the retained registry and frozen index fingerprints; no supervised fit is performed.

| Method | Legitimate alerts, folds 1 / 2 / 3 | Unweighted mean | Numeric-shift alert rate, folds 1 / 2 / 3 |
|---|---|---:|---|
|Robust group distance|1.0355% /0.8855% /0.7691%|0.8967%|1.77% /1.50% /1.26%|
|Isolation Forest|2.3350% /1.1120% /0.9310%|1.4593%|5.80% /5.01% /4.03%|

Both pass the fixed legitimate-burden screen; **both fail the predefined numeric-shift sensitivity objective**. No threshold was adjusted afterward. Robust distance flags 100% of separately applied sensor-truncation, unseen-category and hypothetical UA-major rollout shifts. Isolation Forest flags 11.45–16.99%, 30.31–41.07% and 2.48–2.88%, respectively. The numeric shift changes handshake×3 and retry+5; averaging deviations across many coordinates can dilute such changes. Windowed per-feature drift checks complement that limitation.

Robust and forest references identify 24/23/19 and 43/21/18 low-reference-risk/high-novelty validation sessions. These are investigation candidates, not confirmed suspicious sessions. A benign application rollout can be highly unfamiliar. Positive-label novelty coverage is only 1.86–6.10% for robust and 10.23–15.02% for forest, confirming that unfamiliarity is not a substitute for the supervised objective.

![Novelty diagnostics](novelty_diagnostics.png)

Source: actual account-disjoint development folds and executed controlled raw-input shifts. Rank thresholds are training/calibration-only. Shift-membership AUC in [study.json](study.json) measures identification of modified inputs, not fraud detection. Legitimate account-support/rate distributions are reported per fold; sparse account observations and dependent sessions prevent nominal false-alert or conformal-coverage guarantees.

DBSCAN and HDBSCAN each recover four deliberately separated synthetic patterns (ARI 1.0). Fixed DBSCAN on actual held-out alert coordinates instead finds a single broad cluster in each fold (64/49/42 alerts), giving no convincing emerging-pattern separation. Runtime therefore uses simple top-source signatures with at least 3 sessions and 2 distinct account keys in a 256-alert buffer. These signatures are coarse and can merge unrelated changes; repeated sessions are not independent fraud evidence. One pinned-runtime HDBSCAN default-copy FutureWarning was retained, without a result-driven settings change.

## Monitoring, explanations and behavior

Controlled numeric, missingness and unknown-category shifts first warn after 256 observations; the reference-resample baseline has zero warnings in 16 checks. Legitimate unseen-account windows still warn in 3/38, 4/37 and 2/38 checks. These are distribution-change investigation warnings, not concept drift, causality or predictive degradation. Fixed missing-category representation is distinct from unseen values even when the reference contains no missing categories; no inference vocabulary learning occurs.

The final 10,000-observation synthetic allocation check stores at most 512 monitor rows, 256 recurrence events and 256 behavioral accounts. Python allocations rise from 1,554,074 bytes at 2,000 observations to 1,559,525 at 10,000; peak 1,603,306. This excludes pre-existing/native allocations. Fixed buffers do not make the entire application constant-memory: core identity tracking still grows with unique session IDs and output files grow with records.

Exact 141-coordinate LR logit contributions reconstruct all 15,368 frozen validation scores within 1e-12, with six canonical provenance groups. The additive reference is zero in transformed coordinates, not a typical physical device or an independent intervention. Global contributions are sample/model dependent and noncausal; novelty source deviations are separate diagnostics and are not exact forest attributions. [Synthetic explanations](synthetic_explanation.json) use five public toy inputs only, not representative labeled examples or calibrated probabilities. Real individual explanations remain private.

Training has 7,678 adjacent timestamp backsteps and 14,641 arrivals older than that account's previous maximum event time. The stream has 4,428 valid timestamps, two missing and no timestamp backsteps. Median usable prior intervals are about 260,263 s in the unsorted training replay and 14,255 s in the stream; observed history is not guaranteed complete. The prototype reuses production timestamp acceptance, emits prior-only statistics, flags lower-bound counts, treats late/missing time explicitly and bounds state. A future evaluation must sort within each frozen partition, keep held-out histories separate/initially empty, restore original indices and review arrival/event-time differences. No stateful model fit or promotion is authorized.

## Performance: retain both positive and negative evidence

Pinned Linux x86-64/Python 3.12.16 serving runtime; CPU quota 1; BLAS/OpenMP/NumExpr threads 1; one producer/one worker; queue 64; unthrottled; per-record CSV and sidecar flushes. Microbenchmarks warm the same 32 actual inputs (24 original sessions plus all eight recovered examples) and use 3 ABBA rounds, 192 observations per path. The first and final stand-alone NumPy measurements show 8.4% and 13.1% median raw-to-score reductions, both below the fixed 15% gate. The final micro medians are 33.441→29.059 ms. Schema validation alone has 22.118 ms median, typed allocation 0.913 ms and classifier 0.149 ms. Fused manual classifier math was not justified.

The initial sidecar repeats full validation and fitted transformation. One preregistered follow-up reuses the identical already-validated immutable outcome's frame/matrix; public APIs still validate, stale/ineligible witnesses cannot be reused, and original fitted state is untouched. This also corrects the initial prototype's post-flush timing ordering. The following repeated workload includes all inline advisory work:

|512-row prefix, three runs per configuration|Mean scored/s|Sample SD|Observed range|Mean worker-span P50 ms|Mean worker-span P95 ms|
|---|---:|---:|---:|---:|---:|
|Unchanged U01 core|27.283|0.366|26.922–27.654|34.736|51.769|
|NumPy prototype, no sidecars|30.980|2.208|28.762–33.178|30.564|44.078|
|Initial sidecars (diagnostic)|10.371|0.062|10.322–10.441|92.435|127.308|
|Final context-reuse sidecars|29.705|2.621|26.711–31.584|32.324|44.948|

Mean diagnostic worker-span P50 falls by 65.03%, passing the fixed 30% context-reuse gate. Both spans cover dequeue through completion of all inline work; initial prototype values are **not C6 primary-flush proof**, while final timings end at the actual CSV flush. The revision includes context reuse and the required ordering correction, so the entire change is reported together rather than attributing every microsecond to one operation.

![Application cost](application_cost.png)

Source: matched 512-session prefix, three measured runs/mode, fixed configuration. Whiskers are min–max ranges, not confidence intervals. Measurements are sequential on a shared host; source/image revisions and execution order are retained privately. Do not add historical optimization percentages or treat these numbers as hardware-independent capacity.

|Full original 4,430-row workload, one run per revision/configuration|Observed scored/s|
|---|---:|
|bench/full-all|10.839|
|bench/full-direct|35.821|
|bench/full-monitor|16.077|
|bench/full-original|33.044|
|context-bench/full-all|27.162|
|context-bench/full-direct|32.141|

The final full sidecar run is 27.162/s versus 32.141/s for the final direct core-only path: an observed 15.49% throughput cost, based on one full run each. This supports optional operation, not free observability or a production SLA. Final sidecar child peak RSS is 155.77 MiB versus 154.30 MiB direct-only. Cgroup peaks and CPU times in [application.json](application.json) include the fresh supervisor plus child and are captured before reconciliation.

All 18 application measurements (12×512 plus 6×4,430) independently reconcile output order, identities/multiplicity, statuses/issues, genuine finite score range, source/artifact integrity and offline batch scores. Each full replay observes 4,430 accepted/scored/finalized, 4,422 clean, 8 recovered, 0 failed/unfinalized/pending, EOF true, exit 0, one artifact load and unchanged fitted classifier state. Maximum score difference is 1.1102230246251565e-15 at `rtol = atol = 1e-12`. Final detector state and monitor reference remain unchanged, and no optional failures are observed.

The final stream sidecar flags 49 high-novelty sessions, 10 also below the training-reference risk median, 43 recurring-signature observations and 9 warning checks out of 34. Drivers are 45 categorical-surprise, 2 timestamp and 2 sensor observations; the categorical flags are not necessarily unseen categories. Fixed-reference thresholds were not learned from these results. [Recovery novelty accounting](recovery_novelty.json) reports all eight actual damaged inputs in aggregate. The stream has no labels: none of these counts establishes fraud accuracy or warning precision.

Core inference timing includes production extraction plus fitted preprocessing/classifier, excluding validation/identity/sink as in the accepted C6 instrumentation. Final worker/E2E timing ends at primary flush and includes optional work; queue/E2E also reflects unthrottled backpressure. Reservoir 8,192 retains all observed latency samples, so these quantiles are exact for these finite runs. The existing extractor profiler remains present equally in application measurements; component microbenchmarks use lightweight timing without intrusive profiling. Core model-startup timing is distinct from full process wall time, which includes imports/reference loading. CPU/memory and sampled Python-allocation boundaries are deliberately separate.

## Verification and reproduction

- **PASS:** 484 complete regression tests in 63.28 s; 63 extension tests separately in 15.89 s. No failed/skipped tests. This extends, rather than replaces, the accepted 421-test suite.
- **PASS:** actual `make demo extension-smoke release-check artifact-check` in the serving image. Synthetic statuses 1 clean/4 recovered/4 failed, genuine flushed score before gated producer EOF, real SIGINT and SIGTERM with exit 130/healthy accepted drain, both immutable trusted artifact checks, no fitting.
- **PASS:** exact canonical/transform parity, score 1e-12 parity, metadata/schema/joint-rule rejection, missing/unseen/all-missing behavior, state invariance, component-failure isolation and first-root preservation.
- **FAIL (research objectives):** both novelty numeric-shift sensitivity gates; stand-alone NumPy 15% micro gate. These do not constitute core correctness failures and were not tuned away.
- **NOT IMPLEMENTED / NOT AUTHORIZED:** stateful classifier, supervised refit, new risk-model selection, automatic blocking/retraining, default release replacement, main merge or recruiter submission. Exact forest attribution, online label feedback and causal/concept-drift claims are absent.

Use [extension methodology/commands](../../docs/phase7_extensions.md), [fixed initial protocol](../../configs/extensions.a17.v1.json), [context-reuse protocol](../../configs/extensions.context.a17.v1.json), [study aggregates](study.json), [monitor/memory diagnostics](diagnostics.json), [microbenchmark](microbenchmark.json) and [all application measurements](application.json). `make build dev-build release-test release-check artifact-check demo extension-smoke` uses no private data or production retraining. Actual novelty research reproduction requires the original private sources, frozen assignments and accepted fold bundles; those assets are intentionally not distributed. GitHub Actions at implementation snapshot `e31119239e030254348ed693c12ab92aa3562a08` completed successfully, including fresh pinned builds, the full regression suite, both artifact checks, synthetic demo and the gated-output/SIGINT/SIGTERM step: [successful workflow run](https://github.com/TrucmaiUS/fraud-detection-ml-pipeline/actions/runs/48351897105). Exact execution metadata is recorded in [verification.json](verification.json). Later evidence-only documentation does not change the verified implementation.

## Limits and integration decision

Repeated S03 development/selection bias and sparse account support remain. There is no untouched labeled test, independent temporal test or stream-label evaluation. Reference novelty detects some unfamiliar input patterns while missing others; benign unseen accounts/releases can trigger alerts. Static source signatures are coarse, and synthetic separated clusters do not validate emerging fraud discovery. Monitor thresholds are fixed engineering choices without a multiple-testing guarantee. Sidecars add CPU/latency/output volume and retain trusted private reference state; joblib checksums provide integrity relative to a trusted hash, not authenticity or safe untrusted deserialization.

Public content contains synthetic row examples and reviewed aggregates only. Actual rows/IDs/predictions/explanations, reference profiles, retained bundles and detailed logs stay private; all five Vietnamese notebooks and the report translation remain exact-ignored/untracked and byte-preserved. Review this package before choosing extensions to integrate. The submission-ready release remains the executable fallback; no automatic promotion follows this report.
