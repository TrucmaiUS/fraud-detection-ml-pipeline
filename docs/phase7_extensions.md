# Experimental intelligent-monitoring extensions

The opt-in [interview terminal menu](demo.md) presents these existing diagnostics and exact
model explanations. An optional observer captures novelty group deviations, upper-tail rank
and the genuine score for the same logical observation in a separate private file. The
existing CSV, explanation CLI and `extensions.jsonl` contracts remain unchanged. The observer
does not pause inference; presenter navigation reads captured evidence after completion.

The submission includes CI/demo and optional on-demand exact Logistic Regression explanations.
Novelty, recurring signatures, drift monitoring and the DirectInference/context-reuse path
remain experimental, opt-in and disabled by default. Behavioral features remain a feasibility
prototype. These extensions leave the default scoring path and primary output contract
unchanged. A separate later [parser compatibility update](release_artifact.md#parser-compatibility-update)
changes only input-error recovery and manifest bindings; both fitted model binaries,
schemas, preprocessing and streaming coordination are preserved. No supervised model was refitted. The [retained A17 study](../reports/phase7/review.md)
preserves positive and negative research evidence; the [integration report](../reports/final_integration/review.md)
records selective integration and current verification. The A17 branch remains available.

## Private-data-free start and CI

Use the existing Docker/Make prerequisites from the README, from the repository root:

```sh
make build dev-build
make release-test
make release-check artifact-check
make demo
make extension-smoke
make monitoring-demo
```

`demo` calls the real incremental application with nine synthetic sessions, validates EOF,
accounting and output columns, and displays one clean, four recovered and four failed rows.
Exit 3 belongs to the deliberately mixed replay; the validating demo itself exits 0. Failed
rows have an empty score. Temporary row outputs are deleted with the temporary directory.
No private source, frozen assignments, novelty profile or training is required.

The GitHub Actions workflow builds both pinned images, runs the complete regression suite,
checks both trusted artifacts and executes this demonstration. It has read-only repository
permissions, a SHA-pinned checkout action and no credentials or private data dependency.

## Reference novelty: unfamiliar does not mean suspicious

`extension_novelty.ReferenceNovelty` compares two fixed methods. The robust method uses
training-only medians and IQR (standard-deviation fallback, then 1 for constants),
`log1p(abs(value - median)/scale)` for observed numeric deviations, smoothed missingness
surprise for missing values, and smoothed categorical surprise with an unseen bucket.
The U01 projection excludes UA minor/patch; their original canonical slots are still
validated. Scores average within the six provenance groups, then equally across groups.
This limits sensor-feature-count domination, but does not remove within-group correlations
or guarantee sensitivity to every individual numeric change. Source deviations explain the
reference comparison; they are not classifier coefficients or causal explanations.
For Isolation Forest these drivers are input-deviation diagnostics, not an exact
decomposition of its forest score.

The second method fits a 100-tree Isolation Forest on those six group-deviation coordinates,
with seed 42, max_samples 256, n_jobs 1 and automatic contamination. Negated `score_samples`
gives larger values to more unfamiliar examples; no built-in forest classification
threshold is used. [API reference](https://scikit-learn.org/1.8/modules/generated/sklearn.ensemble.IsolationForest.html).

Each frozen outer training fold is partitioned by account into 80% proper-reference and 20%
calibration accounts, seed 42. Calibration is deterministically capped at 2,048 rows. Neither
outer validation nor stream data learns the reference, vocabulary or alert criterion.
The upper-tail rank is `(1 + count(calibration_score >= score)) / (n_calibration + 1)`;
ties are conservative. Values at most 0.01 set a high-novelty observation. This is a
reference-relative rank, not a fraud probability or a conformal coverage guarantee:
sessions within accounts are dependent. A classifier score below its training-reference
median only supplies a descriptive low-risk/high-novelty intersection; it is not a
production decision threshold or a probability calibration.

The two fixed methods are evaluated on all three account-disjoint S03 validation folds,
legitimate-account investigation burden, and separately applied raw-input shifts: handshake
times 3 and retry+5, truncated sensor JSON, a valid unseen transport category, and a hypothetical
UA major+100 rollout. Every shift goes through the production extractor and eligibility
policy. Shift-membership AUC measures unfamiliarity detection, not fraud detection. Labels
are used only for retrospective burden/support diagnostics. Repeated S03 development is
not untouched-test evidence. No threshold search rescues a failed preregistered objective.

DBSCAN and HDBSCAN are compared on fixed, explicitly synthetic separated patterns, and
DBSCAN also describes a bounded set of actual held-out alerts. Their clusters do not prove
emerging fraud. Runtime recurrence deliberately uses a simpler top-source signature over
the last 256 high-novelty observations; at least 3 sessions and 2 distinct account lookup keys
are required. Keys are per-run HMAC digests and are never emitted. Signatures are coarse
investigation candidates and can merge unrelated changes. They are observation flags,
not an automated notification, blocking or retraining mechanism.

## Bounded monitoring

`extension_monitor.WindowMonitor` stores 512 observations, requires 128 eligible observations
for distribution comparisons, and checks every 128 terminal records. Frozen training-reference
quantile bins, categorical vocabularies, missingness, risk and novelty histograms are not
updated from inference. Failed terminal rows enter the data-quality denominator even when
no feature distribution can be evaluated. The reference quality assumption is clean training
input, as verified for the supplied training source; other sources need an explicitly
reviewed quality reference.

Distribution warnings require JSD>=0.03 and either PSI>=0.20 or binned-CDF distance>=0.20;
missing-rate changes>=0.10, unseen-category rates>=0.05, or recovered/failed terminal-rate
increases>=0.10 also qualify. Two consecutive checks and a four-check per-condition cooldown
limit repeated monitor warnings. These are fixed engineering investigation criteria,
not tuned statistical guarantees. PSI/JSD use pseudocount 0.5; the binned CDF distance is
an approximation to KS and has no associated p-value. An exact two-sample KS comparison is
reported only as a separate descriptive diagnostic. Dependent observations and correlated
features prevent a simple multiple-testing or false-alarm interpretation.

The sidecar includes distribution warnings, quality counts, recurrence and its own failure/
timing counts. After a run it copies the unchanged coordinator's operational summary. It
does not implement online CPU monitoring, ground-truth feedback, concept-drift detection
or evidence that predictive quality has degraded. Legitimate unseen accounts can trigger
distribution warnings, which the actual fold diagnostics quantify.

## Exact classifier explanations

For transformed coordinate `x_j`, the fitted Logistic Regression contribution is
`x_j * coefficient_j`; intercept plus their sum equals the positive-class logit. Applying
the logistic function recovers its continuous risk score within 1e-12. Contributions are
also summed by canonical provenance. Missing masks, one-hot values and UA major are all
included in the exact transformed ordering. Global mean absolute contributions describe
this fitted classifier and this observed sample; they are neither causal feature effects
nor novelty-detector attribution. Synthetic examples can be shared; real individual
explanations remain private. On-demand explanation is available independently of replay.
The additive reference is zero in the fitted transformed coordinate system, not a typical
physical device or an independent intervention. See the executed
[synthetic explanation examples](../reports/phase7/synthetic_explanation.json).

## NumPy prototype and validated context

`extension_direct.DirectInference` wraps an already strictly loaded U01 artifact. It reuses
the unchanged medians, scaling parameters, missing masks, categorical lookup and classifier.
It checks the complete 69-slot frame with the existing authoritative validator, including
joint sensor/permission rules, then produces the exact 141-coordinate order. Missing,
unseen and all-missing-training-column behavior is preserved. Post-scaling overflow is
rejected as in the authoritative base transform. Classifier scoring still uses the existing
positive-class adapter; fused manual sigmoid prediction was not introduced because the
measured classifier cost is small. The stand-alone prototype must earn a material benefit;
parity alone is insufficient justification for maintaining another transform.

An additional bounded extension-only change stores one successfully validated record's
frame and transformed matrix. Advisory code can reuse them only for the **identical frozen
outcome object** after a genuine score. Public transform and novelty evaluation still
validate. A missing/different witness takes the validating path; ineligible input clears
the witness. The same one-worker architecture makes its lifetime unambiguous. The witness
is operational state, not part of a fitted artifact, and adds only one-record retained
memory. No protected core code, artifact integrity check, eligibility or score semantics
is bypassed. Separate configurations record initial hypotheses and the subsequent
redundant-work finding before their respective experiments.

## Opt-in application and failure boundary

`python -m fraud_pipeline.extension_replay --help` is a separate experimental CLI.
The default `fraud_pipeline.streaming` command remains unchanged. For example, inside the
serving image with the corresponding read-only input/model mounts and private outputs:

```sh
python -m fraud_pipeline.extension_replay \
  --input /input/stream.csv --model-dir /models --run-dir /outputs/new-run \
  --direct --sidecars --profile-dir /reference/compatible-profile \
  --profile-manifest-sha256 "$TRUSTED_MANIFEST_SHA256" \
  --profile-reference-id "$EXPECTED_REFERENCE_ID"
```

The reference is a **trusted local profile** with `profile.joblib` and `manifest.json`;
actual training references are intentionally not published. The caller pins both the manifest
checksum and expected reference identity. Before deserialization, compatibility checks bind
the model release and manifest/components, canonical schema, fitted output layout, all three
monitoring configurations, implementation hashes, runtime and reference identity. Component
size/checksum is checked against the same bytes passed to joblib. After loading, concrete
classes, finite learned state, counts/layout/calibration, fresh monitor state and fitted-state
hash are checked. Missing/incompatible profiles fail explicitly before any record is accepted.
A checksum is integrity relative to a trusted value, not authentication or safe loading of
untrusted pickle content. There is no automatic repair or reference fitting during serving.

An accepted A17 private reference can be explicitly packaged offline without fitting or
changing its bytes. In the pinned serving runtime, with existing trusted inputs mounted:

```sh
python -m verification.package_monitoring_profile \
  --legacy-profile /reference/accepted-a17.joblib --legacy-sha256 "$TRUSTED_A17_PROFILE_SHA256" \
  --model-dir /models --output /private/new-compatible-profile \
  --proper-rows 12366 --calibration-rows 2048
```

The aggregate counts above apply to the accepted A17 full reference. The command validates
its original checksum, source/configuration and fitted support, copies the exact existing
payload and emits reference/manifest pins. It rejects an existing destination. Legacy raw
joblib flags alone are no longer accepted by the streaming extension CLI. Reference identity
is bound to origin bytes, source, protocol and support; no account/session identities are
stored in the compatibility manifest. A synthetic demo reference is explicitly tagged
`synthetic_demo` and cannot be represented as the actual training reference.
`--no-explanations` disables local explanations; omitting `--sidecars` disables advisory
output, and omitting `--direct` uses the unchanged fitted inference path. No profile means
explanation-only sidecars; novelty and monitoring are not fabricated. The experimental CLI
preserves SIGINT/SIGTERM flag-based graceful drain, queue limits and core accounting.

Optional work finishes before the primary `scores.csv` write/flush. Optional errors are counted, disable the
affected component and are reported in `extensions_summary.json`; unexpected dispatch or
close failures are also isolated. Primary sink, schema, model and invalid-score failures
retain the original fatal behavior. Per-record private `extensions.jsonl` never changes
mandatory CSV columns. Core inference timing excludes sidecars; worker/end-to-end timing
includes optional work and still ends at the actual primary CSV flush, preserving C6.
An advisory observation can precede a later primary sink failure, so it explicitly does
not assert terminal delivery. Initial prototype post-flush measurements are diagnostic;
the final wrapper fixes this boundary before its integration measurements.
No durability or exactly-once guarantee is added.

Reference state is bounded by fixed feature/profile sizes and at most 2048 calibration
scores; monitor 512, recurrence 256, behavioral history 256 accounts×32 event times and 16
retry values, plus one inference witness. These bounds do not make the entire application
constant-memory: core first-occurrence identity tracking remains O(unique session IDs),
and output files grow with records.

## Behavioral feasibility, not model training

`extension_behavior.BehaviorHistory` emits prior-only observed session counts, time since
the previous usable event, retry summaries and changes in known sensor/permission/UA-major
representations. Account IDs are lookup keys only and never emitted as predictive values.
Cold starts have no fabricated prior statistics. Missing timestamps emit no time features;
late events do not move the last usable timestamp backwards. Retry history is explicitly
arrival ordered. Eviction creates a new cold start. A truncated time window returns a
lower-bound count with an explicit flag. Unknown permission identities and partial sensor
coverage limit change detection.

The actual training file is not temporally ordered; feeding it directly into this state
would create misleading history. A proposed future protocol computes prior-only features
separately within each frozen training/validation partition, sorts valid events by UTC and
original index, initializes held-out unseen-account state empty, and restores original
indices before evaluation. Missing/out-of-order policies, observation completeness,
history bounds and cold-start coverage must be reviewed first. No future session may
affect a prefix feature. This does not yet establish training-serving parity for a stateful
model; no such classifier fit or promotion is authorized.

## Reproduce the private-data study

Provision the original CSVs, unchanged private frozen S03 document and accepted U01 fold
bundle registry. They are deliberately absent from Git. With the repository mounted at
`/app`, source inputs read-only at `/data`, accepted evidence read-only at `/retained`, and
a new private destination at `/evidence`, use the pinned experiment image:

```sh
python -m experiments.extension_study --train /data/sessions_train.csv \
  --stream /data/stream_sessions.csv --frozen /retained/p1/frozen/s03.v1.json \
  --registry /retained/p5-a14/candidates-run02/serving_registry.json --output /evidence/study
python -m verification.extension_diagnostics --train /data/sessions_train.csv \
  --frozen /retained/p1/frozen/s03.v1.json \
  --registry /retained/p5-a14/candidates-run02/serving_registry.json \
  --study /evidence/study --output /evidence/diagnostics --model-dir /app/artifacts/releases/ua-major-i00-v1
```

These entrypoints reject existing destinations. Fit only the bounded novelty references;
never regenerate S03 or refit the risk classifier. Private fitted profiles/indices/scores
stay outside Git. Aggregate files still require publication review.
`verification.extension_performance` supplies matched micro/application measurements;
the review report records workload counts, image revisions, CPU/thread settings and
limitations. Run each measurement in a fresh CPU1 container, sequentially, with read-only
inputs/models and a new private output directory; reconcile every application result.

These historical research commands are not integration prerequisites. Use the frozen A17
snapshot `22b85a9` to reproduce its legacy benchmark/raw-profile command interface. Current
runtime execution requires the compatibility manifest described above. Selective integration
reuses the accepted research and benchmark evidence and runs fresh correctness checks only.
