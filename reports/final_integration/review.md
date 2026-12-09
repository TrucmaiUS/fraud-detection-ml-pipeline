# Final selective integration report

**Selective integration verification PASS; stop at the Final Submission Review Gate.**
The approved default remains Logistic Regression M02 / I00 / U01, release `ua-major-i00-v1`,
using the original verified FastCandidateInference. A12 and U01 artifact components, protected
feature/schema/preprocessing/model-loader/streaming core, frozen S03 bindings and private VI
files are preserved. The Phase 6 checkpoint `0eb47de` and A17 branch `22b85a9` remain available.
No classifier refit, new actual novelty fit, model search, profiling study or benchmark matrix
was executed. Recruiter submission is not performed.

## Integrated scope

| Function | Integration status | Default behavior |
|---|---|---|
| GitHub CI and clean/recovered/failed synthetic demo | Included | CI runs on main; demo is explicit |
| Exact LR logit contributions and provenance groups | Included, optional/on-demand | `make explain`; default scoring does not invoke it |
| Novelty, recurring source signatures, distribution monitoring | Experimental opt-in | Disabled; trusted compatible reference required |
| DirectInference and one-record context reuse | Experimental sidecar path only | Default U01 fast path unchanged |
| Behavioral history | Feasibility prototype only | No stateful classifier training or use in risk scoring |

The mandatory CSV remains `record_index,session_id,risk_score,status,issue_codes`, with
incremental terminal flush, original identity policy, genuine finite positive-class scores
and unchanged clean/recovered/failed semantics. Optional failures remain isolated; core
schema, invalid-score, model and primary sink failures remain fatal. C6 timing boundaries
remain at primary CSV flush. Nothing automatically blocks accounts or retrains a model.

## Monitoring profile compatibility

New `monitoring_profiles.py` accepts a trusted `profile.joblib` plus versioned `manifest.json`.
The caller supplies both the expected manifest SHA-256 and reference identity. Before
joblib deserialization, validation binds the supported U01 model release, full model manifest
and component identity, canonical schema/version, transformed layout, monitoring configuration,
implementation hashes, runtime and reference source/origin/protocol/support. The exact manifest
bytes whose checksum was verified are parsed once; exact verified component bytes are then
passed to joblib. Unknown versions, duplicate/nonstandard JSON, corruption and incompatible
identities fail before any record is accepted.

After loading, exact supported fitted classes, finite statistics, calibration shape/order,
category/histogram support, fresh monitor state, configuration and fitted-state hash are
checked. The existing accepted A17 reference was packaged without fitting or modifying its
payload bytes. No actual fitted reference, private manifest pins, identity keys or individual
stream outputs are published. Legacy raw-joblib CLI flags are rejected; explicit offline
packaging is documented. Checksums provide integrity relative to a trusted manifest, not
publisher authentication or safe untrusted pickle execution.

## Actual verification

| Check | Observed result |
|---|---|
| Complete regression suite | **520 PASS**, 0 failed/skipped, 64.23s; includes 36 new integration/profile tests |
| Initial targeted profile/extension suite | 98 PASS, 24.46s |
| Clean-checkout Docker/Make | build, release-check, artifact-check, demo, extension-smoke, monitoring-demo and explain PASS |
| GitHub integration CI | Fresh pinned builds, full regression, both artifacts, synthetic demo, gated incrementality/signals and intelligent monitoring demo PASS |
| Fresh default full replay | 4,430 accepted/genuine scores/finalized; 4,422 clean, 8 recovered, 0 failed/unfinalized/pending; EOF true, exit 0 |
| Fresh optional full replay | Same complete accounting and genuine output coverage; profile compatibility and reference-state invariance PASS |
| Independent offline batch vs each replay | Original ordering, identity/multiplicity, statuses/issues, finite range and source/artifact integrity PASS; max score difference **1.1102230246251565e-15**, rtol=atol=1e-12 |
| Default-path isolation | No DirectInference or experimental replay module imported by default streaming; fit APIs blocked; no experiment/analysis dependencies |
| On-demand explanations | 12 actual inputs including all eight recovered records: default-path score/logit parity PASS; individual results private |
| Failure isolation | Incompatible profiles rejected before acceptance; optional detector errors do not prevent core scores; primary failure/root semantics preserved |

Actual data verification used the anonymously cloned public implementation
`c059bdc8cb87b5ade38af814d8274661f14394b6`, built in its own new checkout. The original stream
and accepted reference were mounted externally/read-only; no training CSV, private frozen
assignments or unpublished risk model was needed. Public pretrained artifacts supplied all
risk-model state. Each replay loaded its model once; inference left fitted state unchanged.
Later final evidence edits do not alter source, configuration, tests, artifacts or runnable
README/Make commands. These are correctness/reproducibility runs, not new controlled
performance measurements. Historical performance evidence remains labeled with its original
workloads and limits.

The actual `make explain RECORD_INDEX=1 OUTPUT_ROOT=<new private directory>` output also
matches the first genuine default replay score. Exact linear contributions are model
attributions relative to transformed coordinates, not causal effects or an explanation of
why an input is truly suspicious.

## Synthetic intelligent-monitoring demonstration

`make monitoring-demo` builds a fictional reference from synthetic sessions and reuses the
committed U01 classifier. Its 265 synthetic replay rows produce 261 genuine scores (1 clean,
260 recovered) and four intentionally failed records; the demo validator exits 0. Default
and optional risk predictions agree within 1e-12. The run observes 260 high-novelty examples,
254 recurring-signature observations and one distribution-warning check. These counts
illustrate functionality only, not real-world alert precision or detection performance.
No private data is needed; only synthetic unsupervised reference preparation occurs before
serving, and all fit APIs are blocked during replay. Temporary demo references are not
published. [Executed synthetic summary](synthetic_demo.json).

Novelty means unfamiliarity relative to a reference. Distribution drift means an observed
reference-relative distribution change. Recurring signatures are repeated coarse source
patterns with multi-account support. **None confirms fraud or constitutes validated discovery
of emerging fraud clusters.** These outputs remain separate from mandatory risk scoring.

## Reproduction and retained limitations

From the repository root with the README prerequisites:

```sh
make build dev-build
make release-test
make release-check artifact-check
make demo extension-smoke monitoring-demo
# After supplying the original unlabeled stream:
make run EXPECTED_RECORD_COUNT=4430
# Optional, private on-demand output:
make explain RECORD_INDEX=1 OUTPUT_ROOT=../private-explanation
```

For private monitoring profile packaging and explicit opt-in commands, use the
[extension guide](../../docs/phase7_extensions.md). Fresh actual verification is implemented
in `verification/final_integration.py`; it requires the original stream and accepted private
reference checksum, writes raw evidence outside the repository, and performs no fitting.
[Replay evidence](replay.json) · [test/CI metadata](verification.json).

All positive and negative [A17 results](../phase7/review.md) are retained unchanged. In particular,
both novelty methods missed the predefined numeric-shift objective; stand-alone NumPy did
not meet its microbenchmark improvement gate; benign UA rollouts can look highly novel;
actual density clustering did not establish emerging fraud groups. Fresh replay novelty
still flags the two timestamp and two sensor anomalies but not the four numeric anomalies,
while all eight are genuinely scored by the core. [Aggregate recovery accounting](recovery_novelty.json).
No thresholds or representations were changed to hide these results.

Account concentration, sparse retrospective subgroup support, repeated S03 selection bias,
absence of untouched/temporal/stream-label test evidence, uncalibrated scores, advisory false
alerts/misses, trusted-joblib assumptions, cooperative cancellation, flush-not-durability and
O(unique session IDs) identity memory remain. Experimental extensions are disabled by default.
Final repository/publication identity is recorded in the release handoff; submission to the
recruiter requires separate explicit authorization.
