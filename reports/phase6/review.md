# Reproducibility and submission-readiness review

**Technical reproducibility and reviewer-readiness checks: PASS.** The complete public presentation snapshot was independently checked out anonymously
and executed as described below. Publication proof for the final evidence-only commit
is recorded in the handoff; no recruiter-facing submission has occurred.
The frozen technical release remains `411adf4344b6542e25a0e48eac37b111e9734230`:
unweighted major-only Logistic Regression, `ua-major-i00-v1`, artifact format 2.0.0.
No fitted artifact, protected inference/core, feature contract, estimator configuration,
weighting, architecture or dependency pins were changed. No classifier was fitted.

## Genuine anonymous checkout and fresh serving build

A new anonymous public clone was created in a directory containing spaces at commit
`9d815ae` (a packaging-only Make/ignore update after the frozen technical release).
It contained no CSV, private internal evidence, frozen assignments, training journal
or unpublished model. Both committed artifact versions and source/config bindings matched.
The original stream was separately mounted read-only; output had a separate writable root.

Actual supported Docker-first commands from that checkout:

```sh
make help
make build BUILD_FLAGS="--no-cache --pull" SERVING_IMAGE=fraud-pipeline-serving:a16-clean
make release-check SERVING_IMAGE=fraud-pipeline-serving:a16-clean
make run SERVING_IMAGE=fraud-pipeline-serving:a16-clean \
  INPUT_FILE="/external supplied files/stream_sessions.csv" \
  OUTPUT_ROOT="/private output" RUN_DIR=selected-full EXPECTED_RECORD_COUNT=4430
make artifact-check SERVING_IMAGE=fraud-pipeline-serving:a16-clean
```

Paths above are portable equivalents of the exact host/container argv retained privately.
The no-cache/pull build took 65.698s, downloaded and installed all nine exact serving pins
and did not rely on old serving/dependency instruction layers. The immutable digest-pinned
base may already exist in the engine's content-addressed store. This used the same host
Docker engine, not a separately provisioned physical machine or empty global image store.

Official default inference completed with 4,430 received/accepted/genuine/finalized,
4,422 clean, eight recovered, zero failed/unfinalized/pending, load once, fitted state
unchanged, EOF true and exit0. Independent original logical-row/order/identity/multiplicity/
status/issue/finite-range reconciliation and offline batch parity passed, maximum difference
1.1102230246251565e-15 at rtol=atol=1e-12. Input and artifact bytes were unchanged.
The new replay establishes runnable behavior, not a new controlled speed benchmark or
unlabeled-stream accuracy result.

The preserved reference passed its artifact check and an explicit `MODEL_DIR=artifacts`
Make replay of five public synthetic sessions (one clean/four recovered, five genuine
scores, EOF/exit0/state unchanged). Accepted full reference benchmarks were not repeated.
See [machine-readable clean-run evidence](clean_checkout.json). The fresh-build image identity,
actual durations and component hashes are recorded there.

## Reader-facing presentation and supplementary walkthroughs

The primary README now starts with pretrained inference, exact Quick Start, four distinct
kinds of evidence, architecture/lifecycle diagrams and clear output/failure semantics.
Feature engineering, account-grouped evaluation, final selection, localized optimizations,
uncertainty and production/100× trade-offs follow. Internal approval chronology is not a
prerequisite; historical developer commands/evidence remain in the developer guide/reports.

Three new English walkthroughs and corresponding private Vietnamese editions use identical
executable cells. Across each edition:25 code cells / 11 figures, fresh kernels and zero error
cells, with all classifier fit APIs blocked. They read retained public aggregates and use
synthetic records for streaming demonstrations; they do not rerun predictive experiments,
full benchmarks or private datasets. Original notebooks01–02 remain historical snapshots.
[Executed notebook evidence](notebooks.json) records counts, metadata, matching EN/VI
outputs and execution warnings. [Privacy review](privacy_review.json) covers known identity/
secret/path patterns, history and translated-file boundaries. Final public-checkout
execution is recorded after publishing the complete walkthrough source.

## Requirement traceability and submission boundary

[Public paraphrased traceability](../../docs/requirements.md) maps assignment requirements
to source/docs/evidence. The private canonical matrix verifies exact source excerpts for
R01–R22; the original assignment is not redistributed. Queue size, metrics, artifact version
and extra test cases are engineering choices, not requirements attributed to the assignment.

The required submission is the public GitHub link containing source, pretrained model,
Makefile and README. It does not separately require a ZIP, raw CSV or individual scored
output email. Scores are inspectable locally and can be supplied through an authorized
private channel if explicitly requested. No email or recruiter-facing submission has been
sent. A private draft/checklist is prepared; recipient/channel must be confirmed by the user.
Reviewer access to the supplied stream remains an explicit unverified external assumption.

## Preserved limitations

Grouped development CV, repeated S03 model selection, sparse retrospective outside-six
support, no untouched/temporal/hidden-label test and uncalibrated ranking-score semantics
remain. Recovery is not predictive reliability. Host-specific benchmark results are not
an SLA; queue/reservoir bounds do not prove infinite-stream constant memory; native I/O
cancellation is cooperative; flush is not fsync/exactly-once durability. Trusted joblib and
manifest integrity are not publisher authentication or safe untrusted deserialization.
Build metadata/file modes may differ across hosts even with identical code/config bytes.

## Final reviewer-perspective walkthrough (T17 preparation)

| First-time reviewer task | Checked location / behavior | Outcome |
|---|---|---|
| Understand problem and approach quickly | README opening: pretrained session-risk classifier, four raw sources, bounded incremental pipeline | PASS |
| Find the correct release and ordered commands | Quick Start/default ua-major-i00-v1, manual Docker/data prerequisites, explicit reference alternative | PASS |
| Run without training | Actual anonymous clone/fresh serving build/default release-check/full original replay; no train/frozen/journal/cache copied | PASS |
| Interpret output | Five columns, clean/recovered/failed meanings, empty failed score, JSON issues, summary/exit meanings | PASS |
| Inspect predictive evidence and selection | Notebook03 and linked retained fixed-family/imbalance/ablation/UA/account/corruption reports | PASS |
| Inspect reliability and performance | Notebook04/05, full verification and matched benchmark with boundaries/resources | PASS |
| Recognize uncertainty | Grouped development vs untouched test, outside-six sparsity, score coverage vs accuracy, noncalibrated scores, operational gaps | PASS |
| Locate exact submission materials | Public repository with source/pretrained artifact/Makefile/README; generated individual scores remain private | READY / NOT SENT |

This is an implementer read-through plus actual command execution, not a claimed external
usability study. Requirement-to-evidence mapping distinguishes original assignment text
(private exact excerpts) from public paraphrases and additional engineering choices.
All local narrative links were checked. Docker setup links point to official documentation.
Historical reports/earlier notebooks retain original chronology rather than silently changing
conclusions. The primary README requires no knowledge of internal approval identifiers.

Only necessary packaging mechanics changed: a Make BUILD_FLAGS passthrough for genuinely
uncached serving builds, a supplementary notebook target, and exact ignores for three new
private translations. No protected runtime component or fitted artifact changed. Versioned
loader/runtime/config/component checksum checks remain strict. No model research restarted.

The final complete package is anonymously checked out and executed at its exact commit
before the handoff declares Phase 6 verified. Source/artifact/runtime identity is compared
with the frozen technical release; documentation-only differences are disclosed. Full raw
commands/logs/individual outputs and the unsent email draft remain private.

No mandatory technical submission blocker was found in the checks above. External reviewer
access to the original supplied stream and the correct recipient/channel remain user-side
assumptions to confirm before sending. The required package is the public repository link;
no raw dataset or individual scores are automatically attached. Stop at the user’s Final
Submission Review Gate; no submission action is implied.

## Complete-package clean checkout and final execution

After publishing the complete presentation/walkthrough package, a second genuinely new
anonymous checkout executed exact commit `ae477661778ee49c1fdf8edddb0598dc4e0062c7`.
It did not copy private evidence or an unpublished model. Serving was built again with
`--no-cache --pull` (334.657s; network downloads slower than the first run), then
`make release-check` passed. The original stream was provisioned exactly as in the primary
Quick Start into ignored `data/`, after the build. `make run EXPECTED_RECORD_COUNT=4430`
used the default selected release and default `outputs/`; it exited0 after152.460s wall
for the Make/Docker command. This is reproduction evidence, not a new controlled benchmark.

Independent reconciliation again passed all4,430 original logical rows, identity/order/
multiplicity/status/issues/finite range, 4,422 clean/eight recovered/zero failed, EOF,
load once, fitted state and input/artifact integrity; maximum batch/stream difference
1.1102230246251565e-15. The reference artifact check passed. A pinned experiment image
was built through the documented optional `make dev-build` target (413.107s, including
dependency downloads), then the **full421 tests passed in39.42s, zero failures/skips**.

`make walkthrough-notebooks` executed all three English notebooks from fresh kernels
using only this public checkout and committed aggregates/artifacts:25 code cells,11 figures,
zero error cells, zero classifier fits. The regenerated notebook files matched their
committed bytes, and the checkout stayed clean apart from ignored input/output. The private
Vietnamese editions had separately passed exact code/output equivalence and remain untracked.
Temporary local-kernel TCP warnings were not error cells; no ports were published and
no private source records were used by the walkthroughs.

[Final execution evidence](final_checkout.json) records the exact tested commit, image IDs,
command statuses, durations, regression counts and independent reconciliation. The final
closure commit adds this safe evidence and a target-label clarification only; runtime,
artifact, build/run recipes, notebook code and Quick Start commands remain byte-identical
to the executed snapshot. That identity and final anonymous publication are checked before
closure, rather than claiming another unexecuted full replay for a report-only change.

T15 (actual clean-checkout reproducibility) and T17 (implementer reviewer walkthrough and
submission preparation) **PASS in the stated scope**. No mandatory technical blocker remains.
This does not constitute independent external retraining/usability testing or recruiter
submission. Stop at Final Submission Review Gate for user/independent review.
