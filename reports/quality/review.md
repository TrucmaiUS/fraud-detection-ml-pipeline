# Correctness and reviewer walkthrough checks

The final review found two input-origin sensor parsing failures that could abort a replay:
unrepresentable Decimal exponents and excessive JSON nesting. A related large count token
could also overflow the Decimal arithmetic context. The correction stays at the numeric/JSON
boundary: valid siblings survive when parsing permits, structurally unparseable sensor
payloads become invalid, and eligibility still depends on observed substantive information.
Programming/model/schema errors retain their fatal behavior.

Both fitted model binaries and schemas are unchanged. Each model manifest changes only its
`features.py` implementation hash. The [compatibility ledger](../../artifacts/compatibility_rebinding.a20.json)
records original and current manifest/parser identities; original training metadata and
creation dates are retained. This is a later parser update, not a new fit or a rewritten
historical result. Older private monitoring-profile manifests need offline repackaging of
the trusted existing reference payload with new pins; no reference fit is required.

## New execution

- 204 targeted parser/feature/artifact tests passed, including 18 new recovery cases.
- The complete suite passed 538 tests on Linux x86-64/Python 3.12.16.
- Before/after batch scores match exactly for both models on all 15,368 training and 4,430
  stream records. Canonical values/source states and learned preprocessing/estimator state
  also match. All fitting APIs were blocked during these parity checks.
- Both releases replayed all 4,430 stream records: 4,422 clean, eight recovered, zero failed,
  complete EOF/accounting and one model load. Independent batch/incremental comparison
  passed at rtol=atol=1e-12; maximum differences were 9.99e-16 and 1.11e-15.
- All six English and six private Vietnamese notebooks executed in fresh pinned kernels,
  with 178 code cells in total and no error output. Paired code/results agree after
  temporary-path normalization. Saved cells match the current generators.
- Of 40 notebook figures, 39 retain identical image bytes. The explanation figure now uses
  a separate invented combination of public marginal medians, with exact logit/score checks.
  The original extreme fixture remains in tests and historical evidence.

## Reading changes

The README offers short paths for running, engineering review and ML review. Notebook 02
puts focused examples before its complete reference dictionary, prints issue codes without
truncation and retains all 69 slots. The weekday table now aligns Monday–Sunday and keeps
the two missing stream timestamps separate. Notebook 03 reports per-fold outside-six
support, prevalence, model AP and the constant-score reference, alongside paired model AP.
AP uses `average_precision_score`, not trapezoidal PR-curve integration. Low-FPR thresholds
remain diagnostics, not deployment decisions.

Current guides distinguish completed verification from archived checkpoint statements.
The sparse retrospective subgroup evidence, repeated-development bias, rejected weighting,
novelty misses, failed optimization gate and operational limitations remain visible. No
research or controlled benchmark was repeated, and no new notebook CI automation was added.

[Detailed verification](verification.json) · [Parser/parity evidence](parser_recovery.json)
