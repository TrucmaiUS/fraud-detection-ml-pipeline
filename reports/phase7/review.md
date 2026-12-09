# Experimental extensions — review checkpoint

Development branch: `phase7/intelligent-monitoring`. The accepted submission checkpoint
`0eb47de9e190d4ee3ee5b15ffa067416058e2006` remains on main. Both fitted releases and the
protected production implementation are unchanged. No supervised classifier was refitted,
no extension is promoted and no recruiter submission is made.

## Completed account-disjoint novelty comparison

All three frozen S03 validation partitions retain their original rows and account separation.
Each outer training partition supplies separate proper-reference and calibration accounts;
labels never fit the novelty references or choose thresholds. The preregistered upper-tail
rank criterion is1%, without stream tuning.

| Method | Legitimate alert rate, folds1 /2 /3 | Unweighted mean | Numeric-shift alert rate, folds1 /2 /3 |
|---|---|---:|---|
| Robust group distance |1.0355% /0.8855% /0.7691%|0.8967%|1.77% /1.50% /1.26%|
| Isolation Forest |2.3350% /1.1120% /0.9310%|1.4593%|5.80% /5.01% /4.03%|

Both methods pass the fixed legitimate-burden screen, but **both fail the predefined
numeric-shift sensitivity objective**. There is no post-result threshold search. Robust
distance flags100% of the separate sensor-truncation, unseen-category and hypothetical UA
rollout shifts. The last result is a warning about a potentially benign software change,
not evidence of fraud. Isolation Forest is less sensitive to these extrapolations.
The two methods flag24/23/19 and43/21/18 low-reference-risk/high-novelty validation sessions,
respectively. These are investigation candidates, not discovered fraud.

DBSCAN and HDBSCAN each recover four deliberately separated synthetic patterns (ARI1.0).
On actual held-out alert coordinates, fixed DBSCAN instead produces one broad cluster in
each fold, providing no convincing emerging-pattern separation. Runtime therefore uses
bounded, interpretable source signatures with multi-account support, without claiming
that clusters establish new fraud behavior. One HDBSCAN default-copy FutureWarning was
observed; the existing pinned runtime was retained.

## Monitoring, explanations and behavioral feasibility

Fixed monitoring criteria detect controlled numeric, missingness and unknown-category
shifts after256 observations; reference-resampling produces no warning in16 checks.
Legitimate unseen-account windows nevertheless produce3/38,4/37 and2/38 warning checks.
Distribution change is neither concept drift nor predictive degradation. Monitor state is
bounded512, recurrence256 and behavioral history256 accounts. A10,000-observation synthetic
allocation check grows from1,554,941 bytes at2,000 observations to1,560,341 at10,000 while
those bounds remain fixed; this excludes pre-existing/native allocations and does not make
the core unique-session-ID identity store constant-memory.

Exact141-coordinate LR logit contributions and provenance groups reconstruct all15,368
frozen validation risk scores within1e-12. NumPy transform parity is exact across those
rows and all4,430 supplied stream rows, including eight recovered records. Real individual
explanations and reference profiles remain private; synthetic examples are suitable for
public demonstration. Contributions are not causal effects or novelty attribution.

Training has7,678 adjacent timestamp backsteps and14,641 arrivals older than the account's
previous maximum timestamp. The stream has4,428 valid timestamps, two missing and no
timestamp backsteps. A prior-only bounded prototype is implemented, but reliable temporal
model evaluation requires a reviewed history/order/cold-start protocol. No stateful model
was trained.

## Performance investigation and remaining review evidence

Two matched microbenchmarks of the stand-alone NumPy prototype show8.4% and13.1% median
raw-to-score reductions, below the predefined15% gate. Full validation remains the main
measured cost; classifier execution is comparatively small. Fused manual classifier math
was not introduced.

The first sidecar implementation repeats validation and transformation, giving only about
10.4 scored sessions/s on the512-row comparison versus about27 for unchanged core. Its
post-flush auxiliary timing is profiling evidence, not retained C6 verification. The final
experimental wrapper reuses the same successfully validated record context, keeps public
schema validation, and completes isolated optional work before primary terminal flush so
the original C6 timestamps remain correct. Advisory observations explicitly do not assert
terminal delivery. Unexpected optional dispatch/close/diagnostic errors are isolated;
primary sink/model/schema failures keep their original fatal behavior.

At this code-publication checkpoint,63 extension tests pass. Repeated context benchmarks,
the final complete regression, synthetic Docker demo, remote CI and final recommendations
are still being completed. This is an implementation checkpoint, not the Extension
Decision Gate or a production-integration recommendation. See the
[methodology and commands](../../docs/phase7_extensions.md) and versioned configurations.
