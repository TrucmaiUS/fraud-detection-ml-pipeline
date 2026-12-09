## Completed controlled benchmark

| Release | Processing s, mean (SD) | Scored/s, mean (SD) | Inference P50/P95 ms | Worker P50/P95 ms | Queue P50/P95 ms | End-to-end P50/P95 ms |
|---|---:|---:|---:|---:|---:|---:|
| A12 | 362.658 (9.877) | 12.221 (0.329) | 78.12/103.08 | 79.60/104.79 | 5132.45/5832.77 | 5290.76/6014.97 |
| U01 | 142.828 (5.555) | 31.048 (1.230) | 29.24/41.96 | 30.68/43.64 | 2008.39/2410.09 | 2070.84/2483.82 |

All six full runs independently reconciled 4,430 genuine scores, 4,422 clean and eight recovered; no failed, unfinalized or pending rows. EOF true, exit0, load once, fitted state unchanged. Quantiles use all observations. SD is descriptive, not a confidence interval; table quantiles are means of per-run quantiles, not pooled estimates.

Matched mean throughput ratio U01/A12: **2.540x**. This combines the approved representation and implementation in the actual application; it is distinct from retained predictive CV improvements and candidate-only microbenchmarks. Earlier latency reduction percentages are not added.

![Matched application measurements](matched_application_benchmark.png)

The selected path processes this finite workload faster and has lower inference latency under these settings. Queue/end-to-end delays include deliberate backpressure under unthrottled replay. Increasing queue capacity buffers bursts and may increase waiting time; it does not increase classifier service capacity.

| Release | Startup mean s | Child CPU mean s | Max child RSS MiB | Max container peak MiB | Producer blocked mean s |
|---|---:|---:|---:|---:|---:|
| A12 | 0.1068 | 364.436 | 148.41 | 113.77 | 354.376 |
| U01 | 0.1023 | 145.231 | 148.00 | 113.55 | 138.237 |

RSS counts process-resident shared pages; cgroup memory attributes charged pages, so these are different accounting measures and are not expected to match. Container peaks include the supervisor, captured before independent reference evaluation. Python process imports/startup are included in child CPU/wall resource metrics but excluded from application processing throughput. The 128-row warm-ups warm host caches and exercise the path; every measured run starts a fresh process and loads its artifact once.

| Sensitivity (128 original rows) | Queue peak | Scored/s | Inference mean ms | End-to-end P95 ms | Producer blocked s |
|---|---:|---:|---:|---:|---:|
| sensitivity-q1 | 1 | 27.605 | 33.87 | 135.07 | 4.436 |
| sensitivity-q256 | 126 | 24.808 | 37.82 | 4758.53 | 0.000 |
| sensitivity-rate20 | 1 | 19.752 | 30.67 | 42.53 | 0.000 |

These short sensitivity cases all reconcile correctly; they demonstrate backpressure/pacing behavior, not independently stable full-stream throughput. Default capacity64 remains an operational bounded buffer, not a tuned optimum. Measurements are host-specific and do not establish a production SLA, hardware-independent throughput or infinite-stream constant memory.

[Full numeric summary](benchmark_summary.json); individual run/resource/reconciliation evidence is retained alongside it.
