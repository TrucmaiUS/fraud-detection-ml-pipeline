# Selective integration — verification checkpoint

The final integration retains the verified U01 fast path and both pretrained artifacts.
CI, synthetic demos and optional on-demand exact LR explanations are included. Novelty,
recurring source signatures, distribution monitoring and DirectInference/context reuse
remain opt-in experimental functionality. Behavioral features remain a feasibility prototype.
The Phase 6 checkpoint `0eb47de` and accepted A17 branch `22b85a9` are preserved.

Monitoring profiles now require a trusted compatibility manifest and explicit reference
identity. Checks bind model release/components, canonical schema, fitted layout, configuration,
implementation, runtime and reference provenance before deserialization; concrete fitted
state, support and fresh replay state are checked afterward. Legacy reference packaging is
explicit, offline and preserves its bytes; there is no repair, stream fitting or fallback.

Local verification at this checkpoint: **520 full regression tests PASS**, including 36 new
integration/profile tests; the 98-test targeted profile/extension suite also passes.
The synthetic intelligent-monitoring demonstration uses no private data or risk-model
training and preserves default/optional predictions. Risk-model and research experiments,
profiling studies and unchanged benchmarks were not repeated. Retained
[A17 positive and negative evidence](../phase7/review.md) remains unchanged.

Fresh integrated full-stream reproduction, final CI and publication checks are still being
completed before the Final Submission Review Gate. This checkpoint is not a completion claim.
