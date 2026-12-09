# Assignment requirements and evidence

This matrix paraphrases the original assignment without redistributing it. Exact private
source excerpts and the internal R01–R22 mapping are retained privately. Algorithm, metric,
queue size, artifact layout and reliability-test choices below are engineering decisions,
not additional requirements attributed to the assignment.

| Assignment requirement (paraphrased) | Implemented solution / public location | Verification and limitations |
|---|---|---|
| Train a suspicious-session classifier on the labeled source | `experiments/final_release.py`; committed `artifacts/releases/ua-major-i00-v1/` | [One full-training fit](../reports/phase5/release/refit.json), 15,368 eligible rows; no training needed to run inference |
| Engineer all four raw fields deliberately | `src/fraud_pipeline/features.py`, `candidate_ua.py`; [feature contract](feature_contract.md) | [Executed dictionary](../notebooks/02_feature_engineering_and_preprocessing.ipynb); selected UA major retains client information; no unsupported raw-ID predictors |
| Evaluate unseen sessions and explain the protocol | Frozen account-disjoint grouped development CV; train-only fitted preprocessing | [Model walkthrough](../notebooks/03_model_training_and_evaluation.ipynb); repeated development, sparse positive accounts and no untouched/temporal test remain limitations |
| Replay the unlabeled stream continuously and score each session | `streaming.py`: one producer, bounded FIFO, one worker, shared pretrained inference | [Incremental pre-EOF proof](../notebooks/04_streaming_pipeline.ipynb), full original replay and independent reference checks |
| Store inspectable scores including session identity and risk score | Incremental five-column `scores.csv`, flushed per terminal row; `summary.json` | [Output/reconciliation evidence](../reports/phase5/release/review.md); actual individual outputs remain private |
| Continue after malformed sessions | Shared field recovery and source-state eligibility; explicit failed records for unrecoverable cases | Eight actual anomalies all genuinely scored; fatal model/system failures are not disguised as recoverable records |
| Include a trained artifact in the public repository | Versioned model.joblib + manifest/schema; reference artifact preserved | Strict loader/checksums/state/parity and trusted-joblib requirement; integrity is not publisher authenticity |
| Provide a Makefile and exact ordered run instructions | [Quick Start](../README.md#how-to-run--quick-start), `make help/build/release-check/run` | [Clean anonymous checkout](../reports/phase6/review.md); actual Docker-first build and replay; external supplied stream required |
| Pin runtime/dependencies and document prerequisites | Digest-pinned Dockerfile; exact serving/experiment/analysis pins; Linux amd64/Python3.12.16 | Fresh `--no-cache --pull` serving build; host engine/base content-addressed store is shared, not a second machine |
| Avoid machine-specific paths/credentials and expose configuration | Relative defaults plus Make/CLI overrides; quoted external paths, read-only input/model, separate writable output | Clean directory and input/output paths with spaces; privacy/static review; ARM/macOS not verified |
| Test from a fresh clone before submission | Anonymous public clone into a new directory at recorded commits | T15 report distinguishes actually replayed commit from subsequent documentation-only updates; no private training journal/folds/models copied |
| Explain model features, evaluation, expected performance and uncertainty | [README](../README.md), feature/model notebooks and retained reports | Development CV is the available proxy; outside-account generalization may be substantially lower, no hidden-stream accuracy claim |
| Explain architecture, failures, trade-offs, scaling and production gaps | README diagrams, [streaming contract](streaming.md), [reliability walkthrough](../notebooks/05_reliability_and_performance.ipynb) | Bounded cooperative prototype; no durability/exactly-once, infinite-memory or SLA claim; future 100× alternatives are proposals |
| Submit a public GitHub link containing code, model, Makefile and README | [Public repository](https://github.com/TrucmaiUS/fraud-detection-ml-pipeline) and meaningful incremental history | Anonymous content verification is recorded in the handoff. Submission itself requires explicit user approval and has not been sent |
| State reasonable assumptions | README prerequisites/data access/risk-score/unknown-field semantics; feature/runtime contracts | Reviewer access to the original supplied stream remains an assumption, not an independently checked fact |

## Submission materials and privacy

The original assignment requires a **public GitHub repository link**, not a ZIP or an
invitation to a private repository. The repository includes source, pretrained artifact,
Makefile, pinned runtime, README, synthetic tests and safe aggregate evidence. Notebooks
are supplementary explanations rather than required additional infrastructure.

The assignment does not explicitly require emailing raw data, scores or a separate archive.
The runtime produces inspectable scores locally. If individual scored output is separately
requested, provide it only through a permitted private channel after user approval.
Do not publish original supplied CSVs, original assignment text, private identities,
individual predictions, internal logs/folds or Vietnamese learning notebooks.

The exact recruiter address/submission portal is not specified in the supplied assignment.
A private submission draft/checklist is prepared for the user; no message has been sent.
