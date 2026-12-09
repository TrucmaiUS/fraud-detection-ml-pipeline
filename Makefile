.DEFAULT_GOAL := help

SERVING_IMAGE ?= fraud-pipeline-serving:dev
EXPERIMENT_IMAGE ?= fraud-pipeline-experiment:dev
MODEL_DIR ?= artifacts/releases/ua-major-i00-v1
A12_MODEL_DIR ?= artifacts
INPUT_DIR ?= data
PRIVATE_DIR ?= ../internal-evidence/phase1
FEATURE_PRIVATE_DIR ?= ../internal-evidence/phase2
EXPERIMENT_PRIVATE_DIR ?= ../internal-evidence/phase3
STAGE_A_REPORT_DIR ?= reports/phase3/stage_a
FEATURE_TEST_RUN = docker run --rm --platform linux/amd64 \
	--mount "type=bind,source=$(CURDIR),target=/app,readonly" \
	-e PYTHONPATH=/app/src:/app -e OMP_NUM_THREADS=1 -e OPENBLAS_NUM_THREADS=1 \
	"$(EXPERIMENT_IMAGE)"
ANALYSIS_RUN = docker run --rm --platform linux/amd64 \
	--mount "type=bind,source=$(CURDIR),target=/app,readonly" \
	--mount "type=bind,source=$(abspath $(INPUT_DIR)),target=/data,readonly" \
	--mount "type=bind,source=$(abspath $(PRIVATE_DIR)),target=/private" \
	--mount "type=bind,source=$(CURDIR)/reports/phase1,target=/app/reports/phase1" \
	--mount "type=bind,source=$(CURDIR)/notebooks,target=/app/notebooks" \
	-e OMP_NUM_THREADS=1 -e OPENBLAS_NUM_THREADS=1 -e MPLCONFIGDIR=/tmp/mpl \
	"$(EXPERIMENT_IMAGE)"

.PHONY: help build dev-build run prepare-analysis audit splits charts notebooks analysis-check freeze-splits verify-splits closure-check feature-test feature-verify feature-notebook experiment-test stage-a stage-a-report

help:
	@printf '%s\n' \
	  'U01 approved release; Phase 5 comprehensive verification commands below.' \
	  'make a14-test / a14-targeted  Bounded candidate/lifecycle checks and explicit training-only experiments; private retained prerequisites required for fits.' \
	  'make a15a-test / a15a-targeted  Final one-configuration, three-fit delta and candidate-only prototype checks; no final refit/promotion.' \
	  'make build      Build the Linux amd64 serving dependency environment.' \
	  'make artifact-check  Validate committed baseline using synthetic inputs; no data or fitting.' \
	  'make continuation-test  Synthetic A11 tests and Stage A regression tests.' \
	  'make continuation-train / continuation-diagnostics / continuation-serving / continuation-isolated / continuation-report  Explicit A11 targets; private prerequisites required.' \
	  'make dev-build  Build the Linux amd64 experiment dependency environment.' \
	  'make audit      Raw-first integrity audit and structured/raw-feature EDA.' \
	  'make splits     S01-S08 candidate split compositions; no freeze.' \
	  'make freeze-splits  Freeze the approved S03 assignments privately.' \
	  'make verify-splits  Verify existing frozen assignments without regeneration.' \
	  'make closure-check  Check A8 source identity, declarative schema and saved partitions.' \
	  'make charts     Aggregate visualizations after audit and splits.' \
	  'make notebooks  Execute aggregate-only EDA notebook in a fresh kernel.' \
	  'make analysis-check  Synthetic analytical tests and publication checks.' \
	  'make feature-test  Independent synthetic production feature/preprocessing tests; no private data.' \
	  'make feature-verify  Read-only actual extraction and frozen-fold preprocessing checks; no classifier fit.' \
	  'make feature-notebook  Fresh-kernel feature walkthrough using synthetic rows and accepted aggregates only.' \
	  'make experiment-test  Independent Stage A score/metric/fitting-boundary tests; no private data.' \
	  'make stage-a    Authorized A10 I00/F01 screening only; existing private S03 required.' \
	  'make stage-a-report  Render existing Stage A aggregates without fitting.' \
	  'make run        Replay supplied input incrementally using the approved U01 release (MODEL_DIR=artifacts for A12).' \
	  'make stream-test  Independent streaming/lifecycle and shared feature/artifact regression checks.' \
	  'Overrides: SERVING_IMAGE, EXPERIMENT_IMAGE, MODEL_DIR, INPUT_DIR, PRIVATE_DIR, FEATURE_PRIVATE_DIR, EXPERIMENT_PRIVATE_DIR, STAGE_A_REPORT_DIR.'

build:
	docker build --platform linux/amd64 --target serving -t "$(SERVING_IMAGE)" .

dev-build:
	docker build --platform linux/amd64 --target experiment -t "$(EXPERIMENT_IMAGE)" .

prepare-analysis:
	@mkdir -p reports/phase1 notebooks "$(PRIVATE_DIR)"
	@case "$$(cd "$(PRIVATE_DIR)" && pwd -P)/" in "$$(pwd -P)/"*) printf '%s\n' 'PRIVATE_DIR must be outside the public repository.' >&2; exit 1;; esac
	@test -f "$(INPUT_DIR)/sessions_train.csv" && test -f "$(INPUT_DIR)/stream_sessions.csv" || { printf '%s\n' 'Provision both supplied CSVs in INPUT_DIR before analysis.' >&2; exit 1; }

audit: prepare-analysis
	$(ANALYSIS_RUN) python -m analysis.audit --train /data/sessions_train.csv --stream /data/stream_sessions.csv --private-dir /private

splits: prepare-analysis
	$(ANALYSIS_RUN) python -m analysis.splits --train /data/sessions_train.csv --private-dir /private

freeze-splits: prepare-analysis
	$(ANALYSIS_RUN) python -m analysis.freeze --train /data/sessions_train.csv --private-dir /private

verify-splits: prepare-analysis
	$(ANALYSIS_RUN) python -m analysis.freeze --train /data/sessions_train.csv --private-dir /private --verify-only

closure-check: prepare-analysis
	$(ANALYSIS_RUN) python -m analysis.closure --data-dir /data --private-dir /private
	$(ANALYSIS_RUN) python -m pytest -q -p no:cacheprovider tests

charts: prepare-analysis
	$(ANALYSIS_RUN) python -m analysis.charts

notebooks: prepare-analysis
	$(ANALYSIS_RUN) python -m analysis.notebook

analysis-check: prepare-analysis
	$(ANALYSIS_RUN) python -m pytest -q -p no:cacheprovider tests
	$(ANALYSIS_RUN) python -m analysis.publication --source-dir /data --notebook 01_data_audit_and_eda.ipynb

# Runtime paths are independently mounted; the application never trains.
INPUT_FILE ?= $(INPUT_DIR)/stream_sessions.csv
OUTPUT_ROOT ?= outputs
RUN_DIR ?=
QUEUE_CAPACITY ?= 64
REPLAY_RATE ?=
EXPECTED_RECORD_COUNT ?=
METRIC_SAMPLE_CAPACITY ?= 1024
run:
	@set -eu; \
	  input_file="$$(realpath -- "$(INPUT_FILE)")"; \
	  model_path="$$(realpath -- "$(MODEL_DIR)")"; \
	  output_path="$$(realpath -m -- "$(OUTPUT_ROOT)")"; \
	  case "$$output_path/" in "$$model_path/"*) printf '%s\n' 'Output root must not be inside the model directory.' >&2; exit 2;; esac; \
	  mkdir -p "$$output_path"; \
	  exec docker run --rm --init --platform linux/amd64 --cpus=1 \
	  --mount "type=bind,source=$$input_file,target=/input/stream.csv,readonly" \
	  --mount "type=bind,source=$$model_path,target=/models,readonly" \
	  --mount "type=bind,source=$$output_path,target=/outputs" \
	  "$(SERVING_IMAGE)" python -m fraud_pipeline.streaming --input /input/stream.csv --model-dir /models --output-root /outputs \
	  --queue-capacity "$(QUEUE_CAPACITY)" --metric-sample-capacity "$(METRIC_SAMPLE_CAPACITY)" \
	  $(if $(REPLAY_RATE),--replay-rate "$(REPLAY_RATE)") \
	  $(if $(EXPECTED_RECORD_COUNT),--expected-record-count "$(EXPECTED_RECORD_COUNT)") \
	  $(if $(RUN_DIR),--run-dir "/outputs/$(RUN_DIR)")

stream-test:
	$(FEATURE_TEST_RUN) python -m pytest -q -p no:cacheprovider tests/test_streaming.py tests/test_features.py tests/test_preprocessing.py tests/test_artifacts.py

feature-test:
	$(FEATURE_TEST_RUN) python -m pytest -q -p no:cacheprovider tests/test_features.py tests/test_preprocessing.py

experiment-test:
	$(FEATURE_TEST_RUN) python -m pytest -q -p no:cacheprovider tests/test_experiments.py

stage-a-report:
	docker run --rm --platform linux/amd64 \
	  --mount "type=bind,source=$(CURDIR),target=/app,readonly" \
	  --mount "type=bind,source=$(abspath $(STAGE_A_REPORT_DIR)),target=/app/reports/phase3/stage_a" \
	  -e PYTHONPATH=/app/src:/app -e MPLCONFIGDIR=/tmp/mpl "$(EXPERIMENT_IMAGE)" python -m analysis.stage_a_report

stage-a:
	@mkdir -p "$(EXPERIMENT_PRIVATE_DIR)" "$(STAGE_A_REPORT_DIR)"
	@case "$$(cd "$(EXPERIMENT_PRIVATE_DIR)" && pwd -P)/" in "$$(pwd -P)/"*) printf '%s\n' 'EXPERIMENT_PRIVATE_DIR must be outside the public repository.' >&2; exit 1;; esac
	@test -f "$(INPUT_DIR)/sessions_train.csv" && test -f "$(PRIVATE_DIR)/frozen/s03.v1.json" || { printf '%s\n' 'Supply the original training CSV and existing frozen S03 assignments.' >&2; exit 1; }
	docker run --rm --platform linux/amd64 --cpus=1 \
	  --mount "type=bind,source=$(CURDIR),target=/app,readonly" \
	  --mount "type=bind,source=$(abspath $(INPUT_DIR))/sessions_train.csv,target=/data/sessions_train.csv,readonly" \
	  --mount "type=bind,source=$(abspath $(PRIVATE_DIR)),target=/frozen-private,readonly" \
	  --mount "type=bind,source=$(abspath $(EXPERIMENT_PRIVATE_DIR)),target=/evidence" \
	  --mount "type=bind,source=$(abspath $(STAGE_A_REPORT_DIR)),target=/app/reports/phase3/stage_a" \
	  -e PYTHONPATH=/app/src:/app -e OMP_NUM_THREADS=1 -e OPENBLAS_NUM_THREADS=1 \
	  -e MKL_NUM_THREADS=1 -e NUMEXPR_NUM_THREADS=1 "$(EXPERIMENT_IMAGE)" \
	  python -m experiments.stage_a --train /data/sessions_train.csv \
	  --frozen-private-dir /frozen-private --evidence-dir /evidence

feature-notebook:
	@mkdir -p notebooks
	docker run --rm --platform linux/amd64 \
	  --mount "type=bind,source=$(CURDIR),target=/app,readonly" \
	  --mount "type=bind,source=$(CURDIR)/notebooks,target=/app/notebooks" \
	  -e PYTHONPATH=/app/src:/app -e OMP_NUM_THREADS=1 -e OPENBLAS_NUM_THREADS=1 \
	  -e MPLCONFIGDIR=/tmp/mpl "$(EXPERIMENT_IMAGE)" python -m analysis.feature_notebook

feature-verify: prepare-analysis
	@mkdir -p reports/phase2 "$(FEATURE_PRIVATE_DIR)"
	@case "$$(cd "$(FEATURE_PRIVATE_DIR)" && pwd -P)/" in "$$(pwd -P)/"*) printf '%s\n' 'FEATURE_PRIVATE_DIR must be outside the public repository.' >&2; exit 1;; esac
	docker run --rm --platform linux/amd64 \
	  --mount "type=bind,source=$(CURDIR),target=/app,readonly" \
	  --mount "type=bind,source=$(abspath $(INPUT_DIR)),target=/data,readonly" \
	  --mount "type=bind,source=$(abspath $(PRIVATE_DIR)),target=/frozen-private,readonly" \
	  --mount "type=bind,source=$(abspath $(FEATURE_PRIVATE_DIR)),target=/evidence" \
	  --mount "type=bind,source=$(CURDIR)/reports/phase2,target=/app/reports/phase2" \
	  -e PYTHONPATH=/app/src:/app -e OMP_NUM_THREADS=1 -e OPENBLAS_NUM_THREADS=1 \
	  "$(EXPERIMENT_IMAGE)" python -m verification.features \
	  --data-dir /data --frozen-private-dir /frozen-private --evidence-dir /evidence

# A11: private retained evidence is mandatory; no automatic Stage A retraining.
CONTINUATION_PRIVATE_DIR ?= ../internal-evidence/phase3/continuation
STAGE_A_EVIDENCE_DIR ?= $(EXPERIMENT_PRIVATE_DIR)
CONTINUATION_REPORT_DIR ?= reports/phase3/continuation
CONTINUATION_RUN = docker run --rm --platform linux/amd64 --cpus=1 \
  --mount "type=bind,source=$(CURDIR),target=/app,readonly" \
  --mount "type=bind,source=$(abspath $(INPUT_DIR))/sessions_train.csv,target=/data/sessions_train.csv,readonly" \
  --mount "type=bind,source=$(abspath $(PRIVATE_DIR)),target=/frozen-private,readonly" \
  --mount "type=bind,source=$(abspath $(STAGE_A_EVIDENCE_DIR)),target=/stage-a,readonly" \
  --mount "type=bind,source=$(abspath $(CONTINUATION_PRIVATE_DIR)),target=/evidence" \
  --mount "type=bind,source=$(abspath $(CONTINUATION_REPORT_DIR)),target=/app/reports/phase3/continuation" \
  -e PYTHONPATH=/app/src:/app -e OMP_NUM_THREADS=1 -e OPENBLAS_NUM_THREADS=1 \
  -e MKL_NUM_THREADS=1 -e NUMEXPR_NUM_THREADS=1 "$(EXPERIMENT_IMAGE)"
CONTINUATION_ARGS = --train /data/sessions_train.csv --frozen-private-dir /frozen-private --stage-a-evidence /stage-a --evidence-dir /evidence

.PHONY: continuation-test continuation-train
continuation-test:
	$(FEATURE_TEST_RUN) python -m pytest -q -p no:cacheprovider tests/test_experiments.py tests/test_continuation.py

continuation-train:
	@mkdir -p "$(CONTINUATION_PRIVATE_DIR)" "$(CONTINUATION_REPORT_DIR)"
	$(CONTINUATION_RUN) python -m experiments.continuation $(CONTINUATION_ARGS)

.PHONY: continuation-diagnostics continuation-serving continuation-report continuation-isolated
continuation-diagnostics:
	$(CONTINUATION_RUN) python -m experiments.diagnostics $(CONTINUATION_ARGS)

continuation-serving:
	$(CONTINUATION_RUN) python -m experiments.serving_evaluation $(CONTINUATION_ARGS)

continuation-isolated:
	docker run --rm --platform linux/amd64 --cpus=1 \
	  --mount "type=bind,source=$(CURDIR),target=/app,readonly" \
	  --mount "type=bind,source=$(abspath $(STAGE_A_EVIDENCE_DIR)),target=/stage-a,readonly" \
	  --mount "type=bind,source=$(abspath $(CONTINUATION_PRIVATE_DIR)),target=/evidence,readonly" \
	  --mount "type=bind,source=$(abspath $(CONTINUATION_REPORT_DIR)),target=/reports" \
	  -e PYTHONPATH=/app/src:/app -e OMP_NUM_THREADS=1 -e OPENBLAS_NUM_THREADS=1 \
	  -e MKL_NUM_THREADS=1 -e NUMEXPR_NUM_THREADS=1 "$(SERVING_IMAGE)" \
	  python -m verification.intermediate_serving --workload /evidence/serving/isolated_workload.json --output /reports/isolated_serving.json

continuation-report:
	docker run --rm --platform linux/amd64 \
	  --mount "type=bind,source=$(CURDIR),target=/app,readonly" \
	  --mount "type=bind,source=$(abspath $(CONTINUATION_REPORT_DIR)),target=/app/reports/phase3/continuation" \
	  -e PYTHONPATH=/app/src:/app -e MPLCONFIGDIR=/tmp/mpl "$(EXPERIMENT_IMAGE)" python -m analysis.continuation_report

# A12: the final refit is explicit and journaled; inference never calls this target.
BASELINE_PRIVATE_DIR ?= ../internal-evidence/phase3/baseline
BASELINE_REPORT_DIR ?= reports/phase3/baseline
.PHONY: artifact-test final-train baseline-prepare baseline-verify artifact-check
artifact-test:
	$(FEATURE_TEST_RUN) python -m pytest -q -p no:cacheprovider tests/test_experiments.py tests/test_continuation.py tests/test_artifacts.py

final-train:
	@test ! -e "$(A12_MODEL_DIR)/model.joblib" || { printf '%s\n' 'Refusing to overwrite frozen A12 artifact.' >&2; exit 2; }
	@mkdir -p "$(BASELINE_PRIVATE_DIR)" "$(BASELINE_REPORT_DIR)" "$(A12_MODEL_DIR)"
	docker run --rm --platform linux/amd64 --cpus=1 \
	  --mount "type=bind,source=$(CURDIR),target=/app,readonly" \
	  --mount "type=bind,source=$(abspath $(INPUT_DIR))/sessions_train.csv,target=/data/sessions_train.csv,readonly" \
	  --mount "type=bind,source=$(abspath $(PRIVATE_DIR)),target=/frozen-private,readonly" \
	  --mount "type=bind,source=$(abspath $(BASELINE_PRIVATE_DIR)),target=/evidence" \
	  --mount "type=bind,source=$(abspath $(BASELINE_REPORT_DIR)),target=/app/reports/phase3/baseline" \
	  --mount "type=bind,source=$(abspath $(A12_MODEL_DIR)),target=/app/artifacts" \
	  -e PYTHONPATH=/app/src:/app -e OMP_NUM_THREADS=1 -e OPENBLAS_NUM_THREADS=1 \
	  -e MKL_NUM_THREADS=1 -e NUMEXPR_NUM_THREADS=1 "$(EXPERIMENT_IMAGE)" \
	  python -m experiments.final_baseline --train /data/sessions_train.csv --frozen-private-dir /frozen-private --evidence-dir /evidence

baseline-prepare:
	docker run --rm --platform linux/amd64 \
	  --mount "type=bind,source=$(CURDIR),target=/app,readonly" \
	  --mount "type=bind,source=$(abspath $(INPUT_DIR)),target=/data,readonly" \
	  --mount "type=bind,source=$(abspath $(PRIVATE_DIR)),target=/frozen-private,readonly" \
	  --mount "type=bind,source=$(abspath $(BASELINE_PRIVATE_DIR)),target=/evidence" \
	  -e PYTHONPATH=/app/src:/app "$(EXPERIMENT_IMAGE)" \
	  python -m verification.prepare_baseline --train /data/sessions_train.csv --stream /data/stream_sessions.csv --frozen-private-dir /frozen-private --evidence-dir /evidence

baseline-verify:
	docker run --rm --platform linux/amd64 --cpus=1 \
	  --mount "type=bind,source=$(CURDIR),target=/app,readonly" \
	  --mount "type=bind,source=$(abspath $(A12_MODEL_DIR)),target=/app/artifacts,readonly" \
	  --mount "type=bind,source=$(abspath $(BASELINE_PRIVATE_DIR)),target=/evidence,readonly" \
	  --mount "type=bind,source=$(abspath $(BASELINE_REPORT_DIR)),target=/reports" \
	  -e PYTHONPATH=/app/src:/app -e OMP_NUM_THREADS=1 -e OPENBLAS_NUM_THREADS=1 \
	  -e MKL_NUM_THREADS=1 -e NUMEXPR_NUM_THREADS=1 "$(SERVING_IMAGE)" \
	  python -m verification.baseline_artifact --workload /evidence/artifact_workload.json --report /reports/verification.json --isolated

artifact-check:
	docker run --rm --platform linux/amd64 --cpus=1 \
	  --mount "type=bind,source=$(CURDIR),target=/app,readonly" \
	  --mount "type=bind,source=$(abspath $(A12_MODEL_DIR)),target=/app/artifacts,readonly" \
	  -e PYTHONPATH=/app/src:/app -e OMP_NUM_THREADS=1 -e OPENBLAS_NUM_THREADS=1 \
	  "$(SERVING_IMAGE)" python -m verification.baseline_artifact --synthetic-only

.PHONY: stream-test

STREAM_PRIVATE_DIR ?= ../internal-evidence/phase4
STREAM_REPORT_DIR ?= ../reproduced-phase4-results
.PHONY: stream-smoke
stream-smoke:
	@mkdir -p "$(STREAM_PRIVATE_DIR)" "$(STREAM_REPORT_DIR)"
	docker run --rm --init --platform linux/amd64 --cpus=1 \
	  --mount "type=bind,source=$(CURDIR),target=/code,readonly" \
	  --mount "type=bind,source=$(abspath $(MODEL_DIR)),target=/models,readonly" \
	  --mount "type=bind,source=$(abspath $(STREAM_PRIVATE_DIR)),target=/evidence" \
	  --mount "type=bind,source=$(abspath $(STREAM_REPORT_DIR)),target=/reports" \
	  -e PYTHONPATH=/app/src:/code "$(SERVING_IMAGE)" python -m verification.streaming_smoke \
	  --model-dir /models --evidence-dir /evidence/cli-smoke --report /reports/smoke.json

# A14 targeted decision-gate work; all fitted candidate outputs stay private.
A14_PRIVATE_DIR ?= ../internal-evidence/phase5-a14
A14_REPORT_DIR ?= ../reproduced-phase5-a14
A14_CANDIDATE_RUN ?= candidates
.PHONY: a14-test a14-targeted
a14-test:
	$(FEATURE_TEST_RUN) python -m pytest -q -p no:cacheprovider tests/test_phase5.py tests/test_targeted.py tests/test_streaming.py tests/test_features.py tests/test_preprocessing.py tests/test_artifacts.py tests/test_experiments.py tests/test_continuation.py

a14-targeted:
	@mkdir -p "$(A14_PRIVATE_DIR)" "$(A14_REPORT_DIR)"
	@case "$$(cd "$(A14_PRIVATE_DIR)" && pwd -P)/" in "$$(pwd -P)/"*) printf '%s\n' 'A14_PRIVATE_DIR must be outside the public repository.' >&2; exit 1;; esac
	docker run --rm --platform linux/amd64 --cpus=1 \
	  --mount "type=bind,source=$(CURDIR),target=/app,readonly" \
	  --mount "type=bind,source=$(abspath $(INPUT_DIR))/sessions_train.csv,target=/data/sessions_train.csv,readonly" \
	  --mount "type=bind,source=$(abspath $(PRIVATE_DIR)),target=/frozen,readonly" \
	  --mount "type=bind,source=$(abspath $(STAGE_A_EVIDENCE_DIR)),target=/stage-a,readonly" \
	  --mount "type=bind,source=$(abspath $(CONTINUATION_PRIVATE_DIR)),target=/retained-a11,readonly" \
	  --mount "type=bind,source=$(abspath $(A14_PRIVATE_DIR)),target=/evidence" \
	  --mount "type=bind,source=$(abspath $(A14_REPORT_DIR)),target=/reports" \
	  -e PYTHONPATH=/app/src:/app -e OMP_NUM_THREADS=1 -e OPENBLAS_NUM_THREADS=1 \
	  -e MKL_NUM_THREADS=1 -e NUMEXPR_NUM_THREADS=1 "$(EXPERIMENT_IMAGE)" \
	  python -m experiments.targeted --train /data/sessions_train.csv --frozen-private-dir /frozen \
	  --stage-a-evidence /stage-a --evidence-dir /retained-a11 --output-private /evidence/$(A14_CANDIDATE_RUN) --output-report /reports

A15A_PRIVATE_DIR ?= ../internal-evidence/phase5-a15a
A15A_REPORT_DIR ?= ../reproduced-phase5-a15a
.PHONY: a15a-test a15a-targeted
a15a-test:
	$(FEATURE_TEST_RUN) python -m pytest -q -p no:cacheprovider tests/test_delta.py tests/test_targeted.py tests/test_features.py tests/test_preprocessing.py tests/test_artifacts.py tests/test_experiments.py

a15a-targeted:
	@mkdir -p "$(A15A_PRIVATE_DIR)" "$(A15A_REPORT_DIR)"
	@case "$$(cd "$(A15A_PRIVATE_DIR)" && pwd -P)/" in "$$(pwd -P)/"*) printf '%s\n' 'A15A_PRIVATE_DIR must be outside the public repository.' >&2; exit 1;; esac
	docker run --rm --platform linux/amd64 --cpus=1 \
	  --mount "type=bind,source=$(CURDIR),target=/app,readonly" \
	  --mount "type=bind,source=$(abspath $(INPUT_DIR))/sessions_train.csv,target=/data/train.csv,readonly" \
	  --mount "type=bind,source=$(abspath $(PRIVATE_DIR)),target=/frozen,readonly" \
	  --mount "type=bind,source=$(abspath $(A14_PRIVATE_DIR)),target=/evidence,readonly" \
	  --mount "type=bind,source=$(abspath $(A15A_PRIVATE_DIR)),target=/delta" \
	  --mount "type=bind,source=$(abspath $(A15A_REPORT_DIR)),target=/reports" \
	  -e PYTHONPATH=/app/src:/app -e OMP_NUM_THREADS=1 -e OPENBLAS_NUM_THREADS=1 \
	  -e MKL_NUM_THREADS=1 -e NUMEXPR_NUM_THREADS=1 "$(EXPERIMENT_IMAGE)" \
	  python -m experiments.final_delta --train /data/train.csv --frozen-dir /frozen \
	  --a14-registry /evidence/$(A14_CANDIDATE_RUN)/serving_registry.json --output /delta/weighted --report /reports

# The historical A12 targets always use A12_MODEL_DIR, independently of runtime MODEL_DIR.
RELEASE_PRIVATE_DIR ?= ../internal-evidence/phase5-release
RELEASE_REPORT_DIR ?= reports/phase5/release
RELEASE_DIR ?= artifacts/releases/ua-major-i00-v1
.PHONY: release-test release-check release-train
release-test:
	$(FEATURE_TEST_RUN) python -m pytest -q -p no:cacheprovider tests

release-check:
	docker run --rm --platform linux/amd64 --cpus=1 \
	  --mount "type=bind,source=$(CURDIR),target=/code,readonly" \
	  --mount "type=bind,source=$(abspath $(MODEL_DIR)),target=/models,readonly" \
	  -e PYTHONPATH=/app/src:/code "$(SERVING_IMAGE)" python -m verification.release_artifact --model-dir /models --synthetic-only

release-train:
	@test ! -e "$(RELEASE_DIR)/model.joblib" && test ! -e "$(RELEASE_PRIVATE_DIR)/fit_attempt.json" || { printf '%s\n' 'Refusing an existing release or fit journal.' >&2; exit 2; }
	@mkdir -p "$(RELEASE_PRIVATE_DIR)" "$(RELEASE_REPORT_DIR)" "$(RELEASE_DIR)"
	@case "$$(cd "$(RELEASE_PRIVATE_DIR)" && pwd -P)/" in "$$(pwd -P)/"*) printf '%s\n' 'Private evidence must be outside repository.' >&2; exit 2;; esac
	docker run --rm --platform linux/amd64 --cpus=1 \
	  --mount "type=bind,source=$(CURDIR),target=/app,readonly" \
	  --mount "type=bind,source=$(abspath $(INPUT_DIR))/sessions_train.csv,target=/data/train.csv,readonly" \
	  --mount "type=bind,source=$(abspath $(PRIVATE_DIR)),target=/frozen,readonly" \
	  --mount "type=bind,source=$(abspath $(RELEASE_PRIVATE_DIR)),target=/evidence" \
	  --mount "type=bind,source=$(abspath $(RELEASE_REPORT_DIR)),target=/reports" \
	  --mount "type=bind,source=$(abspath $(RELEASE_DIR)),target=/release" \
	  -e PYTHONPATH=/app/src:/app -e OMP_NUM_THREADS=1 -e OPENBLAS_NUM_THREADS=1 \
	  -e MKL_NUM_THREADS=1 -e NUMEXPR_NUM_THREADS=1 "$(EXPERIMENT_IMAGE)" \
	  python -m experiments.final_release --train /data/train.csv --frozen-private-dir /frozen --evidence-dir /evidence --model-dir /release --report-dir /reports
