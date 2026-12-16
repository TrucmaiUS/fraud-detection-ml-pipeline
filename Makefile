.DEFAULT_GOAL := help

.PHONY: presentation-smoke
presentation-smoke:
	docker run --rm --init --platform linux/amd64 --cpus=1 \
	  --mount "type=bind,source=$(CURDIR),target=/code,readonly" \
	  --mount "type=bind,source=$(abspath $(MODEL_DIR)),target=/models,readonly" \
	  -e PYTHONPATH=/code/src:/code "$(SERVING_IMAGE)" \
	  python -m verification.presentation_smoke --model-dir /models --evidence /tmp/presentation-smoke

# Experimental branch: synthetic input only, no private data or classifier fitting.
.PHONY: demo extension-test extension-smoke monitoring-demo explain
demo:
	docker run --rm --platform linux/amd64 --cpus=1 \
	  --mount "type=bind,source=$(CURDIR),target=/code,readonly" \
	  --mount "type=bind,source=$(abspath $(MODEL_DIR)),target=/models,readonly" \
	  -e PYTHONPATH=/app/src:/code "$(SERVING_IMAGE)" \
	  python -m verification.synthetic_demo --model-dir /models

extension-test:
	$(FEATURE_TEST_RUN) python -m pytest -q -p no:cacheprovider tests/test_extensions.py

extension-smoke:
	docker run --rm --init --platform linux/amd64 --cpus=1 \
	  --mount "type=bind,source=$(CURDIR),target=/code,readonly" \
	  --mount "type=bind,source=$(abspath $(MODEL_DIR)),target=/models,readonly" \
	  -e PYTHONPATH=/app/src:/code "$(SERVING_IMAGE)" \
	  python -m verification.extension_integration --model-dir /models --report /tmp/extension-integration.json

monitoring-demo:
	docker run --rm --init --platform linux/amd64 --cpus=1 \
	  --mount "type=bind,source=$(CURDIR),target=/code,readonly" \
	  --mount "type=bind,source=$(abspath $(MODEL_DIR)),target=/models,readonly" \
	  -e PYTHONPATH=/app/src:/code "$(SERVING_IMAGE)" \
	  python -m verification.intelligent_demo --model-dir /models

RECORD_INDEX ?= 1
explain:
	@set -eu; \
	  input_file="$$(realpath -- "$(INPUT_FILE)")"; \
	  model_path="$$(realpath -- "$(MODEL_DIR)")"; \
	  output_path="$$(realpath -m -- "$(OUTPUT_ROOT)")"; \
	  case "$$output_path/" in "$$model_path/"*) printf '%s\n' 'Output must not be inside the model directory.' >&2; exit 2;; esac; \
	  mkdir -p "$$output_path"; \
	  exec docker run --rm --platform linux/amd64 --cpus=1 \
	  --mount "type=bind,source=$$input_file,target=/input/stream.csv,readonly" \
	  --mount "type=bind,source=$$model_path,target=/models,readonly" \
	  --mount "type=bind,source=$$output_path,target=/outputs" \
	  "$(SERVING_IMAGE)" python -m fraud_pipeline.explanations --input /input/stream.csv \
	  --model-dir /models --record-index "$(RECORD_INDEX)" --output /outputs/explanation.json

SERVING_IMAGE ?= fraud-pipeline-serving:dev
EXPERIMENT_IMAGE ?= fraud-pipeline-experiment:dev
BUILD_FLAGS ?=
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
	  'Inference (no training data or refit required):' \
	  '  make build              Build pinned Linux amd64 serving image.' \
	  '  make release-check      Validate the pretrained default release with synthetic inputs.' \
	  '  make demo               Show synthetic clean, recovered and failed terminal records.' \
	  '  make monitoring-demo    Show synthetic novelty, drift, signatures and explanations.' \
	  '  make explain            Write one optional private explanation; RECORD_INDEX defaults to 1.' \
	  '  make extension-smoke    Check optional-sidecar incrementality and signal drain.' \
	  '  make run                Incrementally replay INPUT_FILE; default data/stream_sessions.csv.' \
	  '  make run MODEL_DIR=artifacts   Use the preserved full-version reference explicitly.' \
	  '  make artifact-check     Check the preserved reference artifact.' \
	  'Fresh build: make build BUILD_FLAGS="--no-cache --pull"' \
	  'Walkthroughs / tests (optional experiment environment):' \
	  '  make dev-build; make release-test; make walkthrough-notebooks' \
	  'Historical audit/training targets remain available for developer reproduction; see docs/development.md.' \
	  'Runtime overrides: SERVING_IMAGE, MODEL_DIR, INPUT_FILE, OUTPUT_ROOT, RUN_DIR, QUEUE_CAPACITY, REPLAY_RATE, EXPECTED_RECORD_COUNT, METRIC_SAMPLE_CAPACITY.'

build:
	docker build $(BUILD_FLAGS) --platform linux/amd64 --target serving -t "$(SERVING_IMAGE)" .

dev-build:
	docker build $(BUILD_FLAGS) --platform linux/amd64 --target experiment -t "$(EXPERIMENT_IMAGE)" .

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

.PHONY: walkthrough-notebooks
walkthrough-notebooks:
	docker run --rm --platform linux/amd64 \
	  --mount "type=bind,source=$(CURDIR),target=/app,readonly" \
	  --mount "type=bind,source=$(CURDIR)/notebooks,target=/app/notebooks" \
	  -e PYTHONPATH=/app/src:/app -e OMP_NUM_THREADS=1 -e OPENBLAS_NUM_THREADS=1 \
	  -e MPLCONFIGDIR=/tmp/mpl "$(EXPERIMENT_IMAGE)" python -m analysis.refined_notebooks
