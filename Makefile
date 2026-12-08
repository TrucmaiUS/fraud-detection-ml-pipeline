.DEFAULT_GOAL := help

SERVING_IMAGE ?= fraud-pipeline-serving:dev
EXPERIMENT_IMAGE ?= fraud-pipeline-experiment:dev
MODEL_DIR ?= artifacts
INPUT_DIR ?= data
PRIVATE_DIR ?= ../internal-evidence/phase1
ANALYSIS_RUN = docker run --rm --platform linux/amd64 \
	--mount "type=bind,source=$(CURDIR),target=/app,readonly" \
	--mount "type=bind,source=$(abspath $(INPUT_DIR)),target=/data,readonly" \
	--mount "type=bind,source=$(abspath $(PRIVATE_DIR)),target=/private" \
	--mount "type=bind,source=$(CURDIR)/reports/phase1,target=/app/reports/phase1" \
	--mount "type=bind,source=$(CURDIR)/notebooks,target=/app/notebooks" \
	-e OMP_NUM_THREADS=1 -e OPENBLAS_NUM_THREADS=1 -e MPLCONFIGDIR=/tmp/mpl \
	"$(EXPERIMENT_IMAGE)"

.PHONY: help build dev-build run prepare-analysis audit splits charts notebooks analysis-check freeze-splits verify-splits closure-check

help:
	@printf '%s\n' \
	  'Phase 1 analysis available; no trained artifact or streaming implementation yet.' \
	  'make build      Build the Linux amd64 serving dependency environment.' \
	  'make dev-build  Build the Linux amd64 experiment dependency environment.' \
	  'make audit      Raw-first integrity audit and structured/raw-feature EDA.' \
	  'make splits     S01-S08 candidate split compositions; no freeze.' \
	  'make freeze-splits  Freeze the approved S03 assignments privately.' \
	  'make verify-splits  Verify existing frozen assignments without regeneration.' \
	  'make closure-check  Check A8 source identity, declarative schema and saved partitions.' \
	  'make charts     Aggregate visualizations after audit and splits.' \
	  'make notebooks  Execute aggregate-only EDA notebook in a fresh kernel.' \
	  'make analysis-check  Synthetic analytical tests and publication checks.' \
	  'make run        Unavailable until the serving application is implemented.' \
	  'Overrides: SERVING_IMAGE, EXPERIMENT_IMAGE, MODEL_DIR, INPUT_DIR, PRIVATE_DIR.'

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

run:
	@test -f "$(MODEL_DIR)/model.joblib" || { printf 'Missing serving artifact: %s/model.joblib. Automatic training is disabled.\n' "$(MODEL_DIR)" >&2; exit 1; }
	@printf '%s\n' 'Streaming inference is not implemented yet; no sessions have been processed.' >&2; exit 1
