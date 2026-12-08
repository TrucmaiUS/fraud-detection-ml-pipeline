.DEFAULT_GOAL := help

SERVING_IMAGE ?= fraud-pipeline-serving:dev
EXPERIMENT_IMAGE ?= fraud-pipeline-experiment:dev
MODEL_DIR ?= artifacts

.PHONY: help build dev-build run

help:
	@printf '%s\n' \
	  'Phase 0 bootstrap: no trained artifact or streaming implementation yet.' \
	  'make build      Build the Linux amd64 serving dependency environment.' \
	  'make dev-build  Build the Linux amd64 experiment dependency environment.' \
	  'make run        Unavailable until the serving application is implemented.' \
	  'Overrides: SERVING_IMAGE, EXPERIMENT_IMAGE, MODEL_DIR.'

build:
	docker build --platform linux/amd64 --target serving -t "$(SERVING_IMAGE)" .

dev-build:
	docker build --platform linux/amd64 --target experiment -t "$(EXPERIMENT_IMAGE)" .

run:
	@test -f "$(MODEL_DIR)/model.joblib" || { printf 'Missing serving artifact: %s/model.joblib. Automatic training is disabled.\n' "$(MODEL_DIR)" >&2; exit 1; }
	@printf '%s\n' 'Streaming inference is not implemented yet; no sessions have been processed.' >&2; exit 1
