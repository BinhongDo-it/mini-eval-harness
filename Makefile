MODEL ?= qwen3:14b
TAG := $(subst :,_,$(MODEL))

test:
	python -m unittest discover -s tests -v

ci: test
	python -m harness run --agent scripted:reference --judge scripted:judge_strict --out runs/ci_reference
	python -m harness check runs/ci_reference --expect configs/ci_expect_reference.json
	python -m harness run --agent scripted:sloppy --judge scripted:judge_lenient --out runs/ci_sloppy
	python -m harness check runs/ci_sloppy --expect configs/ci_expect_sloppy.json
	python -m harness compare baselines/reference runs/ci_reference --fail-on-regression

local:
	python -m harness run --agent ollama:$(MODEL) --judge ollama:$(MODEL) --live --out runs/$(TAG)
	python -m harness calibrate --judge ollama:$(MODEL) --live
	python -m harness compare baselines/reference runs/$(TAG)
