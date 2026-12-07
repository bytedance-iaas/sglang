PYTHON ?= python3

.PHONY: bootstrap build lint test verify

bootstrap:
	$(PYTHON) -m pip install -e "python[dev]"

build:
	$(PYTHON) -m build python

lint:
	pre-commit run --all-files

test:
	$(PYTHON) -m pytest test/registered/unit/ --cov --cov-config=.coveragerc -v

verify: lint test
