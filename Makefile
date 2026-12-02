# Pre-commit checks. Development dependencies: python3 -m pip install --group dev (see pyproject.toml).
PYTHON ?= python3

.PHONY: check lint test test-all test-strict generated

check: lint test generated

lint:
	$(PYTHON) -m ruff check tools tests

# The fast tier; ABENCH_SLOW_TESTS=1 (make test-all) adds the end-to-end case pipeline tests.
test:
	$(PYTHON) -m unittest discover -s tests

test-all:
	ABENCH_SLOW_TESTS=1 $(PYTHON) -m unittest discover -s tests

test-strict:
	ABENCH_STRICT=1 $(PYTHON) -m unittest discover -s tests

generated:
	$(PYTHON) tools/validate_task_statement.py --strict
	$(PYTHON) tools/build_standard_cases.py --check
	$(PYTHON) tools/render_design_report.py --check
	$(PYTHON) tools/verify_registry.py --check
	$(PYTHON) tools/test_split.py --check
	$(PYTHON) tools/images.py generate --check
