PYTHON ?= .venv/bin/python
MPLCONFIGDIR ?= $(CURDIR)/.tmp_mpl
XDG_CACHE_HOME ?= $(CURDIR)/.tmp_cache

SCAN_OUTPUT ?= development/breakdown_scan_results.csv
BREAKDOWN_MAX_FRACTION ?= 0.35

.PHONY: test scan-ci ci

test:
	mkdir -p "$(MPLCONFIGDIR)" "$(XDG_CACHE_HOME)"
	MPLCONFIGDIR="$(MPLCONFIGDIR)" XDG_CACHE_HOME="$(XDG_CACHE_HOME)" \
		$(PYTHON) -m unittest discover -s tests -p 'test_*.py' -v

scan-ci:
	mkdir -p "$(MPLCONFIGDIR)" "$(XDG_CACHE_HOME)"
	MPLCONFIGDIR="$(MPLCONFIGDIR)" XDG_CACHE_HOME="$(XDG_CACHE_HOME)" \
		$(PYTHON) development/breakdown_scan.py \
			--output-csv "$(SCAN_OUTPUT)" \
			--max-breakdown-fraction "$(BREAKDOWN_MAX_FRACTION)"

ci: test scan-ci
