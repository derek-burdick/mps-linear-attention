PYTHON ?= python
PIP    ?= $(PYTHON) -m pip

.PHONY: all build install test clean rebuild

all: build

build install:
	$(PIP) install -e . --no-build-isolation

test: build
	$(PYTHON) -c "import torch, mps_linear_attn._C as C; print('ok:', [n for n in dir(C) if not n.startswith('_')])"

clean:
	rm -rf build dist *.egg-info mps_linear_attn/*.egg-info
	rm -f mps_linear_attn/_C*.so
	find . -name __pycache__ -type d -prune -exec rm -rf {} +

rebuild: clean build
