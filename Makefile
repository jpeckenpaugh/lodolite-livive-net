# lodolite developer entry points.
#
# Default paths assume the sibling checkouts under ../tiny-rs-livive-net and
# ../xbox-hv. Override on the command line, e.g.:
#
#   make tiny TINY_BIN=/path/to/TINY.BIN
#   make tiny-22 SCENARIOS=/path/to/scenarios.json
#
# `make` with no target prints this help.

SHELL := /bin/sh

TINY_BIN  ?= ../tiny-rs-livive-net/dos/TINY.BIN
SCENARIOS ?= ../tiny-rs-livive-net/scenarios.json
FACTS     ?= ../tiny-rs-livive-net/training/facts

BENCH_TINY := cd benchmarks/tiny && cargo run --release --

.PHONY: help build test test-release lint fmt bench bench-workloads bench-streaming bench-shadow bench-mesh
.PHONY: tiny tiny-22 tiny-128 tiny-eval web web-check serve clean check

help:
	@printf '%s\n' \
	  'lodolite make targets' \
	  '' \
	  '  make build             build the no_std library' \
	  '  make test              cargo test (debug)' \
	  '  make test-release      cargo test --release' \
	  '  make lint              fmt --check + clippy -D warnings' \
	  '  make fmt               format the code' \
	  '  make bench             run all four core benchmark harnesses' \
	  '  make bench-workloads   GEMM/conv workload table' \
	  '  make bench-streaming   U(T) streaming table' \
	  '  make bench-shadow      tiled/streamed/shadowed table' \
	  '  make bench-mesh        mesh / data-parallel table' \
	  '' \
	  '  make tiny              Tiny 2.1 France, batch 1 (M1 streaming)' \
	  '  make tiny-22           Tiny 2.1, all 22 scenarios, lockstep batch' \
	  '  make tiny-128          Tiny 2.1, 128 slots, lockstep batch' \
	  '  make tiny-eval         Tiny 2.1 MIT one-off fact evaluation' \
	  '' \
	  '  make web               rebuild web/lodolite_web.wasm' \
	  '  make web-check         verify the committed WASM is byte-identical' \
	  '  make serve             serve the repo at http://localhost:8000/' \
	  '  make check             test + lint + web-check' \
	  '  make clean             cargo clean' \
	  '' \
	  'Paths can be overridden:' \
	  '  TINY_BIN=$(TINY_BIN)' \
	  '  SCENARIOS=$(SCENARIOS)' \
	  '  FACTS=$(FACTS)'

build:
	cargo build

test:
	cargo test

test-release:
	cargo test --release

fmt:
	cargo fmt

lint:
	cargo fmt --check
	cargo clippy --all-targets -- -D warnings

bench: bench-workloads bench-streaming bench-shadow bench-mesh

bench-workloads:
	cargo bench --bench workloads

bench-streaming:
	cargo bench --bench streaming

bench-shadow:
	cargo bench --bench shadow

bench-mesh:
	cargo bench --bench mesh

tiny:
	@test -f "$(TINY_BIN)" || { echo "missing TINY_BIN: $(TINY_BIN)" >&2; exit 1; }
	$(BENCH_TINY) --model "$(abspath $(TINY_BIN))"

tiny-22:
	@test -f "$(TINY_BIN)" || { echo "missing TINY_BIN: $(TINY_BIN)" >&2; exit 1; }
	@test -f "$(SCENARIOS)" || { echo "missing SCENARIOS: $(SCENARIOS)" >&2; exit 1; }
	$(BENCH_TINY) --model "$(abspath $(TINY_BIN))" \
	  --scenarios "$(abspath $(SCENARIOS))" --batch 22

tiny-128:
	@test -f "$(TINY_BIN)" || { echo "missing TINY_BIN: $(TINY_BIN)" >&2; exit 1; }
	@test -f "$(SCENARIOS)" || { echo "missing SCENARIOS: $(SCENARIOS)" >&2; exit 1; }
	$(BENCH_TINY) --model "$(abspath $(TINY_BIN))" \
	  --scenarios "$(abspath $(SCENARIOS))" --batch 128

tiny-eval:
	@test -f "$(TINY_BIN)" || { echo "missing TINY_BIN: $(TINY_BIN)" >&2; exit 1; }
	@test -d "$(FACTS)" || { echo "missing FACTS: $(FACTS)" >&2; exit 1; }
	$(BENCH_TINY) --model "$(abspath $(TINY_BIN))" \
	  --eval-dir "$(abspath $(FACTS))"

web:
	./web/build.sh

web-check:
	./web/build.sh --check

serve:
	@printf 'serving http://localhost:8000/ (Ctrl-C to stop)\n'
	python3 -m http.server 8000

check: test lint web-check

clean:
	cargo clean
