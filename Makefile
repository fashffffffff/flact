FLACT_CUDA_ARCH ?= sm_89
PREFIX ?= $(HOME)/.local/bin

.PHONY: help qwen4 3tier guard full test install-qwen4 install-3tier install-guard install-full

help:
	@echo "FLACT edition build targets (override GPU arch with FLACT_CUDA_ARCH=sm_86|sm_89|sm_90|sm_120):"
	@echo "  make qwen4         Build Qwen4-35B-A3B RAM+VRAM runtime + compiler + guard"
	@echo "  make 3tier         Build GLM-5.3-Flash 320B 3-tier NVMe runtime + compiler + guard"
	@echo "  make guard         Build standalone Linux thermal watchdog (no CUDA)"
	@echo "  make full          Build all default workspace editions"
	@echo "  make test          Run release test suite with RUSTFLAGS='-D warnings'"
	@echo "  make install-qwen4 Install qwen4 edition binaries to PREFIX ($(PREFIX))"
	@echo "  make install-3tier Install 3tier edition binaries to PREFIX ($(PREFIX))"
	@echo "  make install-guard Install guard binary to PREFIX ($(PREFIX))"
	@echo "  make install-full  Install all binaries to PREFIX ($(PREFIX))"

qwen4:
	FLACT_CUDA_ARCH=$(FLACT_CUDA_ARCH) cargo build --release -p flact-qwen4 -p flact-guard

3tier:
	FLACT_CUDA_ARCH=$(FLACT_CUDA_ARCH) cargo build --release -p flact-compile -p flact-engine -p flact-guard

guard:
	cargo build --release -p flact-guard

full:
	FLACT_CUDA_ARCH=$(FLACT_CUDA_ARCH) cargo build --release

test:
	RUSTFLAGS="-D warnings" FLACT_CUDA_ARCH=$(FLACT_CUDA_ARCH) cargo test --release

install-qwen4: qwen4
	mkdir -p $(PREFIX)
	install -m 755 target/release/flact-qwen4 target/release/flact-qwen4-compile target/release/flact-qwen4-bench target/release/flact-guard $(PREFIX)/

install-3tier: 3tier
	mkdir -p $(PREFIX)
	install -m 755 target/release/flact-run target/release/flact-compile target/release/flact-pack-sign1 target/release/flact-guard $(PREFIX)/
	install -m 755 scripts/stream_compile_glm53.py $(PREFIX)/flact-stream_compile_glm53.py

install-guard: guard
	mkdir -p $(PREFIX)
	install -m 755 target/release/flact-guard $(PREFIX)/

install-full: full
	mkdir -p $(PREFIX)
	install -m 755 target/release/flact-qwen4 target/release/flact-qwen4-compile target/release/flact-qwen4-bench target/release/flact-run target/release/flact-compile target/release/flact-pack-sign1 target/release/flact-guard $(PREFIX)/
	install -m 755 scripts/stream_compile_glm53.py $(PREFIX)/flact-stream_compile_glm53.py
