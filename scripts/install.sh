#!/usr/bin/env bash
# FLACT edition-aware installer (prebuilt Linux sm_89 CUDA 13 tarballs + automatic source build fallback)
set -euo pipefail

REPO="${FLACT_REPO:-fashffffffff/flact}"
VERSION="v0.1.0"
EDITION=""
PREFIX="${HOME}/.local/bin"
CUDA_ARCH="auto"
FROM_SOURCE=0
DRY_RUN=0

usage() {
  cat <<'EOF'
FLACT Installer: install only the runtime edition that matches your model size.

Usage:
  install.sh --edition <qwen4|3tier|guard|full> [options]

Editions:
  qwen4   30B-40B MoE in RAM+VRAM (flact-qwen4, flact-qwen4-compile, flact-qwen4-bench, flact-guard)
  3tier   100B-320B+ MoE over VRAM+RAM+NVMe (flact-run, flact-compile, flact-pack-sign1, flact-guard)
  guard   Standalone Linux CPU/GPU/NVMe thermal watchdog only (no CUDA required)
  full    All editions combined

Options:
  --edition <name>   Edition to install (qwen4, 3tier, guard, full)
  --version <tag>    GitHub Release tag (default: v0.1.0)
  --prefix <dir>     Binary install directory (default: ~/.local/bin)
  --arch <sm_XX>     CUDA SM target (auto, sm_80, sm_86, sm_89, sm_90, sm_120; default: auto)
  --from-source      Skip prebuilt binary check and compile selected edition from source
  --dry-run          Print resolved hardware/build plan without modifying files
  -h, --help         Show this help
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --edition) EDITION="${2:-}"; shift 2 ;;
    --version) VERSION="${2:-}"; shift 2 ;;
    --prefix) PREFIX="${2:-}"; shift 2 ;;
    --arch) CUDA_ARCH="${2:-}"; shift 2 ;;
    --from-source) FROM_SOURCE=1; shift ;;
    --dry-run) DRY_RUN=1; shift ;;
    -h|--help) usage; exit 0 ;;
    *) echo "error: unknown option: $1" >&2; usage >&2; exit 2 ;;
  esac
done

if [[ -z "${EDITION}" ]]; then
  if [[ -t 0 ]]; then
    echo "Select FLACT edition to install:"
    echo "  1) qwen4  - Qwen4-35B-A3B / Heretic-v3 (RAM+VRAM, 128K, OpenAI server, recommended)"
    echo "  2) 3tier  - GLM-5.3-Flash 320B (VRAM+RAM+NVMe O_DIRECT, 0 B swap)"
    echo "  3) guard  - Standalone Linux thermal watchdog (no CUDA)"
    echo "  4) full   - All editions"
    printf "Choice [1-4, default 1]: "
    read -r choice
    case "${choice:-1}" in
      1|qwen4) EDITION="qwen4" ;;
      2|3tier) EDITION="3tier" ;;
      3|guard) EDITION="guard" ;;
      4|full)  EDITION="full" ;;
      *) echo "error: invalid choice '${choice}'" >&2; exit 2 ;;
    esac
  else
    EDITION="qwen4"
  fi
fi

case "${EDITION}" in
  qwen4|3tier|guard|full) ;;
  *) echo "error: invalid --edition '${EDITION}' (expected qwen4, 3tier, guard, or full)" >&2; exit 2 ;;
esac

OS="$(uname -s | tr '[:upper:]' '[:lower:]')"
ARCH="$(uname -m)"

detect_cuda_arch() {
  if [[ "${CUDA_ARCH}" != "auto" ]]; then
    echo "${CUDA_ARCH}"
    return
  fi
  if command -v nvidia-smi >/dev/null 2>&1; then
    local cap
    cap="$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader 2>/dev/null | head -n 1 | tr -d ' .')"
    if [[ "${cap}" =~ ^[0-9]{2,3}$ ]]; then
      echo "sm_${cap}"
      return
    fi
  fi
  echo "sm_89"
}

detect_glibc_minor() {
  if [[ "${OS}" != "linux" ]] || ! command -v ldd >/dev/null 2>&1; then
    echo "0"
    return
  fi
  local ver
  ver="$(ldd --version 2>/dev/null | head -n 1 | grep -oE '[0-9]+\.[0-9]+' | tail -n 1 || true)"
  if [[ "${ver}" =~ ^2\.([0-9]+)$ ]]; then
    echo "${BASH_REMATCH[1]}"
  else
    echo "0"
  fi
}

has_cuda13_runtime() {
  for d in "${CUDA_HOME:-}" "${CUDA_PATH:-}" /opt/cuda /usr/local/cuda /usr/lib /usr/lib/x86_64-linux-gnu; do
    [[ -z "${d}" ]] && continue
    if [[ -e "${d}/lib64/libcudart.so.13" || -e "${d}/lib/libcudart.so.13" || -e "${d}/libcudart.so.13" ]]; then
      return 0
    fi
  done
  if command -v ldconfig >/dev/null 2>&1 && ldconfig -p 2>/dev/null | grep -q 'libcudart\.so\.13'; then
    return 0
  fi
  return 1
}

RESOLVED_SM="$(detect_cuda_arch)"
GLIBC_MINOR="$(detect_glibc_minor)"

PREBUILT_ASSET=""
if [[ "${FROM_SOURCE}" -eq 0 && "${OS}" == "linux" && "${ARCH}" == "x86_64" && "${GLIBC_MINOR}" -ge 44 ]]; then
  if [[ "${EDITION}" == "guard" ]]; then
    PREBUILT_ASSET="flact-${VERSION}-guard-linux-x86_64.tar.gz"
  elif [[ "${RESOLVED_SM}" == "sm_89" ]] && has_cuda13_runtime; then
    case "${EDITION}" in
      qwen4) PREBUILT_ASSET="flact-${VERSION}-qwen4-linux-x86_64-cuda13-sm89.tar.gz" ;;
      3tier) PREBUILT_ASSET="flact-${VERSION}-3tier-glm53-linux-x86_64-cuda13-sm89.tar.gz" ;;
      full)  PREBUILT_ASSET="flact-${VERSION}-full-linux-x86_64-cuda13-sm89.tar.gz" ;;
    esac
  fi
fi

case "${EDITION}" in
  qwen4)
    CARGO_PKGS=(-p flact-qwen4 -p flact-guard)
    INSTALL_BINS=(flact-qwen4 flact-qwen4-compile flact-qwen4-bench flact-guard)
    INSTALL_SCRIPTS=()
    ;;
  3tier)
    CARGO_PKGS=(-p flact-compile -p flact-engine -p flact-guard)
    INSTALL_BINS=(flact-run flact-compile flact-pack-sign1 flact-guard)
    INSTALL_SCRIPTS=(scripts/stream_compile_glm53.py)
    ;;
  guard)
    CARGO_PKGS=(-p flact-guard)
    INSTALL_BINS=(flact-guard)
    INSTALL_SCRIPTS=()
    ;;
  full)
    CARGO_PKGS=()
    INSTALL_BINS=(flact-qwen4 flact-qwen4-compile flact-qwen4-bench flact-run flact-compile flact-pack-sign1 flact-guard)
    INSTALL_SCRIPTS=(scripts/stream_compile_glm53.py)
    ;;
esac

echo "[flact] edition=${EDITION} os=${OS} arch=${ARCH} cuda_arch=${RESOLVED_SM} prefix=${PREFIX}"
if [[ -n "${PREBUILT_ASSET}" ]]; then
  echo "[flact] mode=prebuilt asset=${PREBUILT_ASSET} (SHA256 verified)"
else
  echo "[flact] mode=source cargo_pkgs='${CARGO_PKGS[*]:-default-workspace}' FLACT_CUDA_ARCH=${RESOLVED_SM}"
fi
echo "[flact] binaries=${INSTALL_BINS[*]}"

if [[ "${DRY_RUN}" -eq 1 ]]; then
  echo "[flact] dry-run complete; no files were downloaded or modified."
  exit 0
fi

mkdir -p "${PREFIX}"
TMPDIR_WORK="$(mktemp -d)"
trap 'rm -rf "${TMPDIR_WORK}"' EXIT

if [[ -n "${PREBUILT_ASSET}" ]]; then
  BASE_URL="https://github.com/${REPO}/releases/download/${VERSION}"
  echo "[flact] downloading ${BASE_URL}/${PREBUILT_ASSET}"
  curl -fsSL "${BASE_URL}/${PREBUILT_ASSET}" -o "${TMPDIR_WORK}/${PREBUILT_ASSET}"
  curl -fsSL "${BASE_URL}/SHA256SUMS.txt" -o "${TMPDIR_WORK}/SHA256SUMS.txt"

  expected_sha="$(awk -v f="${PREBUILT_ASSET}" '$2 == f { print $1 }' "${TMPDIR_WORK}/SHA256SUMS.txt")"
  if [[ -z "${expected_sha}" ]]; then
    echo "error: ${PREBUILT_ASSET} not listed in SHA256SUMS.txt" >&2
    exit 1
  fi
  actual_sha="$(sha256sum "${TMPDIR_WORK}/${PREBUILT_ASSET}" | awk '{ print $1 }')"
  if [[ "${expected_sha}" != "${actual_sha}" ]]; then
    echo "error: SHA256 mismatch for ${PREBUILT_ASSET}" >&2
    exit 1
  fi

  tar -xzf "${TMPDIR_WORK}/${PREBUILT_ASSET}" -C "${TMPDIR_WORK}"
  for bin in "${INSTALL_BINS[@]}"; do
    src="$(find "${TMPDIR_WORK}" -maxdepth 2 -type f -name "${bin}" | head -n 1)"
    if [[ -n "${src}" ]]; then
      install -m 755 "${src}" "${PREFIX}/${bin}"
    fi
  done
  for sc in "${INSTALL_SCRIPTS[@]}"; do
    base="$(basename "${sc}")"
    src="$(find "${TMPDIR_WORK}" -maxdepth 2 -type f -name "${base}" | head -n 1)"
    if [[ -n "${src}" ]]; then
      install -m 755 "${src}" "${PREFIX}/flact-${base}"
    fi
  done
else
  if ! command -v cargo >/dev/null 2>&1; then
    echo "error: Rust toolchain (cargo) is required to build FLACT from source. Install via https://rustup.rs" >&2
    exit 1
  fi

  SRC_DIR=""
  if [[ -f "./Cargo.toml" ]] && grep -q 'crates/flact-core' ./Cargo.toml 2>/dev/null; then
    SRC_DIR="$(pwd)"
  else
    if ! command -v git >/dev/null 2>&1; then
      echo "error: git is required to clone ${REPO}" >&2
      exit 1
    fi
    SRC_DIR="${TMPDIR_WORK}/flact-src"
    echo "[flact] cloning https://github.com/${REPO}.git"
    git clone --depth 1 "https://github.com/${REPO}.git" "${SRC_DIR}"
  fi

  echo "[flact] building release binaries with FLACT_CUDA_ARCH=${RESOLVED_SM}..."
  (
    cd "${SRC_DIR}"
    FLACT_CUDA_ARCH="${RESOLVED_SM}" cargo build --release "${CARGO_PKGS[@]}"
  )

  for bin in "${INSTALL_BINS[@]}"; do
    install -m 755 "${SRC_DIR}/target/release/${bin}" "${PREFIX}/${bin}"
  done
  for sc in "${INSTALL_SCRIPTS[@]}"; do
    base="$(basename "${sc}")"
    install -m 755 "${SRC_DIR}/${sc}" "${PREFIX}/flact-${base}"
  done
fi

echo ""
echo "[flact] installed edition '${EDITION}' into ${PREFIX}:"
for bin in "${INSTALL_BINS[@]}"; do
  echo "  - ${PREFIX}/${bin}"
done
for sc in "${INSTALL_SCRIPTS[@]}"; do
  echo "  - ${PREFIX}/flact-$(basename "${sc}")"
done

if [[ ":${PATH}:" != *":${PREFIX}:"* ]]; then
  echo ""
  echo "Add ${PREFIX} to your PATH:"
  echo "  export PATH=\"${PREFIX}:\$PATH\""
fi
