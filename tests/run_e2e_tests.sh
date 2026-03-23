#!/usr/bin/env bash
# ═══════════════════════════════════════════════════════════
# CheckStore — End-to-End Test Script (Step 12)
#
# Usage:
#   bash tests/run_e2e_tests.sh          # from project root
#   bash tests/run_e2e_tests.sh --quick  # skip rebuild
# ═══════════════════════════════════════════════════════════
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
PROJECT_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
BUILD_DIR="$PROJECT_ROOT/build"
TESTDATA_DIR="$PROJECT_ROOT/tests/testdata"
E2E_TMPDIR="/tmp/checkstore_e2e_$$"
PASSED=0
FAILED=0

# Colors
GREEN='\033[0;32m'
RED='\033[0;31m'
YELLOW='\033[1;33m'
NC='\033[0m' # No Color

log_pass() { echo -e "  ${GREEN}PASS${NC}: $1"; ((PASSED++)); }
log_fail() { echo -e "  ${RED}FAIL${NC}: $1"; ((FAILED++)); }
log_info() { echo -e "${YELLOW}>>>${NC} $1"; }

cleanup() { rm -rf "$E2E_TMPDIR"; }
trap cleanup EXIT

# ── Step 1: Generate boundary test data if missing ─────────
log_info "Checking boundary test data..."
if [ ! -f "$TESTDATA_DIR/boundary_exact_chunk.safetensors" ] || \
   [ ! -f "$TESTDATA_DIR/boundary_large_tensor.safetensors" ] || \
   [ ! -d "$TESTDATA_DIR/empty_tensor" ] || \
   [ ! -d "$TESTDATA_DIR/epoch1" ] || \
   [ ! -d "$TESTDATA_DIR/epoch2" ] || \
   [ ! -d "$TESTDATA_DIR/mixed_dir" ]; then
    log_info "Generating boundary test data..."
    python3 "$PROJECT_ROOT/tests/gen_boundary_test_data.py" "$TESTDATA_DIR"
else
    log_info "Boundary test data already exists, skipping generation."
fi

# ── Step 2: Build ──────────────────────────────────────────
if [ "${1:-}" != "--quick" ]; then
    log_info "Building project..."
    cd "$BUILD_DIR"
    cmake .. -DCMAKE_BUILD_TYPE=Debug 2>&1 | tail -3
    make -j"$(sysctl -n hw.ncpu 2>/dev/null || nproc)" 2>&1 | tail -5
    log_info "Build complete."
else
    log_info "Skipping rebuild (--quick mode)."
fi

# ── Step 3: Run CTest (all unit tests) ────────────────────
log_info "Running CTest (all unit tests)..."
cd "$BUILD_DIR"
if ctest --output-on-failure --timeout 120 2>&1; then
    log_pass "CTest — all unit tests passed"
else
    log_fail "CTest — some unit tests failed"
fi

# ── Step 4: CLI-level end-to-end smoke test ────────────────
log_info "Running CLI-level end-to-end smoke test..."
CHECKSTORE="$BUILD_DIR/checkstore"
if [ ! -x "$CHECKSTORE" ]; then
    log_info "CLI binary not found at $CHECKSTORE, skipping CLI tests."
else
    mkdir -p "$E2E_TMPDIR"
    export CHECKSTORE_ROOT="$E2E_TMPDIR/store"

    # ── 4a: save epoch1 ──
    if "$CHECKSTORE" save e2e-smoke epoch-1 "$TESTDATA_DIR/epoch1" 2>&1; then
        log_pass "CLI save epoch-1"
    else
        log_fail "CLI save epoch-1"
    fi

    # ── 4b: save epoch2 ──
    if "$CHECKSTORE" save e2e-smoke epoch-2 "$TESTDATA_DIR/epoch2" 2>&1; then
        log_pass "CLI save epoch-2"
    else
        log_fail "CLI save epoch-2"
    fi

    # ── 4c: list ──
    LIST_OUT=$("$CHECKSTORE" list 2>&1 || true)
    if echo "$LIST_OUT" | grep -q "e2e-smoke"; then
        log_pass "CLI list shows saved checkpoints"
    else
        log_fail "CLI list missing saved checkpoints"
    fi

    # ── 4d: info ──
    INFO_OUT=$("$CHECKSTORE" info e2e-smoke epoch-1 2>&1 || true)
    if echo "$INFO_OUT" | grep -q "AVAILABLE"; then
        log_pass "CLI info shows AVAILABLE status"
    else
        log_fail "CLI info missing AVAILABLE status"
    fi

    # ── 4e: restore epoch1 and diff ──
    RESTORE_DIR="$E2E_TMPDIR/restored_e1"
    if "$CHECKSTORE" restore e2e-smoke epoch-1 "$RESTORE_DIR" 2>&1; then
        log_pass "CLI restore epoch-1"
    else
        log_fail "CLI restore epoch-1"
    fi

    # Byte-level diff
    DIFF_OK=true
    for f in "$TESTDATA_DIR/epoch1/"*.safetensors; do
        fname=$(basename "$f")
        if ! cmp -s "$f" "$RESTORE_DIR/$fname"; then
            log_fail "Byte diff: epoch1/$fname differs after restore"
            DIFF_OK=false
        fi
    done
    if $DIFF_OK; then
        log_pass "CLI restore epoch-1 — all files byte-identical"
    fi

    # ── 4f: restore epoch2 and diff ──
    RESTORE_DIR2="$E2E_TMPDIR/restored_e2"
    if "$CHECKSTORE" restore e2e-smoke epoch-2 "$RESTORE_DIR2" 2>&1; then
        log_pass "CLI restore epoch-2"
    else
        log_fail "CLI restore epoch-2"
    fi

    DIFF_OK2=true
    for f in "$TESTDATA_DIR/epoch2/"*.safetensors; do
        fname=$(basename "$f")
        if ! cmp -s "$f" "$RESTORE_DIR2/$fname"; then
            log_fail "Byte diff: epoch2/$fname differs after restore"
            DIFF_OK2=false
        fi
    done
    if $DIFF_OK2; then
        log_pass "CLI restore epoch-2 — all files byte-identical"
    fi

    # ── 4g: boundary — empty model name rejected ──
    if "$CHECKSTORE" save "" "v1" "$TESTDATA_DIR/epoch1" 2>&1; then
        log_fail "CLI save with empty model should fail"
    else
        log_pass "CLI save with empty model correctly rejected"
    fi

    # ── 4h: boundary — mixed directory ──
    if "$CHECKSTORE" save mixed-cli v1 "$TESTDATA_DIR/mixed_dir" 2>&1; then
        log_pass "CLI save mixed directory"
    else
        log_fail "CLI save mixed directory"
    fi
fi

# ── Summary ───────────────────────────────────────────────
echo ""
echo "═══════════════════════════════════════════════════════"
echo -e "  ${GREEN}PASSED${NC}: $PASSED"
if [ "$FAILED" -gt 0 ]; then
    echo -e "  ${RED}FAILED${NC}: $FAILED"
    echo "═══════════════════════════════════════════════════════"
    exit 1
else
    echo -e "  ${RED}FAILED${NC}: 0"
    echo "═══════════════════════════════════════════════════════"
    echo -e "  ${GREEN}ALL E2E TESTS PASSED${NC}"
    exit 0
fi
