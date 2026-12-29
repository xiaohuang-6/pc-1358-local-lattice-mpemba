#!/usr/bin/env bash
set -euo pipefail
export PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT"

# Compile & run zero-dependency ISO C++17 analytical cross-check into temp binary
TMPBIN="$(mktemp /tmp/pc1358_cc_XXXXXX)"
trap 'rm -f "$TMPBIN"' EXIT
g++ -std=c++17 -O2 -Wall -Wextra -Werror src/crosscheck.cpp -o "$TMPBIN"
"$TMPBIN" > /tmp/pc1358_cc_live.json

# Run strict Python verifier (checks -O refusal, exact assertions, C++17 parity, audit, MC results, manifest)
python3 -B scripts/verify_all.py --cpp-live /tmp/pc1358_cc_live.json
rm -f /tmp/pc1358_cc_live.json
