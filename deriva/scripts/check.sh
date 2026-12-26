#!/usr/bin/env bash
# Runs every Rust quality check required by the project, in order.
# Usage (from anywhere): scripts/check.sh
set -euo pipefail

cd "$(dirname "$0")/.."

run() {
  echo
  echo "==> $*"
  "$@"
}

run cargo check --workspace --all-targets
run cargo test --workspace
run cargo fmt --all -- --check
run cargo clippy --workspace --all-targets --all-features -- -D warnings
run cargo run --quiet --example numerical_derivative

echo
echo "All Rust checks passed."
