#!/usr/bin/env bash
# Installs documentation dependencies from the lockfile, tests the
# visualization maths and builds the static site into docs/.vitepress/dist.
# Usage (from anywhere): scripts/build-docs.sh
set -euo pipefail

cd "$(dirname "$0")/../docs"

echo "==> npm ci"
npm ci

echo "==> npm test"
npm test

echo "==> npm run build"
npm run build

echo
echo "Documentation built in docs/.vitepress/dist"
