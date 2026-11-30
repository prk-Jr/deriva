#!/usr/bin/env bash
# Builds the site in a scratch copy (so unfinished pages and parallel writers
# do not interfere), checks every internal link and anchor, and optionally
# loads pages in headless Chrome at phone width.
#
# Usage: authoring/tools/sitecheck.sh SCRATCH_DIR PORT "excluded dirs under docs/course" [routes...]
#   e.g. authoring/tools/sitecheck.sh /tmp/deriva-site 4393 "part-5 part-6" /course/part-4/theory/01-what-is-a-neuron
#
# Page checks need Google Chrome and a copy of check-pages.mjs placed next to
# a node_modules with playwright-core; set CHECK_PAGES to that copy.
# DOCS_BASE=/deriva/ checks a project site. Pass base-free page routes.
# Builds go to SCRATCH_DIR, never to docs/.vitepress/dist, and only the
# preview server this script starts is stopped.
set -euo pipefail
REPO=$(cd "$(dirname "$0")/../.." && pwd)
C=${1:?scratch dir}; PORT=${2:?port}; EXCLUDE=${3-}; shift 3 || true
mkdir -p "$C"
excludes=(--exclude /docs/.vitepress/dist --exclude /docs/.vitepress/cache --exclude /docs/.vitepress/.temp)
for x in $EXCLUDE; do excludes+=("--exclude=/docs/course/$x"); done
rsync -a --delete "${excludes[@]}" "$REPO/docs" "$REPO/research" "$C/"
cd "$C/docs"
if ! npm run build >"$C/build.log" 2>&1; then
  sed $'s/\x1b\\[[0-9;]*m//g' "$C/build.log" | grep -v '^ *at ' | tail -15
  exit 1
fi
grep complete "$C/build.log"
npm run check:links | tail -20
[ $# -eq 0 ] && exit 0
BASE=${DOCS_BASE:-/}
ORIGIN="http://127.0.0.1:$PORT"
node node_modules/vitepress/bin/vitepress.js preview --port "$PORT" >"$C/preview.log" 2>&1 &
PID=$!
trap 'kill $PID 2>/dev/null' EXIT
READY=0
for _ in $(seq 1 30); do
  if curl -sf -o /dev/null "$ORIGIN${BASE%/}/"; then READY=1; break; fi
  if ! kill -0 "$PID" 2>/dev/null; then break; fi
  sleep 1
done
if [ "$READY" -eq 0 ]; then cat "$C/preview.log"; exit 1; fi
# The checker must sit next to a node_modules containing playwright-core
# (ES modules ignore NODE_PATH); point CHECK_PAGES at that copy.
OUT="$C/pages.log"
if ! node "${CHECK_PAGES:-$REPO/authoring/tools/check-pages.mjs}" "$ORIGIN${BASE%/}" "$@" >"$OUT" 2>&1; then
  tail -20 "$OUT"; echo "PAGE CHECK FAILED TO RUN"; exit 1
fi
CHECKED=$(grep -c '^[0-9][0-9][0-9] ' "$OUT" || true)
# A clean line is "200 <route> overflow 0 errors 0 raw 0 checkbox N".
PROBLEMS=$(grep -cvE '^200 [^ ]+ overflow 0 errors 0 raw 0 checkbox [0-9]+$' "$OUT" || true)
grep -vE '^200 [^ ]+ overflow 0 errors 0 raw 0 checkbox [0-9]+$' "$OUT" || true
echo "pages checked: $CHECKED of $#, with problems: $PROBLEMS"
[ "$CHECKED" -eq "$#" ] || { echo "PAGE CHECK INCOMPLETE"; exit 1; }
[ "$PROBLEMS" -eq 0 ] || exit 1
