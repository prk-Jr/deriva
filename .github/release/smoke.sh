#!/usr/bin/env bash
# Smoke-tests an unpacked release archive: run from inside its folder.
# It checks exit codes, that model files are written and that predictions
# cover every row, not the digits (those belong to the lesson checks).
set -euo pipefail

exe=./deriva
[ -f deriva.exe ] && exe=./deriva.exe

for f in "$exe" iris.csv README.txt LICENSE-MIT LICENSE-APACHE THIRD-PARTY-LICENSES.txt; do
  [ -f "$f" ] || { echo "missing from the archive: $f"; exit 1; }
done

expect_status() {
  local want=$1; shift
  set +e; "$@" > out.txt 2> err.txt; local got=$?; set -e
  if [ "$got" != "$want" ]; then
    echo "expected exit $want, got $got: $*"; cat out.txt err.txt; exit 1
  fi
}

expect_status 0 "$exe" --help
grep -q "train-tabular" out.txt

expect_status 0 "$exe" train-tabular iris.csv --out iris.model --epochs 50
[ -s iris.model ] || { echo "iris.model was not written"; exit 1; }

expect_status 0 "$exe" predict-tabular iris.model iris.csv
lines=$(tr -d '\r' < out.txt | grep -c '^Iris-')
[ "$lines" = 150 ] || { echo "expected 150 predictions, got $lines"; exit 1; }

expect_status 0 "$exe" inspect iris.model

expect_status 0 "$exe" make-shapes --out shapes.txt --per-class 4
expect_status 0 "$exe" train-images shapes.txt --out shapes.model --epochs 1
[ -s shapes.model ] || { echo "shapes.model was not written"; exit 1; }

expect_status 2 "$exe" no-such-command
expect_status 2 "$exe" train-tabular iris.csv
expect_status 1 "$exe" inspect does-not-exist.model

# A damaged model file must be refused with exit 1, not a crash.
head -c 20 iris.model > broken.model
expect_status 1 "$exe" inspect broken.model

echo "smoke test passed"
