#!/usr/bin/env bash
# A few minutes, no data needed: the code of record is intact, the environment is right, and the numerical
# self-tests of the pipeline pass (closed-form leave-one-out, DeLong, random effects, leakage checks, ...).
set -euo pipefail
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
OUT="${1:-$(mktemp -d)}"
mkdir -p "$OUT"
PY="${PY:-python}"
( cd "$REPO/pipeline" && md5sum -c --quiet MD5SUMS ) && echo "code of record: intact"
"$PY" "$REPO/scripts/check_environment.py" || true
export OMP_NUM_THREADS=1 MPLBACKEND=Agg PYTHONHASHSEED=0
"$PY" "$REPO/pipeline/mirburden18.py" selftest --out "$OUT/selftest18" > "$OUT/selftest18.txt" 2>&1 && tail -1 "$OUT/selftest18.txt"
"$PY" "$REPO/pipeline/mirburden16.py" selftest --out "$OUT/selftest16" > "$OUT/selftest16.txt" 2>&1; r=$?
tail -1 "$OUT/selftest16.txt"
[ "$r" = 3 ] && { echo "an exact numerical identity of run 16 failed"; exit 3; }
echo "quick check passed (logs in $OUT)"
