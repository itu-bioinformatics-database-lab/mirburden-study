#!/usr/bin/env bash
# Reproduce the study: self-tests, synthetic study, run 16 (target-map specificity), run 18 (benchmark and algorithm),
# run 19 (ensemble + clinical, extra metrics), then every figure and table of the paper, then the check against the
# published numbers.
#
#   bash scripts/run_study.sh PROJECT [STAGE ...]
#
#   PROJECT  folder with data/, downloads/ and config.json (scripts/fetch_*.py, scripts/prepare_inputs.py)
#   STAGE    any of: selftest synthetic run16 run18 run19 run20 paper verify   (default: all, in this order)
#
# Environment: WORKERS (default: cores - 2), PY (default: python). Results go to PROJECT/results; the paper's figures
# and tables to PROJECT/paper_outputs. Every stage can be submitted again: finished jobs are kept.
set -uo pipefail
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PROJECT="$(cd "${1:?usage: bash scripts/run_study.sh PROJECT [STAGE ...]}" && pwd)"; shift
STAGES="${*:-selftest synthetic run16 run18 run19 run20 paper verify}"
PY="${PY:-python}"
NCPU="$(getconf _NPROCESSORS_ONLN 2>/dev/null || echo 4)"
WORKERS="${WORKERS:-$(( NCPU > 4 ? NCPU - 2 : NCPU ))}"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export MPLBACKEND=Agg PYTHONHASHSEED=0 PYTHONUNBUFFERED=1 PYTHONWARNINGS=ignore
CODE="$REPO/pipeline"
LOGS="$PROJECT/logs"; mkdir -p "$LOGS" "$PROJECT/results"
echo "miRBurden study | repository $REPO | project $PROJECT | $WORKERS workers | stages: $STAGES"
( cd "$CODE" && md5sum -c --quiet MD5SUMS ) || { echo "FATAL: the pipeline code differs from the code of record (pipeline/MD5SUMS)"; exit 1; }
"$PY" "$REPO/scripts/check_environment.py" || echo "WARNING: package versions differ from the paper's (results may differ in the last digits)"
RC=0
for S in $STAGES; do
  echo "===== $S ($(date)) ====="
  M19="$PROJECT/results/miRBurden_run20"; [ -f "$M19/M1_metrics_every_model_every_cohort.tsv" ] || M19="$PROJECT/results/miRBurden_run19"
  case "$S" in
    selftest)
      "$PY" "$CODE/mirburden18.py" selftest --out "$PROJECT/results/selftest_algo" > "$LOGS/selftest18.txt" 2>&1; a=$?
      "$PY" "$CODE/mirburden16.py" selftest --out "$PROJECT/results/selftest_decisive" > "$LOGS/selftest16.txt" 2>&1; b=$?
      tail -1 "$LOGS/selftest18.txt"; tail -1 "$LOGS/selftest16.txt"
      if [ "$a" != 0 ] || [ "$b" = 3 ]; then echo "FATAL: a self-test failed (logs/selftest*.txt): results would not be trustworthy"; exit 9; fi ;;
    synthetic)
      "$PY" "$CODE/mirburden18.py" toy --out "$PROJECT/results/synthetic_algo" --workers "$WORKERS" --scale 0.1 > "$LOGS/synthetic18.txt" 2>&1 \
        && echo "synthetic study: every step finished" || { echo "synthetic study: a step failed (logs/synthetic18.txt)"; RC=1; } ;;
    run16)
      "$PY" -u "$CODE/mirburden16.py" run --config "$PROJECT/config.json" --project "$PROJECT" --workers "$WORKERS" 2>&1 | tee "$LOGS/run16.txt"
      r=${PIPESTATUS[0]}; [ "$r" = 4 ] && echo "time budget of a stage reached: run the same stage again to continue"; [ "$r" != 0 ] && RC=$r ;;
    run18)
      "$PY" -u "$CODE/mirburden18.py" run --config "$PROJECT/config.json" --project "$PROJECT" --workers "$WORKERS" \
        --run16-tables "$PROJECT/results/miRBurden_decisive/tables" 2>&1 | tee "$LOGS/run18.txt"
      r=${PIPESTATUS[0]}; [ "$r" = 4 ] && echo "time budget of a stage reached: run the same stage again to continue"; [ "$r" != 0 ] && RC=$r ;;
    run19)
      "$PY" -u "$CODE/ensclin19.py" run --algo "$PROJECT" --out "$PROJECT/results/work19" --code "$CODE" \
        --run16-tables "$PROJECT/results/miRBurden_decisive/tables" --workers "$WORKERS" 2>&1 | tee "$LOGS/run19.txt"
      "$PY" "$CODE/metrics19.py" "$PROJECT/results" "$PROJECT/results/miRBurden_run19" 2>&1 | tee -a "$LOGS/run19.txt" ;;
    run20)
      "$PY" -u "$CODE/hybrid20.py" run --algo "$PROJECT" --out "$PROJECT/results/work20" --code "$CODE" \
        --run16-tables "$PROJECT/results/miRBurden_decisive/tables" --workers "$WORKERS" 2>&1 | tee "$LOGS/run20.txt"
      "$PY" "$CODE/metrics20.py" "$PROJECT/results" "$PROJECT/results/miRBurden_run20" 2>&1 | tee -a "$LOGS/run20.txt" ;;
    paper)
      "$PY" "$REPO/paper/make_paper_outputs.py" --run18 "$PROJECT/results/miRBurden_algo/tables" \
        --run16 "$PROJECT/results/miRBurden_decisive/tables" --run19 "$M19" \
        --out "$PROJECT/paper_outputs" 2>&1 | tee "$LOGS/paper.txt" ;;
    verify)
      "$PY" "$REPO/paper/verify_reproduction.py" --run18 "$PROJECT/results/miRBurden_algo/tables" \
        --run19 "$M19" --tables "$PROJECT/paper_outputs/tables" 2>&1 | tee "$LOGS/verify.txt" ;;
    *) echo "unknown stage $S"; exit 2 ;;
  esac
done
echo "finished $(date) with exit code $RC"
exit $RC
