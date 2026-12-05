#!/usr/bin/env bash
# Regenerate the project's main results with one command (M6 template, "Main Result Regeneration").
#
#   bash reproduce.sh          # full run, about 7 min on a laptop CPU
#   bash reproduce.sh --quick  # smoke test, about 1 min, writes results/m5_quick/ and results/m6_quick/
#
# Steps: sanity checks -> M5 final experiments (tuning, 10 protected splits, error analysis,
# ablations, subgroups) -> M6 parental-education follow-up -> print the main table.
# Seeds are fixed in the code (official split 42, protected splits 0-9, random_state 42).
#
# The held-out test set is NOT scored here. It was scored once on Nov 20 by src/test_final.py
# (results/m5/test_log.csv), and that script refuses to run a second time.
set -euo pipefail
cd "$(dirname "$0")"

PY="${PYTHON:-.venv/bin/python}"
if [ ! -x "$PY" ]; then
    echo "No virtual environment at .venv. Create it first (README, Environment Setup), or run PYTHON=python3 bash reproduce.sh" >&2
    exit 1
fi

QUICK=""
OUT5="results/m5"
OUT6="results/m6"
if [ "${1:-}" = "--quick" ]; then
    QUICK="--quick"
    OUT5="results/m5_quick"
    OUT6="results/m6_quick"
fi

echo "== 1/3 sanity checks"
"$PY" -m tests.test_pipeline

echo "== 2/3 final experiments (writes $OUT5/)"
"$PY" -m src.final_experiments $QUICK

echo "== 3/3 parental-education follow-up (writes $OUT6/)"
"$PY" -m src.m6_followup $QUICK

echo
echo "== Main table ($OUT5/main_results.md)"
cat "$OUT5/main_results.md"
echo
echo "Main figure: $OUT5/main_results.png    Follow-up: $OUT6/parent_ed_summary.md"
