#!/bin/bash
# Run the whole Call-First pipeline:
#   1. build_dataset.py — sheet dumps -> anonymised CSV (no phone numbers)
#   2. call_first.py    — cluster + score + ranked CSV, prints results
#
# Step 1 needs the raw sheet dumps in data/raw/, which contain real
# phone numbers and are therefore gitignored and never committed.
# On a fresh clone they are absent, so step 1 is skipped and the
# committed data/leads_anonymised.csv is ranked directly.
set -e
cd "$(dirname "$0")"

# Pick a Python: project venv if present, else python3, else python.
if [ -x "$HOME/workspace/.venvs/aiml-projects/bin/python" ]; then
  PY="$HOME/workspace/.venvs/aiml-projects/bin/python"
elif command -v python3 >/dev/null 2>&1; then
  PY="python3"
else
  PY="python"
fi

if ls data/raw/*.json >/dev/null 2>&1; then
  $PY build_dataset.py
  echo
else
  echo "data/raw/ not found — skipping dataset rebuild (raw dumps are"
  echo "private and uncommitted). Ranking the committed anonymised CSV."
  echo
fi
$PY call_first.py
