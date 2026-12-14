#!/bin/bash
# Run the whole Call-First pipeline:
#   1. build_dataset.py — sheet dumps -> anonymised CSV (no phone numbers)
#   2. call_first.py    — cluster + score + ranked CSV, prints results
set -e
cd "$(dirname "$0")"
PY="$HOME/workspace/.venvs/aiml-projects/bin/python"
$PY build_dataset.py
echo
$PY call_first.py
