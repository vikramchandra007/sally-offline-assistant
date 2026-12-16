#!/usr/bin/env bash
# v6 pilot: does a one-line thought before each navigation call help?
# Two small LoRA runs on the SAME 6,000 navigation steps (nav data only, 1 epoch), then both are
# scored on held-out AndroidControl test steps next to v5. Log: outputs-pilot-nav.log
set -e
cd "$(dirname "$0")"
PY=.venv/Scripts/python.exe
head -6000 data/v6_nav_train.jsonl > data/pilot_nav_plain.jsonl
head -6000 data/v6_nav_think_train.jsonl > data/pilot_nav_think.jsonl
for v in plain think; do
  if [ ! -f outputs/pilot-nav-$v/merged/config.json ]; then
    $PY train.py --limit-train 1 --limit-eval 8 --epochs 1 --checkpointing on \
      --extra-data data/pilot_nav_$v.jsonl --output outputs/pilot-nav-$v
  fi
done
$PY test_nav.py --limit 500 --models outputs/pilot-nav-plain/merged outputs/pilot-nav-think/merged \
  outputs/lfm25-mobile-actions-v5/merged
$PY test_nav.py --tests data/v6_nav_a70_smoke.jsonl --limit 50 --models outputs/pilot-nav-plain/merged \
  outputs/pilot-nav-think/merged outputs/lfm25-mobile-actions-v5/merged
