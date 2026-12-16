#!/usr/bin/env bash
# All v6 checks after training, v5 alongside where it's cheap. Logs: outputs-v6-*.log
set -e
cd "$(dirname "$0")"
PY=.venv/Scripts/python.exe
V5=outputs/lfm25-mobile-actions-v5/merged
V6=outputs/lfm25-mobile-actions-v6/merged
export PYTHONIOENCODING=utf-8
# navigation: 1,000 held-out AndroidControl test steps + the hand-made A70-style screens
$PY test_nav.py --limit 1000 --models $V5 $V6 > outputs-v6-nav.log 2>&1
$PY test_nav.py --tests data/v6_nav_a70_smoke.jsonl --limit 50 --show 11 --models $V5 $V6 > outputs-v6-nav-a70.log 2>&1
# everything v5 could do must still work (same tests as the README's v5 numbers)
$PY evaluate.py --model $V6 --limit 100 > outputs-v6-eval.log 2>&1
$PY test_out_of_scope.py --models $V6 > outputs-v6-oos.log 2>&1
$PY test_skills.py --models $V6 --tests data/v5_eval.jsonl > outputs-v6-skills.log 2>&1
# the two quirk fixes (event titles: new held-out set; recall: inside v5_eval's memory_recall_call)
$PY test_skills.py --models $V5 $V6 --tests data/v6_extra_eval.jsonl > outputs-v6-extra.log 2>&1
echo "ALL V6 TESTS DONE"
