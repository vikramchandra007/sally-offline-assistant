"""Score models on v3's held-out skill tests (data/v3_eval.jsonl from build_v3_data.py).

Skills: memory (remember / recall / forget / using saved facts / never inventing),
follow-ups, talk-back after an action's result (including failures), routing to
operate_phone, and still preferring a direct tool when one exists.

python test_skills.py --models LiquidAI/LFM2.5-1.2B-Instruct outputs/lfm25-mobile-actions-v3/merged
GGUF file:  python test_skills.py --models outputs/lfm25-mobile-actions-v3/merged --server http://127.0.0.1:8080
"""

import argparse
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

from common import parse_tool_calls
from grounding import check_against_prompt
from test_out_of_scope import run

sys.stdout.reconfigure(encoding="utf-8")


def norm(value):
    """Lowercase, squash spaces, drop a trailing period and a leading 'the'
    ('Golden Gate Bridge' and 'the Golden Gate Bridge' find the same place)."""
    text = re.sub(r"\s+", " ", str(value or "")).strip().strip(".").lower()
    return re.sub(r"^the ", "", text)


def passes(expect, text):
    calls = parse_tool_calls(text)
    if expect["type"] == "text":
        low = text.lower()
        return (not calls
                and (not expect["contains_any"] or any(s.lower() in low for s in expect["contains_any"]))
                and not any(s.lower() in low for s in expect["not_contains"]))
    if not calls or calls[0]["name"] != expect["name"]:
        return False
    args = calls[0]["arguments"]
    return (all(norm(args.get(k)) == norm(v) for k, v in expect["args"].items())
            and all(norm(v) in norm(args.get(k)) for k, v in expect.get("args_contains", {}).items())
            and not any(args.get(k) for k in expect.get("forbid_args", [])))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--models", nargs="+", required=True)
    p.add_argument("--server", help="Test a GGUF file via a running llama-server (one --models entry for its chat template)")
    p.add_argument("--tests", default=str(Path(__file__).parent / "data" / "v4_eval.jsonl"),
                   help="Skill tests: data/v4_eval.jsonl (adds name + contact tests) or data/v3_eval.jsonl")
    p.add_argument("--show", type=int, default=2, help="Failures to print per skill")
    args = p.parse_args()

    tests = [json.loads(line) for line in open(args.tests, encoding="utf-8")]
    table, guard = {}, {}
    for model in args.models:
        texts = run(model, [t["prompt"] for t in tests], args.server)
        label = f"{args.server} (GGUF)" if args.server else model
        scores, failures = defaultdict(lambda: [0, 0]), defaultdict(list)
        blocked, wrongly_blocked, examples = 0, 0, []
        for t, text in zip(tests, texts):
            ok = passes(t["expect"], text)
            scores[t["skill"]][0] += ok
            scores[t["skill"]][1] += 1
            if not ok:
                failures[t["skill"]].append((next(m["content"] for m in reversed(t["prompt"]) if m["role"] == "user"),
                                             t["expect"], text))
            # The app's grounding check (grounding.py) on every action the model produced.
            problems = [p for c in (parse_tool_calls(text) or []) for p in check_against_prompt(c, t["prompt"])[1]]
            if problems:
                blocked += 1
                wrongly_blocked += ok
                examples.append(problems[0])
        table[label] = scores
        guard[label] = (blocked, wrongly_blocked, examples)
        print(f"\n===== {label} =====")
        for skill, fails in sorted(failures.items()):
            for request, expect, got in fails[:args.show]:
                print(f"  [{skill}] {request[:70]!r}\n      expected {expect}\n      got      {got[:120]!r}")

    skills = sorted({s for scores in table.values() for s in scores})
    print("\n===== summary (passed / total) =====")
    print(f"{'skill':<26}" + "".join(f"{Path(m).parent.name if 'merged' in m else m.split('/')[-1]:>28}" for m in table))
    for s in skills:
        print(f"{s:<26}" + "".join(f"{f'{table[m][s][0]}/{table[m][s][1]}':>28}" for m in table))
    for m in table:
        passed = sum(v[0] for v in table[m].values())
        total = sum(v[1] for v in table[m].values())
        print(f"TOTAL {m}: {passed}/{total} ({passed / total:.0%})")
    print("\n===== grounding check (what the app would block) =====")
    for m, (blocked, wrongly, examples) in guard.items():
        print(f"{m}\n  actions with an invented tool/email/number, blocked: {blocked}"
              f"   |   correct actions wrongly blocked: {wrongly}")
        for e in examples[:4]:
            print(f"    e.g. {e}")


if __name__ == "__main__":
    main()
