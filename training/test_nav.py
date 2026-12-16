"""Score screen navigation on held-out AndroidControl TEST steps (data/v6_nav_eval.jsonl, build_nav_data.py).

Each test is one step of a real recorded task: the goal, the steps done so far, the screen's
element list. The model must pick the next action.
  right action:  tap / type_text / scroll / go_back / open_app / finish, same as the person did
  right step:    right action AND right target: the element the person tapped (or any listed element
                 under the tap point, "lenient"), the right text field + text, scroll direction, app name

python test_nav.py --models outputs/lfm25-mobile-actions-v5/merged outputs/lfm25-mobile-actions-v6/merged
GGUF file:  python test_nav.py --models outputs/lfm25-mobile-actions-v6/merged --server http://127.0.0.1:8080
"""

import argparse
import gc
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

from common import parse_tool_calls

sys.stdout.reconfigure(encoding="utf-8")


def norm(s):
    return re.sub(r"\s+", " ", str(s or "")).strip().strip(".").lower()


def loose_call(text):
    """The call, even when it isn't wrapped in tool-call tokens (v5 sometimes wrote [tap(15)])."""
    calls = parse_tool_calls(text)
    if calls:
        return calls[0], True
    m = re.search(r"\[?\s*(\w+)\((.*?)\)\s*\]?", text, re.S)
    if not m:
        return None, False
    return {"name": m.group(1), "arguments": dict(re.findall(r"(\w+)=['\"](.*?)['\"]", m.group(2)))}, False


def element_of(args):
    return re.sub(r"\D", "", str(args.get("element", ""))) or None


def score(test, text):
    """-> (right action, right step strict, right step lenient, well-formed call)"""
    call, wrapped = loose_call(text)
    want = test["expect"]
    if not call or call["name"] != want["name"]:
        return False, False, False, wrapped
    a, w = call["arguments"], want["args"]
    name = want["name"]
    if name == "tap":
        el = element_of(a)
        strict = el == w["element"]
        return True, strict, strict or (el is not None and int(el) in test["ok_elements"]), wrapped
    if name == "type_text":
        ok = element_of(a) == w["element"] and norm(a.get("text")) == norm(w["text"])
        return True, ok, ok or (norm(a.get("text")) == norm(w["text"])), wrapped
    if name == "scroll":
        ok = norm(a.get("direction")) == w["direction"]
        return True, ok, ok, wrapped
    if name == "open_app":
        ok = norm(a.get("name")) == norm(w["name"])
        return True, ok, ok or norm(w["name"]).startswith(norm(a.get("name")) or "\0"), wrapped
    return True, True, True, wrapped  # go_back, finish, give_up: the action is the whole answer


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--models", nargs="+", required=True)
    p.add_argument("--server", help="Score a GGUF file via a running llama-server (one --models entry for its chat template)")
    p.add_argument("--tests", default=str(Path(__file__).parent / "data" / "v6_nav_eval.jsonl"))
    p.add_argument("--limit", type=int, default=600)
    p.add_argument("--max-new-tokens", type=int, default=96)
    p.add_argument("--show", type=int, default=6, help="Mistakes to print per model")
    args = p.parse_args()

    from transformers import AutoTokenizer

    from evaluate import LlamaServerBackend, TransformersBackend

    tests = [json.loads(line) for line in open(args.tests, encoding="utf-8")][:args.limit]
    results = {}
    for model in args.models:
        tok = AutoTokenizer.from_pretrained(model)
        tok.padding_side = "left"
        backend = LlamaServerBackend(args.server, tok) if args.server else TransformersBackend(model, tok)
        texts = []
        for i in range(0, len(tests), 16):
            prompts = [tok.apply_chat_template(t["prompt"], add_generation_prompt=True, tokenize=False) for t in tests[i:i + 16]]
            texts += [x.split("<|im_end|>")[0].strip() for x in backend.generate(prompts, args.max_new_tokens)]
            print(f"  {len(texts)}/{len(tests)}", end="\r")
        if backend.speed_report():
            print(backend.speed_report())
        del backend
        gc.collect()
        import torch
        torch.cuda.empty_cache()

        per = defaultdict(Counter)
        mistakes = []
        out_tokens = []
        for t, text in zip(tests, texts):
            act, strict, lenient, wrapped = score(t, text)
            kind = t["expect"]["name"]
            for k, v in (("n", 1), ("action", act), ("strict", strict), ("lenient", lenient), ("wrapped", wrapped)):
                per[kind][k] += v
                per["ALL"][k] += v
            out_tokens.append(len(tok(text, add_special_tokens=False)["input_ids"]))
            if not strict and len(mistakes) < args.show:
                goal = t["prompt"][1]["content"].split("\n")[0][len("Operate the phone's screen to do this task: "):]
                mistakes.append((goal, t["expect"], text))
        label = f"{args.server} (GGUF)" if args.server else model
        results[label] = (per, sum(out_tokens) / len(out_tokens))
        print(f"\n===== {label} =====")
        for goal, want, got in mistakes:
            print(f"  goal {goal[:70]!r}\n    expected {want['name']}{want['args']}\n    got      {got[:140]!r}")

    print("\n===== navigation steps (held-out AndroidControl test split) =====")
    kinds = ["ALL"] + sorted({k for per, _ in results.values() for k in per if k != "ALL"})
    for label, (per, avg_tokens) in results.items():
        print(f"\n{label}   (avg answer length {avg_tokens:.1f} tokens)")
        print(f"  {'action':<11}{'n':>5}{'right action':>14}{'right step':>12}{'lenient':>10}{'proper call':>13}")
        for k in kinds:
            c = per[k]
            if c["n"]:
                print(f"  {k:<11}{c['n']:>5}{c['action'] / c['n']:>14.1%}{c['strict'] / c['n']:>12.1%}"
                      f"{c['lenient'] / c['n']:>10.1%}{c['wrapped'] / c['n']:>13.1%}")


if __name__ == "__main__":
    main()
