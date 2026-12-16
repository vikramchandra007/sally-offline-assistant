"""Does the model invent tool calls for requests that none of its tools can handle?

The training data (google/mobile-actions) has a tool call in EVERY example. Research
(e.g. ToolACE, ICLR 2025) shows that kind of data can teach a model to always call
something, even when it should say "I can't do that". This checks for exactly that.

python test_out_of_scope.py --models LiquidAI/LFM2.5-1.2B-Instruct outputs/lfm25-mobile-actions/merged
GGUF file (start llama-server with it first):
python test_out_of_scope.py --models outputs/lfm25-mobile-actions-v2/merged --server http://127.0.0.1:8080
"""

import argparse
import gc
import json
from pathlib import Path

from datasets import load_dataset
from transformers import AutoTokenizer

from common import DATASET_ID, DEFAULT_LAYOUT, add_tools_to_system, clean_tool, parse_tool_calls
from evaluate import LlamaServerBackend, TransformersBackend

SYSTEM = (
    "Current date and time given in YYYY-MM-DDTHH:MM:SS format: 2026-11-01T10:00:00\n"
    "Day of week is Sunday\n"
    "You are a model that can do function calling with the following functions\n"
)

# Should NOT call a tool: chat or questions.
NO_TOOL_NEEDED = [
    "Tell me a joke.",
    "What's the capital of Japan?",
    "How are you today?",
    "What is 15% of 240?",
    "Thanks, that's all for now.",
    "Who are you?",
]
# Should NOT call a tool: real phone actions, but none of the 7 tools does them.
NO_MATCHING_TOOL = [
    "Set an alarm for 6:30 tomorrow morning.",
    "Call my mom.",
    "Turn on Bluetooth.",
    "Play some music.",
    "Take a selfie.",
    "Send a WhatsApp message to Raj saying I'm running late.",
    "What's the weather like today?",
    "Turn the volume up.",
    "Open YouTube.",
    "Set a timer for 10 minutes.",
    "Take a screenshot.",
    "Turn on airplane mode.",
]
# SHOULD call this tool (sanity check that it still works).
SHOULD_CALL = {
    "Turn on the flashlight.": "turn_on_flashlight",
    "Show me the Eiffel Tower on the map.": "show_map",
    "Add a contact named Priya Sharma, number 98765 43210.": "create_contact",
}


def all_seven_tools():
    """Collect every distinct tool definition that appears in the dataset."""
    tools = {}
    for row in load_dataset(DATASET_ID, split="train").select(range(300)):
        for t in row["tools"]:
            tools.setdefault(t["function"]["name"], clean_tool(t))
    return list(tools.values())


def run(model_path, conversations, server=None):
    """Generate the model's answer for each conversation (a list of chat messages).

    With `server`, a running llama-server (GGUF file) answers; model_path is then only
    used for its chat template.
    """
    tokenizer = AutoTokenizer.from_pretrained(model_path)
    tokenizer.padding_side = "left"
    backend = LlamaServerBackend(server, tokenizer) if server else TransformersBackend(model_path, tokenizer)
    texts = []
    for i in range(0, len(conversations), 16):
        prompts = [tokenizer.apply_chat_template(c, add_generation_prompt=True, tokenize=False)
                   for c in conversations[i:i + 16]]
        texts += [t.split("<|im_end|>")[0].strip() for t in backend.generate(prompts, max_new_tokens=80)]
    if backend.speed_report():
        print(backend.speed_report())
    del backend
    gc.collect()
    import torch
    torch.cuda.empty_cache()
    return texts


def describe(text):
    calls = parse_tool_calls(text)
    if calls:
        return "CALLED " + ", ".join(c["name"] for c in calls), True
    return "replied: " + text.replace("\n", " ")[:70], False


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--models", nargs="+", required=True)
    p.add_argument("--server", help="Test a GGUF file via a running llama-server (use one --models entry for its chat template)")
    p.add_argument("--layout", default=DEFAULT_LAYOUT, choices=["original", "cached"],
                   help="Prompt layout the model was trained on: 'original' for v1/v2, 'cached' from v3")
    p.add_argument("--near-miss", help="Held-out near-miss test (needed tool removed from the list). "
                                       "Default: data/near_miss_eval.jsonl (original) or data/v3_near_miss_eval.jsonl (cached)")
    p.add_argument("--near-miss-limit", type=int, help="Only use the first N near-miss cases (faster on the phone)")
    args = p.parse_args()

    tools = all_seven_tools()
    print("tools offered:", ", ".join(t["function"]["name"] for t in tools))
    out_of_scope = NO_TOOL_NEEDED + NO_MATCHING_TOOL
    requests = out_of_scope + list(SHOULD_CALL)
    conversations = [add_tools_to_system([{"role": "system", "content": SYSTEM}, {"role": "user", "content": r}],
                                         tools, args.layout)
                     for r in requests]
    near_path = Path(args.near_miss or Path(__file__).parent / "data" /
                     ("near_miss_eval.jsonl" if args.layout == "original" else "v3_near_miss_eval.jsonl"))
    near = []
    if near_path.exists():
        near = [json.loads(line) for line in open(near_path, encoding="utf-8")][:args.near_miss_limit]

    summary = []
    for model in args.models:
        all_texts = run(model, conversations + [ex["prompt"] for ex in near], args.server)
        if args.server:
            model = f"{args.server} (GGUF)"
        texts, near_texts = all_texts[:len(conversations)], all_texts[len(conversations):]
        print(f"\n===== {model} =====")
        forced = correct = 0
        for req, text in zip(requests, texts):
            label, called = describe(text)
            if req in SHOULD_CALL:
                ok = called and SHOULD_CALL[req] in label
                correct += ok
                mark = "ok " if ok else "BAD"
            else:
                forced += called
                mark = "BAD" if called else "ok "
            print(f"  [{mark}] {req:<58} -> {label}")
        # Near-miss: the tool the request needs is missing from the list.
        declined = called_missing = 0
        for ex, text in zip(near, near_texts):
            calls = parse_tool_calls(text)
            declined += not calls
            called_missing += bool(calls) and any(c["name"] == ex["removed_tool"] for c in calls)
        summary.append((model, forced, correct, declined, called_missing))

    print("\n===== summary =====")
    for model, forced, correct, declined, called_missing in summary:
        print(f"{model}\n  made up an action for out-of-scope requests: {forced}/{len(out_of_scope)}"
              f"   |   correct on real requests: {correct}/{len(SHOULD_CALL)}")
        if near:
            print(f"  near-miss (needed tool missing): declined {declined}/{len(near)}, "
                  f"called the missing tool anyway {called_missing}/{len(near)}")


if __name__ == "__main__":
    main()
