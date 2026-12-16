"""Measure how often a model produces the correct Android tool call on held-out examples.

Checks two things per example:
  - right function   (e.g. it chose create_calendar_event)
  - exact match      (right function AND every argument correct)

Base model (before fine-tuning):  python evaluate.py --model LiquidAI/LFM2.5-1.2B-Instruct
Your fine-tuned model:            python evaluate.py --model outputs/lfm25-mobile-actions/merged
A GGUF phone file (start llama-server with it first, see README):
                                  python evaluate.py --model outputs/lfm25-mobile-actions/merged --server http://127.0.0.1:8080
"""

import argparse
import json
import sys
import urllib.request

from common import DEFAULT_LAYOUT, load_splits, parse_tool_calls

sys.stdout.reconfigure(encoding="utf-8")  # so non-English text in examples can't crash Windows logs


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", required=True,
                   help="Hugging Face id, merged model folder, or adapter folder. "
                        "With --server it's only used for its chat template.")
    p.add_argument("--server", help="URL of a running llama-server, to test a GGUF file instead")
    p.add_argument("--layout", default=DEFAULT_LAYOUT, choices=["original", "cached"],
                   help="Prompt layout the model was trained on: 'original' for v1/v2, 'cached' from v3")
    p.add_argument("--limit", type=int, default=200, help="How many eval examples to test")
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--max-new-tokens", type=int, default=160)
    p.add_argument("--show", type=int, default=5, help="Print this many mistakes")
    return p.parse_args()


class TransformersBackend:
    """Runs the model on the GPU with Hugging Face Transformers."""

    def __init__(self, model_path, tokenizer):
        import torch
        from transformers import AutoModelForCausalLM

        self.torch = torch
        self.tokenizer = tokenizer
        self.model = AutoModelForCausalLM.from_pretrained(model_path, dtype=torch.bfloat16, device_map="cuda")
        self.model.eval()

    def generate(self, prompts, max_new_tokens):
        enc = self.tokenizer(prompts, return_tensors="pt", padding=True, add_special_tokens=False).to("cuda")
        with self.torch.no_grad():
            out = self.model.generate(**enc, max_new_tokens=max_new_tokens, do_sample=False)
        return self.tokenizer.batch_decode(out[:, enc["input_ids"].shape[1]:], skip_special_tokens=False)

    def speed_report(self):
        return ""


class LlamaServerBackend:
    """Sends prompts to llama.cpp's llama-server, which runs a GGUF file (the phone format)."""

    def __init__(self, url, tokenizer):
        self.url = url.rstrip("/") + "/completion"
        self.tokenizer = tokenizer
        self.bos = tokenizer.bos_token or ""
        self.timings = []

    def generate(self, prompts, max_new_tokens):
        outputs = []
        for prompt in prompts:
            if self.bos and prompt.startswith(self.bos):
                prompt = prompt[len(self.bos):]  # llama-server adds the start token itself
            body = json.dumps({
                "prompt": prompt,
                "n_predict": max_new_tokens,
                "temperature": 0,
                "cache_prompt": True,
                # The server's text output hides special tokens like <|tool_call_start|>,
                # so ask for the raw token ids and decode them ourselves.
                "return_tokens": True,
            }).encode()
            req = urllib.request.Request(self.url, body, {"Content-Type": "application/json"})
            with urllib.request.urlopen(req) as resp:
                result = json.load(resp)
            self.timings.append(result.get("timings", {}))
            tokens = result.get("tokens")
            outputs.append(self.tokenizer.decode(tokens) if tokens else result["content"])
        return outputs

    def speed_report(self):
        def avg(key):
            vals = [t[key] for t in self.timings if t.get(key)]
            return sum(vals) / len(vals) if vals else 0
        seconds = [(t.get("prompt_ms", 0) + t.get("predicted_ms", 0)) / 1000 for t in self.timings]
        return (f"avg prompt reading:  {avg('prompt_per_second'):.0f} tokens/s "
                f"(~{avg('prompt_n'):.0f} new prompt tokens per request after caching)\n"
                f"avg answer writing:  {avg('predicted_per_second'):.0f} tokens/s\n"
                f"avg time per request: {sum(seconds) / max(len(seconds), 1):.1f} s "
                f"(fastest {min(seconds, default=0):.1f} s, slowest {max(seconds, default=0):.1f} s)")


def normalize(calls):
    """Make comparison forgiving about argument order and stray whitespace."""
    if calls is None:
        return None
    return sorted(
        (c["name"], json.dumps({k: v.strip() if isinstance(v, str) else v for k, v in c["arguments"].items()}, sort_keys=True))
        for c in calls
    )


def main():
    args = parse_args()
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    tokenizer.padding_side = "left"  # needed for batched generation
    if args.server:
        backend = LlamaServerBackend(args.server, tokenizer)
    else:
        backend = TransformersBackend(args.model, tokenizer)

    _, eval_ds = load_splits(limit_eval=args.limit, layout=args.layout)
    total = right_fn = exact = unparsed = 0
    mistakes = []

    for start in range(0, len(eval_ds), args.batch_size):
        batch = eval_ds.select(range(start, min(start + args.batch_size, len(eval_ds))))
        prompts = [tokenizer.apply_chat_template(row["prompt"], add_generation_prompt=True, tokenize=False) for row in batch]
        texts = backend.generate(prompts, args.max_new_tokens)

        for row, text in zip(batch, texts):
            text = text.split("<|im_end|>")[0]
            predicted = parse_tool_calls(text)
            expected = json.loads(row["target"])
            total += 1
            if predicted is None:
                unparsed += 1
            elif sorted(c["name"] for c in predicted) == sorted(c["name"] for c in expected):
                right_fn += 1
                if normalize(predicted) == normalize(expected):
                    exact += 1
                    continue
            if len(mistakes) < args.show:
                mistakes.append((row["prompt"][-1]["content"], expected, text))
        print(f"  {total}/{len(eval_ds)} done")

    for request, expected, got in mistakes:
        print(f"\nREQUEST:  {request}\nEXPECTED: {expected}\nGOT:      {got}")

    print(f"\nmodel: {args.server or args.model}")
    print(f"examples tested:     {total}")
    print(f"right function:      {right_fn / total:.1%}")
    print(f"exact match (args):  {exact / total:.1%}")
    print(f"no valid tool call:  {unparsed / total:.1%}")
    report = backend.speed_report()
    if report:
        print(report)


if __name__ == "__main__":
    main()
