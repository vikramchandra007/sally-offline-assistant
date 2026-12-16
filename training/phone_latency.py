"""Measure the delay the phone app would feel, request by request.

Like the real app: the same tool list every time (7 phone tools + operate_phone + memory),
the clock moving forward between requests, and new requests each time. Needs a v3+
model (date at the END of the prompt, so the prompt cache keeps working).

Start the server on the phone first (see README), forward the port, then:
python phone_latency.py --model outputs/lfm25-mobile-actions-v3/merged --server http://127.0.0.1:8081
"""

import argparse
import json
import sys
import time
import urllib.request
from datetime import datetime, timedelta

from transformers import AutoTokenizer

from common import MEMORY_TOOLS, OPERATE_PHONE, add_name, add_tools_to_system, parse_tool_calls
from test_out_of_scope import all_seven_tools

sys.stdout.reconfigure(encoding="utf-8")

REQUESTS = [
    "Turn on the flashlight.",
    "Show me Big Ben on the map.",
    "Turn off the flashlight.",
    "Email raj@example.com with the subject 'Late' saying I'll be 10 minutes late.",
    "Create an event called Gym tomorrow at 6 PM.",
    "Turn on Bluetooth.",
    "Remember that my gym is on MG Road.",
    "What's 15% of 240?",
    "Add a contact named Priya Sharma.",
    "Open the Wi-Fi settings.",
    "Who am I talking to?",
]


def header(now):
    return (f"Current date and time given in YYYY-MM-DDTHH:MM:SS format: {now.isoformat(timespec='seconds')}\n"
            f"Day of week is {now.strftime('%A')}\n"
            "You are a model that can do function calling with the following functions\n")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", required=True, help="Model folder (only its chat template is used)")
    p.add_argument("--server", required=True)
    p.add_argument("--name", default="Sally", help="Assistant name put at the start of the prompt ('' for none)")
    args = p.parse_args()

    tok = AutoTokenizer.from_pretrained(args.model)
    tools = all_seven_tools() + [OPERATE_PHONE] + MEMORY_TOOLS  # fixed order, like the app
    now = datetime.now().replace(microsecond=0)
    times = []
    for i, request in enumerate(REQUESTS):
        now += timedelta(minutes=3, seconds=17)  # the clock moves between requests
        msgs = add_name(add_tools_to_system([{"role": "system", "content": header(now)},
                                             {"role": "user", "content": request}], tools, "cached"), args.name)
        prompt = tok.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False)[len(tok.bos_token):]
        body = json.dumps({"prompt": prompt, "n_predict": 80, "temperature": 0, "cache_prompt": True,
                           "return_tokens": True}).encode()
        start = time.time()
        req = urllib.request.Request(args.server.rstrip("/") + "/completion", body, {"Content-Type": "application/json"})
        with urllib.request.urlopen(req) as resp:
            r = json.load(resp)
        took = time.time() - start
        times.append(took)
        text = tok.decode(r["tokens"]).split("<|im_end|>")[0]
        calls = parse_tool_calls(text)
        answer = ("CALL " + ", ".join(f"{c['name']}({c['arguments']})" for c in calls)) if calls else text
        print(f"{took:5.1f}s  read {r['timings']['prompt_n']:>4} new tokens  {request[:45]:<45} -> {answer[:80]}")
    print(f"\nfirst request (cold): {times[0]:.1f}s   later requests: avg {sum(times[1:]) / len(times[1:]):.1f}s, "
          f"max {max(times[1:]):.1f}s")


if __name__ == "__main__":
    main()
