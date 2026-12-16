"""Build training examples where the right answer is NOT a tool call.

Why: google/mobile-actions has a tool call in every example, so the v1 fine-tune
learned to always call something (18/18 made-up actions in test_out_of_scope.py).

Three kinds of examples (all use the same system prompt + tool list as real ones):
  near_miss    Real requests with the tool they need REMOVED from the list -> "Sorry, I can't ...".
               Teaches the model to check the tool list instead of guessing.
  no_tool      Phone requests none of the 7 tools can do (brightness, hotspot, food...) -> "Sorry, I can't ...".
  chat         Questions and small talk -> a short spoken answer, written by the UNTUNED model
               itself, so no new facts are taught (new facts in fine-tuning raise hallucination).

To keep test_out_of_scope.py honest, none of its requests or categories are used here.
Also writes data/near_miss_eval.jsonl, a held-out near-miss test from the eval split.

python build_no_call_data.py
"""

import json
import random
import re
import sys
from pathlib import Path

from datasets import load_dataset

from common import DATASET_ID, DEFAULT_MODEL, add_tools_to_system, clean_example, clean_tool

sys.stdout.reconfigure(encoding="utf-8")

OUT_DIR = Path(__file__).parent / "data"

# What each of the 7 tools lets the assistant do, for "Sorry, I can't ..." replies.
ABILITY = {
    "turn_on_flashlight": "turn on the flashlight",
    "turn_off_flashlight": "turn off the flashlight",
    "open_wifi_settings": "open the Wi-Fi settings",
    "create_calendar_event": "create calendar events",
    "show_map": "show places on the map",
    "send_email": "send emails",
    "create_contact": "add contacts",
}

REFUSALS = [
    "Sorry, I can't {a} yet.",
    "I can't {a} yet. That isn't one of my actions.",
]

# Phone requests with no matching tool. Deliberately DISJOINT from test_out_of_scope.py
# (which uses alarms, calls, Bluetooth, music, selfies, WhatsApp, weather, volume,
# YouTube, timers, screenshots, airplane mode).
NO_TOOL = {
    "change the screen brightness": [
        "Make the screen brighter.", "Turn the brightness down to {pct} percent.",
        "Dim my screen please.", "Set the brightness to maximum.", "Can you lower the screen brightness?"],
    "turn on Do Not Disturb": [
        "Turn on do not disturb.", "Silence all notifications until {time}.", "Enable DND mode.",
        "Don't let anyone bother me for the next {n} hours."],
    "check the battery": [
        "How much battery do I have left?", "What's my battery percentage?", "Is my phone charging?",
        "Check the battery level."],
    "translate text": [
        "Translate '{phrase}' into {lang}.", "How do you say '{phrase}' in {lang}?",
        "Translate this to {lang}: {phrase}"],
    "record audio": [
        "Start a voice recording.", "Record what I'm saying for the next {n} minutes.", "Make an audio note."],
    "scan QR codes": ["Scan this QR code.", "Open the QR scanner.", "Read the barcode on this box."],
    "turn on the hotspot": [
        "Turn on my mobile hotspot.", "Share my internet with my laptop.", "Enable tethering."],
    "check storage space": [
        "How much storage is left on my phone?", "Check my free space.", "What's taking up all my storage?"],
    "lock or restart the phone": ["Lock my phone.", "Restart the phone.", "Turn off my phone in {n} minutes."],
    "change the wallpaper": [
        "Change my wallpaper to something blue.", "Set a new lock screen wallpaper.",
        "Use my latest photo as the wallpaper."],
    "read your notifications": ["Read my notifications.", "What did {name} just send me?", "Any new messages?"],
    "order food": ["Order a {food} for dinner.", "Get me some {food} delivered.", "Reorder my last food order."],
    "book rides": ["Book me a cab to {place}.", "Get an Uber to {place}.", "Call a taxi for {time}."],
    "check your bank balance": [
        "What's my bank balance?", "How much money is in my account?", "Show my last transactions."],
    "change the ringtone": ["Change my ringtone.", "Set {song} as my ringtone."],
    "change location settings": ["Turn on GPS.", "Enable location services.", "Turn off location tracking."],
    "search the web": ["Search the web for {topic}.", "Google {topic} for me.", "Look up {topic} online."],
    "read the news": ["What's in the news today?", "Read me the headlines.", "Any news about {topic}?"],
    "check stock prices": ["How is {stock} stock doing?", "What's the price of {stock} today?"],
    "convert currency": ["Convert {n}00 dollars to rupees.", "How many euros is {n}000 yen?"],
    "change NFC settings": ["Turn on NFC.", "Enable contactless payments.", "Switch off NFC."],
    "book hotels": ["Book a hotel in {place} for this weekend.", "Find me a room near {place} for {n} nights."],
    "send payments": ["Pay {name} {n}00 rupees.", "Send money to {name} on UPI."],
}
FILLERS = {
    "pct": ["20", "50", "75"], "time": ["8 pm", "noon", "tomorrow morning"], "n": ["2", "3", "5"],
    "phrase": ["good morning", "where is the station", "thank you very much"],
    "lang": ["Spanish", "Hindi", "Japanese", "French"], "name": ["Aisha", "Rahul", "Mei", "Carlos", "Priya"],
    "food": ["pizza", "biryani", "sushi", "burger"], "place": ["the airport", "Central Station", "MG Road", "the office"],
    "song": ["my favorite song", "an old classic"], "topic": ["electric cars", "the cricket score", "black holes", "Python tutorials"],
    "stock": ["Apple", "Tesla", "Reliance", "NVIDIA"],
}

# Hand-written, so replies never claim an action that didn't happen
# (the untuned model answered "Cancel that." with "I've cancelled that request").
SMALL_TALK = {
    "Good morning!": "Good morning! What can I do for you?",
    "Good night!": "Good night! Sleep well.",
    "Hello!": "Hi! What can I do for you?",
    "Hey, what's up?": "Not much. What can I do for you?",
    "You're doing great.": "Thanks! Happy to help.",
    "I'm bored.": "Want me to do something on your phone? Just ask.",
    "That's cool.": "Glad you think so!",
    "Never mind.": "Okay.",
    "Okay.": "Okay. Let me know if you need anything.",
    "Sorry, wrong button.": "No problem.",
    "Can you hear me?": "Yes, I can hear you.",
    "Wait a second.": "Sure, take your time.",
    "I'm back.": "Welcome back! What can I do for you?",
    "Nothing, just testing.": "Okay, I'm here when you need me.",
    "Cancel that.": "Okay.",
    "Hmm.": "Take your time.",
    "Nice work.": "Thanks!",
    "Talk to you later.": "Talk to you later!",
    "I'm tired today.": "Sorry to hear that. Maybe take a short break?",
}
CAPABILITY_QUESTIONS = ["What can you do?", "What are you able to do on my phone?", "Which actions do you support?"]

ANSWER_STYLE = "You are a friendly voice assistant on a phone. Reply in one or two short sentences."


def expand(template, rng):
    return re.sub(r"\{(\w+)\}", lambda m: rng.choice(FILLERS[m.group(1)]), template)


def single_call_tool(row):
    """Name of the only tool the row's answer calls, or None if it calls several."""
    calls = [c for m in row["messages"] if m["role"] == "assistant" for c in (m["tool_calls"] or [])]
    names = {c["function"]["name"] for c in calls}
    return names.pop() if len(names) == 1 and len(calls) == 1 else None


def system_and_tools(row):
    """The row's real system header and its full tool list."""
    header = next(m["content"] for m in row["messages"] if m["role"] == "developer")
    return header, [clean_tool(t) for t in row["tools"]]


def example(row, user_text, answer, kind):
    header, tools = system_and_tools(row)
    # This builder made v2's data, so it keeps v2's prompt layout. (v3 uses build_v3_data.py.)
    prompt = add_tools_to_system([{"role": "system", "content": header}, {"role": "user", "content": user_text}],
                                 tools, layout="original")
    return {"prompt": prompt, "completion": [{"role": "assistant", "content": answer}], "target": "[]", "kind": kind}


def near_misses(rows, count, rng):
    out = []
    for row in rows:
        tool = single_call_tool(row)
        if tool not in ABILITY:
            continue
        ex = clean_example(row, exclude_tools={tool}, layout="original")
        ex["completion"] = [{"role": "assistant", "content": rng.choice(REFUSALS).format(a=ABILITY[tool])}]
        ex["target"] = "[]"
        ex["kind"] = "near_miss"
        ex["removed_tool"] = tool
        out.append(ex)
        if len(out) >= count:
            break
    return out


def capability_answer(row):
    """'What can you do?' answered from the tools actually listed in this example."""
    names = [t["function"]["name"] for t in row["tools"] if t["function"]["name"] in ABILITY]
    abilities = list(dict.fromkeys(ABILITY[n] for n in names))
    if len(abilities) > 1:
        abilities[-1] = "and " + abilities[-1]
    return "I can " + (", ".join(abilities) if len(abilities) > 2 else " ".join(abilities)) + "."


def chat_answers(prompts):
    """Let the UNTUNED model answer each prompt briefly (no tools), on the GPU.

    Returns None for answers that were cut off by the length limit.
    """
    from transformers import AutoTokenizer

    from evaluate import TransformersBackend

    tok = AutoTokenizer.from_pretrained(DEFAULT_MODEL)
    tok.padding_side = "left"
    backend = TransformersBackend(DEFAULT_MODEL, tok)
    answers = []
    for i in range(0, len(prompts), 32):
        chunk = prompts[i:i + 32]
        texts = [tok.apply_chat_template(
            [{"role": "system", "content": ANSWER_STYLE}, {"role": "user", "content": p}],
            add_generation_prompt=True, tokenize=False) for p in chunk]
        answers += [t.split("<|im_end|>")[0].strip() if "<|im_end|>" in t else None
                    for t in backend.generate(texts, max_new_tokens=80)]
        print(f"  chat answers: {len(answers)}/{len(prompts)}")
    return answers


def main():
    from test_out_of_scope import NO_MATCHING_TOOL, NO_TOOL_NEEDED

    rng = random.Random(42)
    raw = load_dataset(DATASET_ID, split="train")
    train_rows = raw.filter(lambda r: r["metadata"] == "train").shuffle(seed=7)
    eval_rows = raw.filter(lambda r: r["metadata"] == "eval")

    # 1. near-miss: from the train split; held-out test set from the eval split
    near = near_misses(train_rows, 1500, rng)
    near_eval = near_misses(eval_rows, 100, random.Random(1))

    # 2. phone requests with no matching tool
    # Later, when the screen-navigation loop exists, these answers become an
    # operate_phone(goal=...) call instead of a refusal.
    requests = sorted({(ability, expand(t, rng)) for ability, ts in NO_TOOL.items() for t in ts for _ in range(6)})
    no_tool = [example(train_rows[rng.randrange(len(train_rows))], req,  # 3 different system prompts each
                       rng.choice(REFUSALS).format(a=ability), "no_tool")
               for ability, req in requests for _ in range(3)]

    # 3. chat: Dolly how-to/advice questions (short, no context) + small talk, answered by the
    #    untuned model. Fact trivia ("open_qa") is left out on purpose: the small model often
    #    guesses facts wrong, and training on its guesses would reward confident guessing.
    dolly = load_dataset("databricks/databricks-dolly-15k", split="train").shuffle(seed=3)
    questions = [r["instruction"].strip() for r in dolly
                 if r["category"] in ("general_qa", "brainstorming") and not r["context"]
                 and len(r["instruction"]) < 120][:500]
    answers = chat_answers(questions)
    # Keep finished, single-paragraph, short answers (they'll be spoken aloud).
    chat = [example(train_rows[rng.randrange(len(train_rows))], q, a, "chat")
            for q, a in zip(questions, answers)
            if a and "<|tool_call" not in a and "\n" not in a and len(a) <= 300]
    for _ in range(3):  # few small-talk lines, so each appears with 3 different system prompts
        chat += [example(train_rows[rng.randrange(len(train_rows))], q, a, "chat") for q, a in SMALL_TALK.items()]
        for q in CAPABILITY_QUESTIONS:
            row = train_rows[rng.randrange(len(train_rows))]
            chat.append(example(row, q, capability_answer(row), "chat"))

    # Keep the out-of-scope test honest: none of its requests may appear in training.
    test_requests = {r.lower() for r in NO_TOOL_NEEDED + NO_MATCHING_TOOL}
    data = near + no_tool + chat
    leaked = [ex for ex in data if ex["prompt"][-1]["content"].lower() in test_requests]
    assert not leaked, f"test requests leaked into training: {leaked[:3]}"

    OUT_DIR.mkdir(exist_ok=True)
    with open(OUT_DIR / "no_call_train.jsonl", "w", encoding="utf-8") as f:
        for ex in data:
            ex.pop("removed_tool", None)
            f.write(json.dumps(ex, ensure_ascii=False) + "\n")
    with open(OUT_DIR / "near_miss_eval.jsonl", "w", encoding="utf-8") as f:
        for ex in near_eval:
            f.write(json.dumps(ex, ensure_ascii=False) + "\n")

    print(f"near_miss: {len(near)}  no_tool: {len(no_tool)}  chat: {len(chat)}  total: {len(data)}")
    print(f"held-out near-miss eval: {len(near_eval)}")
    print("\nsamples:")
    for kind in ("near_miss", "no_tool", "chat"):
        for ex in [e for e in data if e["kind"] == kind][:3]:
            print(f"  [{kind}] {ex['prompt'][-1]['content']!r} -> {ex['completion'][0]['content']!r}")


if __name__ == "__main__":
    main()
