"""v6 fixes for two known v5 quirks (README "Remaining v5 weak spots"). Habits only, no new facts.

1. "What did I tell you about my …" sometimes went to operate_phone instead of recall (v5: 14/18
   on memory_recall_call). Fix: more ways of asking about saved facts in training, with
   operate_phone in the tool list so the model learns memory beats screen navigation here.
   The held-out phrasings ("What did I tell you about …", "Can you look up …") stay unseen.
2. "Create an event called Gym tomorrow at 6 PM" -> title "Gym tomorrow at 6 PM". Fix: events named
   without quotes, followed by a time, with the title kept to just the name.

Writes data/v6_extra_train.jsonl and data/v6_extra_eval.jsonl (held-out titles + phrasings;
score with test_skills.py --tests data/v6_extra_eval.jsonl).

python build_v6_extra.py
"""

import json
import random
import sys
from collections import Counter
from datetime import timedelta
from pathlib import Path

from datasets import load_dataset

import build_v3_data as v3
from build_v3_data import (EVAL_NAMES, NAMING, RAG, TRAIN_FACTS, Builder, call, convo, eval_ex, expect_call,
                           now_of, say, train_ex)
from common import DATASET_ID

sys.stdout.reconfigure(encoding="utf-8")
OUT = Path(__file__).parent / "data"

ASK_MORE = ["What did I say about {m}?", "What have I told you about {m}?", "Did I tell you {m}?",
            "What do you know about {m}?", "Do you know {m}?", "Have I mentioned {m} to you?",
            "Remember {m}? What is it?", "What was {m} again?"]

EVENT_TITLES = (["Team standup", "Piano lesson", "Dentist", "Yoga class", "Lunch with Sam", "Project review",
                 "Haircut", "Car service", "Movie night", "Grocery run", "Call with Mom", "Study group",
                 "Football practice", "Doctor checkup", "Coffee with Arjun", "Budget meeting", "Run", "Meditation"],
                ["Gym", "Book club", "Swim class", "Guitar lesson", "Pottery class", "Vet visit"])
EVENT_PHRASES = (["Create an event called {t} {w}.", "Add an event called {t} {w}.", "Make a calendar event named {t} {w}.",
                  "Schedule {t} {w}.", "Put {t} on my calendar {w}.", "Add {t} to my calendar {w}.",
                  "Create a calendar event titled {t} {w}.", "New event called {t} {w}.", "Create an event {t} {w}."],
                 ["Create an event called {t} {w}.", "Set up an event named {t} {w}.",
                  "Can you add an event called {t} {w}?"])
MONTHS = ["January", "February", "March", "April", "May", "June", "July", "August", "September", "October",
          "November", "December"]


def when_phrases(now, rng):
    """(spoken time, datetime) pairs that are unambiguous from the prompt's date."""
    tom = now + timedelta(days=1)
    out = [("tomorrow at 6 PM", tom.replace(hour=18, minute=0)), ("tomorrow at 9 AM", tom.replace(hour=9, minute=0)),
           ("tomorrow at 7:30 PM", tom.replace(hour=19, minute=30)), ("at 6 PM tomorrow", tom.replace(hour=18, minute=0)),
           ("tomorrow morning at 8", tom.replace(hour=8, minute=0)), ("tomorrow evening at 7", tom.replace(hour=19, minute=0))]
    if now.hour < 15:
        out.append(("today at 5 PM", now.replace(hour=17, minute=0)))
    d = now + timedelta(days=rng.randint(3, 40))
    h = rng.choice([10, 11, 14, 15, 16])
    out.append((f"on {MONTHS[d.month - 1]} {d.day} at {h - 12 if h > 12 else h} {'PM' if h >= 12 else 'AM'}",
                d.replace(hour=h, minute=0)))
    return out


def events(b, rng, which, n):
    out = []
    for _ in range(n):
        h = b.header()
        spoken, dt = rng.choice(when_phrases(now_of(h), rng))
        dt = dt.replace(second=0, microsecond=0)
        title = rng.choice(EVENT_TITLES[which])
        req = rng.choice(EVENT_PHRASES[which]).format(t=title, w=spoken)
        p = convo(h, b.tools(), [{"role": "user", "content": req}])
        out.append(eval_ex(p, "event_title_only", expect_call("create_calendar_event", title=title)) if which
                   else train_ex(p, call("create_calendar_event", title=title, datetime=dt.isoformat()), "event_title"))
    return out


def recall_phrasings(b, rng):
    out = []
    for f in TRAIN_FACTS:
        for t in ASK_MORE:
            q = t.format(m=f["mine"])
            user = {"role": "user", "content": q}
            tools = b.tools(operate=rng.random() < 0.8, memory=True)
            out.append(train_ex(convo(b.header(), tools, [user], facts=None), call("recall", query=f["query"]),
                                "memory_recall_call"))
            after = [user, call("recall", query=f["query"])]
            out.append(train_ex(convo(b.header(), tools, after + [{"role": "tool", "content": f["first"]}], facts=None),
                                say(f["second"] + "."), "memory_after_recall"))
            out.append(train_ex(convo(b.header(), tools, after + [{"role": "tool", "content": "No saved facts found."}],
                                      facts=None),
                                say(f"I don't have {f['ref']} saved yet. Tell me and I'll remember it."), "memory_not_found"))
    return out


def main():
    rng = random.Random(61)
    raw = load_dataset(DATASET_ID, split="train")
    train_rows = raw.filter(lambda r: r["metadata"] == "train").shuffle(seed=12)
    eval_rows = raw.filter(lambda r: r["metadata"] == "eval")
    b_train, b_eval = Builder(train_rows, rng), Builder(eval_rows, random.Random(98))

    RAG["frac"] = 0.6
    NAMING.update(rng=random.Random(31))
    train = recall_phrasings(b_train, rng) + events(b_train, rng, 0, 300)

    RAG["frac"] = 0.0
    NAMING.update(rng=random.Random(81), pool=EVAL_NAMES)
    evals = events(b_eval, random.Random(71), 1, 30)

    def last_user(e):
        return next(m["content"] for m in reversed(e["prompt"]) if m["role"] == "user").lower()

    seen = {last_user(e) for e in train}
    v5_eval = [json.loads(line) for line in open(OUT / "v5_eval.jsonl", encoding="utf-8")]
    leaked = [last_user(e) for e in evals + v5_eval if last_user(e) in seen]
    assert not leaked, f"held-out requests leaked into training: {leaked[:5]}"

    for name, rows in (("v6_extra_train.jsonl", train), ("v6_extra_eval.jsonl", evals)):
        with open(OUT / name, "w", encoding="utf-8") as f:
            for e in rows:
                f.write(json.dumps(e, ensure_ascii=False) + "\n")
    print("train:", len(train), dict(Counter(e["kind"] for e in train)))
    print("eval:", len(evals), dict(Counter(e["skill"] for e in evals)))
    print("example:", train[-1]["prompt"][-1]["content"], "->", train[-1]["completion"][0]["content"])


if __name__ == "__main__":
    v3.NAMING["frac"] = 0.7
    main()
