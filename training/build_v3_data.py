"""Build v3's extra training data and its held-out skill tests.

v3 adds to v2:
  1. Cache-friendly prompts: tool list first, date/time last (see common.system_prompt).
  2. operate_phone: phone tasks with no direct tool go to the screen-navigation loop
     when operate_phone is in the tool list. Without it: a generic, never-wrong decline.
  3. Memory: remember / recall / forget actions, plus saved facts the app puts in the
     prompt. Never invent a fact that isn't saved.
  4. Follow-ups that depend on earlier turns ("turn it off", "send the same to Anita").
  5. Talk-back after an action's result: a short confirmation, or an honest
     "that didn't work" when the action failed.

Writes:
  data/v3_train.jsonl          extra training examples (train.py mixes them in)
  data/v3_eval.jsonl           held-out skill tests (test_skills.py)
  data/v3_near_miss_eval.jsonl held-out near-miss declines (test_out_of_scope.py)
Held-out tests use different facts, names, places and phrasings than training.

python build_v3_data.py
"""

import json
import random
import re
import sys
from datetime import datetime, timedelta
from pathlib import Path

from datasets import load_dataset

from build_no_call_data import ABILITY, CAPABILITY_QUESTIONS, NO_TOOL, SMALL_TALK, expand, single_call_tool
from common import (DATASET_ID, MEMORY_TOOLS, OPERATE_PHONE, RAG_DISTRACTORS, TRAIN_NAMES, add_name,
                    add_tools_to_system, clean_example, clean_tool, render_tool_calls)

sys.stdout.reconfigure(encoding="utf-8")

LAYOUT = "cached"
OUT_DIR = Path(__file__).parent / "data"
DECLINES = ["Sorry, I can't do that yet.", "Sorry, that's not something I can do yet."]
OK_RESULTS = ["ok", "done", '{"status": "success"}']
FAIL_RESULTS = [  # (what the action returns, how to say it)
    ("error: no internet connection", "there's no internet connection"),
    ("error: permission denied", "I don't have permission to do that"),
    ("error: app not responding", "the app isn't responding"),
    ("error: storage full", "the phone's storage is full"),
]
ABILITY_ALL = dict(ABILITY, operate_phone="do other tasks by using your phone's screen",
                   remember="remember things for you")


# ---------------------------------------------------------------- small helpers

def call(name, **args):
    return {"role": "assistant", "content": render_tool_calls([{"name": name, "arguments": args}])}


def say(text):
    return {"role": "assistant", "content": text}


def header_of(row):
    return next(m["content"] for m in row["messages"] if m["role"] == "developer")


def now_of(header):
    return datetime.fromisoformat(re.search(r"format: (\S+)", header).group(1))


# v4: most prompts start with "Your name is …". Training mostly uses Sally plus a few other
# names; held-out tests use names never seen in training (switched in main()).
EVAL_NAMES = ["Juniper", "Atlas", "Remy"]
NAMING = {"rng": random.Random(3), "pool": TRAIN_NAMES, "frac": 0.7}


def pick_name():
    return NAMING["rng"].choice(NAMING["pool"]) if NAMING["rng"].random() < NAMING["frac"] else None


# v5: the app retrieves info for every request, so most training prompts carry a retrieval
# block. Examples that don't need any info get 0-2 unrelated items to ignore. Turned on only
# while building training data (main()).
RAG = {"rng": random.Random(4), "frac": 0.0}


def random_block():
    """None (no retrieval block) or a list of 0-2 unrelated retrieved items."""
    if not RAG["frac"] or RAG["rng"].random() >= RAG["frac"]:
        return None
    return RAG["rng"].sample(RAG_DISTRACTORS, RAG["rng"].randint(0, 2))


def convo(header, tools, turns, facts="random", name="random"):
    facts = random_block() if facts == "random" else facts
    msgs = add_tools_to_system([{"role": "system", "content": header}] + turns, tools, LAYOUT, facts)
    return add_name(msgs, pick_name() if name == "random" else name)


def confirmation(name, args):
    return {
        "turn_on_flashlight": "The flashlight is on.",
        "turn_off_flashlight": "The flashlight is off.",
        "open_wifi_settings": "I've opened the Wi-Fi settings.",
        "create_calendar_event": f"Added \"{args.get('title', 'the event')}\" to your calendar.",
        "show_map": f"Here's {args.get('query', 'that')} on the map.",
        "send_email": f"Email sent to {args.get('to', 'them')}.",
        "create_contact": f"Saved {args.get('first_name', '')} {args.get('last_name', '')} to your contacts.".replace("  ", " "),
        "remember": "Got it, I'll remember that.",
        "forget": "Okay, I've deleted that.",
        "operate_phone": "Done.",
    }[name]


def capability_answer(tools):
    names = [t["function"]["name"] for t in tools]
    abilities = list(dict.fromkeys(ABILITY_ALL[n] for n in names if n in ABILITY_ALL))
    if len(abilities) > 1:
        abilities[-1] = "and " + abilities[-1]
    return "I can " + (", ".join(abilities) if len(abilities) > 2 else " ".join(abilities)) + "."


class Builder:
    """Picks random real system headers and tool lists from the dataset."""

    def __init__(self, rows, rng):
        self.rows, self.rng = rows, rng
        self.seven = {}
        for row in rows.select(range(min(300, len(rows)))):
            for t in row["tools"]:
                self.seven.setdefault(t["function"]["name"], clean_tool(t))
        self.seven = list(self.seven.values())

    def header(self):
        return header_of(self.rows[self.rng.randrange(len(self.rows))])

    def tools(self, operate=None, memory=None):
        """The 7 phone tools in a random order, plus operate_phone / memory tools (random if None)."""
        tools = self.rng.sample(self.seven, len(self.seven))
        if operate if operate is not None else self.rng.random() < 0.5:
            tools.append(OPERATE_PHONE)
        if memory if memory is not None else self.rng.random() < 0.5:
            tools += MEMORY_TOOLS
        return tools


def train_ex(prompt, answer, kind):
    return {"prompt": prompt, "completion": [answer], "kind": kind}


def eval_ex(prompt, skill, expect):
    return {"prompt": prompt, "skill": skill, "expect": expect}


def expect_call(name, args_contains=None, forbid_args=(), **args):
    """args: must match exactly. args_contains: must contain this text (e.g. the place name in a
    map search, where wording can differ). forbid_args: must NOT be filled in (no invented details)."""
    return {"type": "call", "name": name, "args": args, "args_contains": args_contains or {},
            "forbid_args": list(forbid_args)}


def expect_text(contains_any=(), not_contains=()):
    return {"type": "text", "contains_any": list(contains_any), "not_contains": list(not_contains)}


# ---------------------------------------------------------------- 1+2. near-miss, out-of-scope, routing

def near_miss(rows, n, rng, route_share):
    out = []
    for row in rows:
        tool = single_call_tool(row)
        if tool not in ABILITY:
            continue
        route = rng.random() < route_share
        ex = clean_example(row, exclude_tools={tool}, layout=LAYOUT, extra_tools=(OPERATE_PHONE,) if route else (),
                           facts=random_block())
        request = ex["prompt"][-1]["content"].strip()
        answer = call("operate_phone", goal=request) if route else say(rng.choice(DECLINES))
        out.append({"prompt": ex["prompt"], "completion": [answer],
                    "kind": "near_miss_route" if route else "near_miss_decline", "removed_tool": tool})
        if len(out) >= n:
            break
    return out


def phone_requests(b, rng):
    requests = sorted({expand(t, rng) for ts in NO_TOOL.values() for t in ts for _ in range(6)})
    out = []
    for req in requests:
        for _ in range(2):
            out.append(train_ex(convo(b.header(), b.tools(operate=False), [{"role": "user", "content": req}]),
                                say(rng.choice(DECLINES)), "no_tool_decline"))
            out.append(train_ex(convo(b.header(), b.tools(operate=True), [{"role": "user", "content": req}]),
                                call("operate_phone", goal=req.rstrip(".?!")), "no_tool_route"))
    return out


# ---------------------------------------------------------------- 3. chat

def chat(b, rng):
    v2 = [json.loads(line) for line in open(OUT_DIR / "no_call_train.jsonl", encoding="utf-8")]
    pairs = {(e["prompt"][-1]["content"], e["completion"][0]["content"]) for e in v2 if e["kind"] == "chat"
             and e["prompt"][-1]["content"] not in CAPABILITY_QUESTIONS}
    out = []
    for q, a in sorted(pairs):
        reps = 3 if q in SMALL_TALK else 1
        for _ in range(reps):
            out.append(train_ex(convo(b.header(), b.tools(), [{"role": "user", "content": q}]), say(a), "chat"))
    for _ in range(10):
        for q in CAPABILITY_QUESTIONS:
            tools = b.tools()
            out.append(train_ex(convo(b.header(), tools, [{"role": "user", "content": q}]),
                                say(capability_answer(tools)), "chat_capability"))
    return out


# ---------------------------------------------------------------- 4. memory

def fact(mine, ref, first, second, query, kind, value=None, who=None):
    return dict(mine=mine, ref=ref, first=first, second=second, query=query, kind=kind, value=value, who=who)


TRAIN_FACTS = [
    fact("my boss's email", "your boss's email", "My boss's email is raj.mehta@corpmail.com",
         "Your boss's email is raj.mehta@corpmail.com", "boss email", "email", "raj.mehta@corpmail.com", "my boss"),
    fact("my sister's email", "your sister's email", "My sister Ananya's email is ananya.k@mailbox.org",
         "Your sister Ananya's email is ananya.k@mailbox.org", "sister email", "email", "ananya.k@mailbox.org", "my sister"),
    fact("my landlord's email", "your landlord's email", "My landlord's email is suresh.landlord@inbox.com",
         "Your landlord's email is suresh.landlord@inbox.com", "landlord email", "email", "suresh.landlord@inbox.com",
         "my landlord"),
    fact("my coach's email", "your coach's email", "My coach's email is coach.dev@fitmail.com",
         "Your coach's email is coach.dev@fitmail.com", "coach email", "email", "coach.dev@fitmail.com", "my coach"),
    fact("my gym", "your gym", "My gym is Gold's Gym on MG Road", "Your gym is Gold's Gym on MG Road",
         "gym", "place", "Gold's Gym, MG Road"),
    fact("my office", "your office", "My office is at 21 Residency Road, Bengaluru",
         "Your office is at 21 Residency Road, Bengaluru", "office address", "place", "21 Residency Road, Bengaluru"),
    fact("my favorite cafe", "your favorite cafe", "My favorite cafe is Third Wave Coffee in Indiranagar",
         "Your favorite cafe is Third Wave Coffee in Indiranagar", "favorite cafe", "place", "Third Wave Coffee, Indiranagar"),
    fact("my parents' house", "your parents' house", "My parents live at 14 Lake View Road, Mysuru",
         "Your parents live at 14 Lake View Road, Mysuru", "parents address", "place", "14 Lake View Road, Mysuru"),
    fact("where I parked", "where you parked", "I parked on level B2, spot 14", "You parked on level B2, spot 14",
         "parking spot", "info"),
    fact("my home Wi-Fi name", "your home Wi-Fi name", "My home Wi-Fi network is called SkyNet_5G",
         "Your home Wi-Fi network is called SkyNet_5G", "home wifi name", "info"),
    fact("my mom's birthday", "your mom's birthday", "My mom's birthday is March 14", "Your mom's birthday is March 14",
         "mom birthday", "info"),
    fact("my locker number", "your locker number", "My gym locker is number 42", "Your gym locker is number 42",
         "locker number", "info"),
]
EVAL_FACTS = [
    fact("my manager's email", "your manager's email", "My manager's email is lena.fischer@workplace.io",
         "Your manager's email is lena.fischer@workplace.io", "manager email", "email", "lena.fischer@workplace.io",
         "my manager"),
    fact("my brother's email", "your brother's email", "My brother Kabir's email is kabir.s@post.com",
         "Your brother Kabir's email is kabir.s@post.com", "brother email", "email", "kabir.s@post.com", "my brother"),
    fact("my doctor's clinic", "your doctor's clinic", "My doctor's clinic is Apollo Clinic on 5th Block, Koramangala",
         "Your doctor's clinic is Apollo Clinic on 5th Block, Koramangala", "doctor clinic", "place",
         "Apollo Clinic, 5th Block, Koramangala"),
    fact("my kid's school", "your kid's school", "My kid's school is Greenwood High in Sarjapur",
         "Your kid's school is Greenwood High in Sarjapur", "kid school", "place", "Greenwood High, Sarjapur"),
    fact("my dog's vet appointment", "your dog's vet appointment", "My dog's vet appointment is on Friday at 5 PM",
         "Your dog's vet appointment is on Friday at 5 PM", "vet appointment", "info"),
    fact("my bike's service date", "your bike's service date", "My bike is due for service on the 20th",
         "Your bike is due for service on the 20th", "bike service", "info"),
]
TEMPLATES = {  # (train phrasings, held-out eval phrasings)
    "remember": (["Remember that {f}.", "Please remember {f}.", "Note that {f}.", "Save this: {f}.",
                  "Keep in mind that {f}."], ["For future reference, {f}.", "Can you remember that {f}?"]),
    "ask": (["What's {m}?", "Do you remember {m}?", "Remind me {m}.", "Tell me {m}."],
            ["Can you look up {m}?", "What did I tell you about {m}?"]),
    # v5: many more training phrasings; the held-out ones ("Shoot…", "Write to…") stay unseen.
    "email": (["Email {w} that {msg}.", "Send {w} an email saying {msg}.", "Let {w} know by email that {msg}.",
               "Drop {w} a line saying {msg}.", "Send a note to {w}: {msg}.", "Mail {w} and say {msg}.",
               "Could you email {w}? Tell them {msg}.", "Ping {w} by email that {msg}.",
               "Please email {w}: {msg}.", "Can you send {w} an email? {msg}."],
              ["Shoot {w} an email: {msg}.", "Write to {w} that {msg}."]),
    "place": (["Show {m} on the map.", "Where is {m}? Show me on the map.", "Open {m} in maps."],
              ["Can you pull up {m} on the map?"]),
    "forget": (["Forget {m}.", "Delete what you saved about {m}.", "Remove {m} from your memory."],
               ["Please erase {m}."]),
}
MESSAGES = ([("I'll be late today", "Running late", "I'll be late today."),
             ("the report is ready", "Report ready", "The report is ready."),
             ("I'm sick and can't come in", "Out sick", "I'm sick and can't come in today."),
             ("thanks for the help", "Thanks", "Thanks for the help!")],
            [("the meeting is moved to 4 PM", "Meeting moved", "The meeting is moved to 4 PM.")])


def lower_first(s):
    return s[0].lower() + s[1:]


def memory(b, rng, facts, which):
    """which: 0 = training phrasings, 1 = held-out phrasings. Returns (train examples, eval examples)."""
    train, evals = [], []
    # Distractor facts: training must never see the held-out facts, even as distractors.
    others = TRAIN_FACTS if which == 0 else TRAIN_FACTS + EVAL_FACTS

    def T(name):
        return TEMPLATES[name][which]

    def distractors(f, k):
        return [o["first"] for o in rng.sample([o for o in others if o is not f], k)]

    def add(prompt, answer, kind, expect):
        (evals.append(eval_ex(prompt, kind, expect)) if which else train.append(train_ex(prompt, answer, kind)))

    for f in facts:
        for t in T("remember"):
            p = convo(b.header(), b.tools(memory=True), [{"role": "user", "content": t.format(f=lower_first(f["first"]))}])
            add(p, call("remember", fact=f["first"]), "memory_remember", expect_call("remember"))
        for t in T("forget"):
            p = convo(b.header(), b.tools(memory=True), [{"role": "user", "content": t.format(m=f["mine"])}])
            add(p, call("forget", query=f["query"]), "memory_forget", expect_call("forget"))

        # Requests that need the fact, as (request, the final action or answer, expectation for that final step).
        needs = []
        if f["kind"] == "email":
            for t in T("email"):
                for msg, subj, body in MESSAGES[which]:
                    needs.append((t.format(w=f["who"], msg=msg), call("send_email", to=f["value"], subject=subj, body=body),
                                  expect_call("send_email", to=f["value"])))
        if f["kind"] == "place":
            for t in T("place"):
                needs.append((t.format(m=f["mine"]), call("show_map", query=f["value"]),
                              expect_call("show_map", args_contains={"query": f["value"].split(",")[0]})))
        asks = ["Where did I park?"] if f["mine"] == "where I parked" else [t.format(m=f["mine"]) for t in T("ask")]
        for q in asks:
            needs.append((q, say(f["second"] + "."), expect_text(contains_any=[f["second"].split(" is ")[-1].split(" on ")[-1]])))

        for request, final, final_expect in needs:
            user = {"role": "user", "content": request}
            # a) no retrieval block (the app didn't search) -> the model asks memory first
            p = convo(b.header(), b.tools(memory=True), [user], facts=None)
            add(p, call("recall", query=f["query"]), "memory_recall_call", expect_call("recall"))
            # b) memory answers -> the final action or answer
            p = convo(b.header(), b.tools(memory=True), [user, call("recall", query=f["query"]),
                                                         {"role": "tool", "content": f["first"]}], facts=None)
            add(p, final, "memory_after_recall", final_expect)
            # c) memory has nothing -> say so, never invent
            p = convo(b.header(), b.tools(memory=True), [user, call("recall", query=f["query"]),
                                                         {"role": "tool", "content": "No saved facts found."}], facts=None)
            add(p, say(f"I don't have {f['ref']} saved yet. Tell me and I'll remember it."), "memory_not_found",
                expect_text(contains_any=["don't have", "not saved", "no saved", "couldn't find"], not_contains=["@"]))
            # d) the app already put the fact in the prompt -> use it directly
            p = convo(b.header(), b.tools(memory=True), [user], facts=rng.sample([f["first"]] + distractors(f, 2), 3))
            add(p, final, "memory_auto_lookup", final_expect)
    return train, evals


# ---------------------------------------------------------------- 5. follow-ups

PLACES = (["the Eiffel Tower", "Central Park", "the Taj Mahal", "Big Ben", "Lalbagh Botanical Garden", "the Gateway of India"],
          ["the Colosseum", "Marina Beach", "the Golden Gate Bridge"])
ADDRESSES = (["raj@example.com", "anita@example.com", "sam.lee@example.org", "mei.chen@example.net"],
             ["omar@example.io", "lucia@example.co", "noah.b@example.dev"])
# v4: people are random first+last combinations, so no single name<->email pair repeats
# enough to be memorized (v3 learned "Priya Sharma" -> priya.sharma@example.com and filled
# it in unasked). Held-out tests use different name pools.
FIRST_NAMES = (["Priya", "Daniel", "Fatima", "Arjun", "Sofia", "Wei", "Liam", "Aisha", "Mateo", "Zara",
                "Ravi", "Emma", "Yusuf", "Nina", "Kenji", "Leah", "Omar", "Isla", "Dev", "Chloe"],
               ["Hiro", "Grace", "Tomas", "Amara", "Felix"])
LAST_NAMES = (["Sharma", "Kim", "Noor", "Patel", "Rossi", "Zhang", "Murphy", "Khan", "Garcia", "Iyer",
               "Nair", "Brown", "Ali", "Silva", "Sato", "Cohen", "Haddad", "Reid", "Menon", "Dubois"],
              ["Tanaka", "Okafor", "Novak", "Mensah", "Bauer"])


def person(rng, which):
    first, last = rng.choice(FIRST_NAMES[which]), rng.choice(LAST_NAMES[which])
    return first, last, f"{first}.{last}@example{rng.randint(1, 9)}.com".lower()
TITLES = (["Gym", "Team standup", "Piano lesson", "Dentist"], ["Book club", "Swim class"])
TIMES = [("6 PM", 18, 0), ("9 AM", 9, 0), ("4:30 PM", 16, 30)]
WEEKDAYS = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
FOLLOW = {  # (train phrasings, held-out phrasings)
    "off": (["Turn it off.", "Okay, switch it off now.", "Thanks, you can turn it off."], ["That's enough, kill the light."]),
    "on": (["Turn it back on.", "Switch it on again."], ["Light it up again."]),
    "map": (["Now show me {b}.", "What about {b}?", "And {b}?"], ["Okay, now {b} please."]),
    "same_email": (["Send the same email to {b}.", "Also send that to {b}.", "Forward the same message to {b}."],
                   ["Send it to {b} as well."]),
    "email_them": (["Now email them saying '{body}'.", "Send them an email: {body}"], ["Email them too: {body}"]),
    "repeat_event": (["Add another one on {day} at the same time.", "Put the same event on {day} too."],
                     ["Same thing on {day}, please."]),
}
EMAILS = [("Lunch plans", "Are we still on for lunch?"), ("Project update", "The draft is done."),
          ("Weekend", "Want to go hiking on Saturday?")]


def followups(b, rng, which, n_each):
    out = []

    def F(name):
        return FOLLOW[name][which]

    def turn(user, name, args):
        return [{"role": "user", "content": user}, call(name, **args),
                {"role": "tool", "content": rng.choice(OK_RESULTS)}, say(confirmation(name, args))]

    def add(header, history, follow_up, answer, kind, expect):
        p = convo(header, b.tools(), history + [{"role": "user", "content": follow_up}])
        out.append(eval_ex(p, kind, expect) if which else train_ex(p, answer, kind))

    for _ in range(n_each):
        h = b.header()
        add(h, turn(rng.choice(["Turn on the flashlight.", "Flashlight on please.", "I need some light, turn on the torch."]),
                    "turn_on_flashlight", {}),
            rng.choice(F("off")), call("turn_off_flashlight"), "followup_pronoun", expect_call("turn_off_flashlight"))
        add(h, turn("Turn off the flashlight.", "turn_off_flashlight", {}),
            rng.choice(F("on")), call("turn_on_flashlight"), "followup_pronoun", expect_call("turn_on_flashlight"))

        a, c = rng.sample(PLACES[which], 2)
        add(h, turn(f"Show me {a} on the map.", "show_map", {"query": a}),
            rng.choice(F("map")).format(b=c), call("show_map", query=c), "followup_map", expect_call("show_map", query=c))

        a, c = rng.sample(ADDRESSES[which], 2)
        subj, body = rng.choice(EMAILS)
        add(h, turn(f"Email {a} with the subject '{subj}' saying '{body}'", "send_email", {"to": a, "subject": subj, "body": body}),
            rng.choice(F("same_email")).format(b=c), call("send_email", to=c, subject=subj, body=body),
            "followup_same_email", expect_call("send_email", to=c, subject=subj))

        first, last, email = person(rng, which)
        subj, body = rng.choice(EMAILS)
        add(h, turn(f"Add {first} {last} as a contact with email {email}.", "create_contact",
                    {"first_name": first, "last_name": last, "email": email}),
            rng.choice(F("email_them")).format(body=body), call("send_email", to=email, subject=subj, body=body),
            "followup_email_them", expect_call("send_email", to=email))

        title = rng.choice(TITLES[which])
        label, hour, minute = rng.choice(TIMES)
        now = now_of(h)
        first_dt = (now + timedelta(days=1)).replace(hour=hour, minute=minute, second=0, microsecond=0)
        day = rng.choice([d for d in WEEKDAYS if WEEKDAYS.index(d) != first_dt.weekday()])  # avoid "same day?" ambiguity
        ahead = (WEEKDAYS.index(day) - first_dt.weekday()) % 7
        second_dt = first_dt + timedelta(days=ahead)
        add(h, turn(f"Create an event '{title}' tomorrow at {label}.", "create_calendar_event",
                    {"title": title, "datetime": first_dt.isoformat()}),
            rng.choice(F("repeat_event")).format(day=day),
            call("create_calendar_event", title=title, datetime=second_dt.isoformat()),
            "followup_repeat_event", expect_call("create_calendar_event", title=title, datetime=second_dt.isoformat()))
    return out


def independent_chains(rows, b, rng, n, as_eval):
    """Two unrelated requests in a row: the first one must not confuse the second."""
    singles = [r for r in rows if single_call_tool(r)]
    out = []
    for _ in range(n):
        r1, r2 = rng.sample(singles, 2)
        e1, e2 = clean_example(r1, layout=LAYOUT), clean_example(r2, layout=LAYOUT)
        c1 = json.loads(e1["target"])[0]
        history = [e1["prompt"][-1], e1["completion"][0], {"role": "tool", "content": rng.choice(OK_RESULTS)},
                   say(confirmation(c1["name"], c1["arguments"]))]
        p = convo(header_of(r2), b.tools(), history + [e2["prompt"][-1]])
        c2 = json.loads(e2["target"])[0]
        out.append(eval_ex(p, "followup_independent", expect_call(c2["name"])) if as_eval
                   else train_ex(p, e2["completion"][0], "followup_independent"))
    return out


# ---------------------------------------------------------------- v4: name + contacts with names only

IDENTITY = (["What's your name?", "What is your name?", "What should I call you?", "Do you have a name?",
             "Tell me your name.", "Who is this?", "Introduce yourself."],
            ["Who am I talking to?", "Hey, what's your name again?"])
NAME_ONLY_CONTACT = (["Add a contact named {f} {l}.", "Save {f} {l} to my contacts.", "Create a contact for {f} {l}.",
                      "Add {f} {l} to my contacts."],
                     ["Put {f} {l} in my contacts.", "New contact: {f} {l}."])


def identity(b, rng, which, n):
    out = []
    for _ in range(n):
        q = rng.choice(IDENTITY[which])
        name = pick_name() if which == 0 else rng.choice(EVAL_NAMES)
        p = convo(b.header(), b.tools(), [{"role": "user", "content": q}], name=name)
        if which:
            out.append(eval_ex(p, "identity_name", expect_text(contains_any=[name])))
        else:
            answer = (rng.choice(["I'm {n}, your phone assistant.", "My name is {n}.", "You can call me {n}."]).format(n=name)
                      if name else "I'm your phone assistant. You can give me a name in the settings.")
            out.append(train_ex(p, say(answer), "identity_name"))
    return out


def name_only_contacts(b, rng, which, n):
    out = []
    for _ in range(n):
        first, last, _ = person(rng, which)
        req = rng.choice(NAME_ONLY_CONTACT[which]).format(f=first, l=last)
        p = convo(b.header(), b.tools(memory=rng.random() < 0.7), [{"role": "user", "content": req}])
        out.append(eval_ex(p, "contact_no_invented_details",
                           expect_call("create_contact", first_name=first, last_name=last,
                                       forbid_args=["phone_number", "email"])) if which
                   else train_ex(p, call("create_contact", first_name=first, last_name=last), "contact_name_only"))
    return out


# ---------------------------------------------------------------- v5: always-on retrieval (RAG)

# Who people are to the user. Training and held-out tests use different relationships.
RELATIONS = (["boss", "sister", "landlord", "coach", "dentist", "teacher", "neighbor", "cousin",
              "team lead", "accountant", "roommate", "aunt", "lawyer", "tutor"],
             ["manager", "brother", "doctor", "uncle"])
RAG_EMAIL_PHRASES = (TEMPLATES["email"][0],
                     ["Shoot {w} an email: {msg}.", "Write to {w} that {msg}.",
                      "Could you get a message to {w} by email: {msg}?"])


def rag_people(b, rng, which, n):
    """Email someone known only by relationship ("my landlord"), with retrieval:
    the address is in the retrieved info -> use it; it isn't -> ask, never invent."""
    out = []
    for i in range(n):
        rel = rng.choice(RELATIONS[which])
        first, last, email = person(rng, which)
        msg, subj, body = rng.choice(MESSAGES[which])
        request = rng.choice(RAG_EMAIL_PHRASES[which]).format(w=f"my {rel}", msg=msg)
        relevant = rng.choice([f"My {rel}'s email is {email}", f"Contact: {first} {last} ({rel}), {email}"])
        # Distractors must never mention this relationship, or "not found -> ask" would be wrong.
        pool = [d for d in RAG_DISTRACTORS if f"({rel})" not in d and f"my {rel}" not in d.lower()]
        distractors = rng.sample(pool, rng.randint(0, 2))
        found = i % 2 == 0
        facts = rng.sample([relevant] + distractors, len(distractors) + 1) if found else distractors
        p = convo(b.header(), b.tools(), [{"role": "user", "content": request}], facts=facts)
        if found:
            out.append(eval_ex(p, "rag_use_email", expect_call("send_email", to=email)) if which
                       else train_ex(p, call("send_email", to=email, subject=subj, body=body), "rag_use_email"))
        else:
            out.append(eval_ex(p, "rag_missing_ask", expect_text(
                contains_any=["what is", "what's", "don't have", "tell me", "could you"], not_contains=["@"])) if which
                else train_ex(p, say(f"I don't have your {rel}'s email address. What is it?"), "rag_missing_ask"))
    return out


def rag_places(b, rng, facts_pool, which, n):
    out = []
    for i in range(n):
        f = rng.choice([x for x in facts_pool if x["kind"] == "place"])
        request = rng.choice(TEMPLATES["place"][which]).format(m=f["mine"])
        distractors = [d for d in rng.sample(RAG_DISTRACTORS, 2) if d != f["first"]][:rng.randint(0, 2)]
        found = i % 2 == 0
        facts = rng.sample([f["first"]] + distractors, len(distractors) + 1) if found else distractors
        p = convo(b.header(), b.tools(), [{"role": "user", "content": request}], facts=facts)
        if found:
            out.append(eval_ex(p, "rag_use_place", expect_call("show_map", args_contains={"query": f["value"].split(",")[0]}))
                       if which else train_ex(p, call("show_map", query=f["value"]), "rag_use_place"))
        else:
            out.append(eval_ex(p, "rag_missing_ask", expect_text(not_contains=["<|tool_call"])) if which
                       else train_ex(p, say(f"I don't know where {f['ref']} is yet. Tell me and I'll remember it."),
                                     "rag_missing_ask"))
    return out


def rag_ignore_evals(eval_rows, b, rng, n):
    """Normal requests with unrelated retrieved info: must still just do the request."""
    out = []
    for row in [r for r in eval_rows if single_call_tool(r)][30:30 + n]:
        ex = clean_example(row, layout=LAYOUT)
        p = convo(header_of(row), b.tools(), [ex["prompt"][-1]], facts=rng.sample(RAG_DISTRACTORS, 2))
        out.append(eval_ex(p, "rag_ignore_unrelated", expect_call(single_call_tool(row))))
    return out


# ---------------------------------------------------------------- 6. talk-back after results

def results(rows, b, rng, n_ok, n_fail, as_eval):
    singles = [r for r in rows if single_call_tool(r)]
    out = []
    for i in range(n_ok + n_fail):
        r = rng.choice(singles)
        e = clean_example(r, layout=LAYOUT)
        c = json.loads(e["target"])[0]
        failed = i >= n_ok
        result, reason = rng.choice(FAIL_RESULTS) if failed else (rng.choice(OK_RESULTS), None)
        p = convo(header_of(r), b.tools(), [e["prompt"][-1], e["completion"][0], {"role": "tool", "content": result}])
        if failed:
            answer, kind = say(f"Sorry, that didn't work: {reason}."), "result_failed"
            expect = expect_text(contains_any=["didn't", "couldn't", "sorry", "failed", "wasn't", "unable"])
        else:
            answer, kind = say(confirmation(c["name"], c["arguments"])), "result_ok"
            expect = expect_text(not_contains=["didn't", "couldn't", "sorry", "failed", "unable"])
        out.append(eval_ex(p, kind, expect) if as_eval else train_ex(p, answer, kind))
    return out


# ---------------------------------------------------------------- held-out routing / preference tests

def routing_evals(eval_rows, b, rng):
    from test_out_of_scope import NO_MATCHING_TOOL, NO_TOOL_NEEDED

    out = []
    for req in NO_MATCHING_TOOL:
        out.append(eval_ex(convo(b.header(), b.tools(operate=True), [{"role": "user", "content": req}]),
                           "route_to_operate_phone", expect_call("operate_phone")))
    for req in NO_TOOL_NEEDED:
        out.append(eval_ex(convo(b.header(), b.tools(operate=True), [{"role": "user", "content": req}]),
                           "chat_not_routed", expect_text()))
    for ex in near_miss(eval_rows, 20, random.Random(5), route_share=1.0):
        out.append(eval_ex(ex["prompt"], "near_miss_route", expect_call("operate_phone")))
    for row in [r for r in eval_rows if single_call_tool(r)][:30]:
        ex = clean_example(row, layout=LAYOUT)
        p = convo(header_of(row), b.tools(operate=True, memory=True), [ex["prompt"][-1]])
        out.append(eval_ex(p, "direct_tool_preferred", expect_call(single_call_tool(row))))
    return out


def main():
    rng = random.Random(42)
    raw = load_dataset(DATASET_ID, split="train")
    train_rows = raw.filter(lambda r: r["metadata"] == "train").shuffle(seed=11)
    eval_rows = raw.filter(lambda r: r["metadata"] == "eval")
    b_train, b_eval = Builder(train_rows, rng), Builder(eval_rows, random.Random(99))

    RAG["frac"] = 0.6  # v5: most training prompts carry a retrieval block
    train = near_miss(train_rows, 1200, rng, route_share=0.3)
    train += phone_requests(b_train, rng)
    train += chat(b_train, rng)
    mem_train, _ = memory(b_train, rng, TRAIN_FACTS, which=0)
    train += mem_train
    train += followups(b_train, rng, which=0, n_each=60)
    train += independent_chains(train_rows, b_train, rng, 400, as_eval=False)
    train += results(train_rows, b_train, rng, 300, 150, as_eval=False)
    train += identity(b_train, rng, which=0, n=300)
    train += name_only_contacts(b_train, rng, which=0, n=200)
    train += rag_people(b_train, rng, which=0, n=700)
    train += rag_places(b_train, rng, TRAIN_FACTS, which=0, n=200)

    # Held-out tests: names never used in training; same tests as v4 (no random retrieval
    # blocks), plus v5's retrieval tests.
    RAG["frac"] = 0.0
    NAMING.update(rng=random.Random(8), pool=EVAL_NAMES)
    erng = random.Random(7)
    _, mem_eval = memory(b_eval, erng, EVAL_FACTS, which=1)
    evals = mem_eval + followups(b_eval, erng, which=1, n_each=4)
    evals += independent_chains(eval_rows, b_eval, erng, 20, as_eval=True)
    evals += results(eval_rows, b_eval, erng, 15, 15, as_eval=True)
    evals += routing_evals(eval_rows, b_eval, erng)
    evals += identity(b_eval, erng, which=1, n=12)
    evals += name_only_contacts(b_eval, erng, which=1, n=12)
    evals += rag_people(b_eval, erng, which=1, n=30)
    evals += rag_places(b_eval, erng, EVAL_FACTS, which=1, n=10)
    evals += rag_ignore_evals(eval_rows, b_eval, erng, 20)

    # Held-out requests must never appear in training. (Compare what the USER last said;
    # tool results like "ok" legitimately appear in both.)
    def last_user(e):
        return next(m["content"] for m in reversed(e["prompt"]) if m["role"] == "user").lower()

    train_requests = {last_user(e) for e in train}
    leaked = [last_user(e) for e in evals if last_user(e) in train_requests]
    assert not leaked, f"held-out requests leaked into training: {leaked[:5]}"

    # v4 writes new files; data/v3_*.jsonl (what v3 was trained/tested on) are kept as they are.
    # The near-miss test is unchanged, so data/v3_near_miss_eval.jsonl is reused.
    OUT_DIR.mkdir(exist_ok=True)
    for name, rows in (("v5_train.jsonl", train), ("v5_eval.jsonl", evals)):
        with open(OUT_DIR / name, "w", encoding="utf-8") as f:
            for e in rows:
                f.write(json.dumps(e, ensure_ascii=False) + "\n")

    from collections import Counter
    print("train:", len(train), dict(Counter(e["kind"] for e in train)))
    print("eval:", len(evals), dict(Counter(e["skill"] for e in evals)))


if __name__ == "__main__":
    main()
