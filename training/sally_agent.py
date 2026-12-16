"""Sally's control loop ("the harness"), driving the real A70 over USB.

This is the logic the Android app will contain, written in Python so it can be tested now:
  1. retrieve   search Sally's memory for anything related to the request (always-on RAG)
  2. think      ask Sally (the model running ON the phone, via llama-server)
  3. check      every action goes through grounding.py (no made-up tools, emails or numbers)
  4. confirm    irreversible actions need a "yes" first (risk tiers, as in the Codex harness)
  5. act        VISIBLY on the phone: screen woken first, real app screens, real taps
  6. continue   action results go back to Sally (memory lookups chain; failures are explained)
  7. talk back  printed here + shown as a "Sally" notification on the phone

Safety in this prototype: it never sends anything by itself. Emails open in Gmail filled in,
for you to tap Send; contacts and events open filled in, for you to tap Save.

Start Sally on the phone first (see README), forward the port, then:
python sally_agent.py --model outputs/lfm25-mobile-actions-v5/merged          type requests
python sally_agent.py --model outputs/lfm25-mobile-actions-v5/merged --demo   scripted demo
"""

import argparse
import json
import re
import shlex
import subprocess
import sys
import time
import urllib.parse
import urllib.request
from datetime import datetime, timedelta
from pathlib import Path

from transformers import AutoTokenizer

from build_v3_data import confirmation
from common import MEMORY_TOOLS, OPERATE_PHONE, add_name, add_tools_to_system, parse_tool_calls
from grounding import check_call
from test_out_of_scope import all_seven_tools

sys.stdout.reconfigure(encoding="utf-8")

HERE = Path(__file__).parent
ADB = str(HERE / "tools" / "platform-tools" / "adb.exe")
MEMORY_FILE = HERE / "data" / "sally_memory.json"

# Risk tiers. Irreversible actions need a yes first.
RISK = {"show_map": "read", "open_wifi_settings": "read", "recall": "read",
        "turn_on_flashlight": "reversible", "turn_off_flashlight": "reversible",
        "create_calendar_event": "reversible", "create_contact": "reversible",
        "remember": "reversible", "forget": "reversible", "operate_phone": "reversible",
        "send_email": "irreversible"}
STOPWORDS = set("the a an my me to of and is are on in at for what whats what's that this it please can you with "
                "your i i'm im be will from about tell show find".split())
# Generic words that say WHAT to do, not WHO/WHAT it's about. Matching on them made the
# search return "my boss's email" for "email my manager" (found in real use).
GENERIC = set("email emails mail message messages send shoot write note number phone call text address "
              "contact contacts map meeting moved today tomorrow late".split())

DEMO = [
    "Turn on the flashlight.",
    "Turn it off.",
    "Show me the Gateway of India on the map.",
    "Remember that my boss's email is raj.mehta@corpmail.com.",
    "Email my boss that I'll be late today.",
    "Shoot my manager an email: the meeting is moved to 4 PM.",
    "Add a contact named Priya Sharma.",
    "Create an event called Gym tomorrow at 6 PM.",
    "Turn on Bluetooth.",
    "What's your name?",
]


# ---------------------------------------------------------------- the phone

def adb(*args, timeout=30):
    """Run a shell command on the phone. Each argument is quoted, so spaces are safe."""
    cmd = " ".join(shlex.quote(str(a)) for a in args)
    r = subprocess.run([ADB, "shell", cmd], capture_output=True, text=True, encoding="utf-8",
                       errors="replace", timeout=timeout)
    return (r.stdout + r.stderr).strip()


def wake():
    """Visible-only rule: the screen must be on and unlocked before Sally acts."""
    adb("input", "keyevent", "KEYCODE_WAKEUP")
    adb("wm", "dismiss-keyguard")


def notify(text):
    adb("cmd", "notification", "post", "-S", "bigtext", "-t", "Sally", "sally", text)


def screen_elements():
    """What's on screen (Android's accessibility tree): [(text, description, (x, y) center)]."""
    adb("uiautomator", "dump", "/sdcard/sally_ui.xml")
    xml = adb("cat", "/sdcard/sally_ui.xml")
    out = []
    for node in re.findall(r"<node [^>]*>", xml):
        text = re.search(r' text="([^"]*)"', node)
        desc = re.search(r'content-desc="([^"]*)"', node)
        b = re.search(r'bounds="\[(\d+),(\d+)\]\[(\d+),(\d+)\]"', node)
        if b:
            x1, y1, x2, y2 = map(int, b.groups())
            out.append((text.group(1) if text else "", desc.group(1) if desc else "", ((x1 + x2) // 2, (y1 + y2) // 2)))
    return out


def flashlight(on):
    """No shell command exists for the torch on Android 11, so do it like a person:
    open Quick Settings, find the Flashlight button on screen, tap it."""
    adb("cmd", "statusbar", "expand-settings")
    time.sleep(1.2)
    tile = next((e for e in screen_elements() if e[1].startswith("Flashlight,") and e[1].endswith("Button")), None)
    if not tile:
        adb("cmd", "statusbar", "collapse")
        return "error: couldn't find the Flashlight button on screen"
    is_on = ",On." in tile[1]
    if is_on != on:
        adb("input", "tap", *tile[2])
        time.sleep(0.8)
    adb("cmd", "statusbar", "collapse")
    return "done" if is_on != on else f"done (it was already {'on' if on else 'off'})"


def start(*intent_args):
    out = adb("am", "start", *intent_args)
    return "error: no app can do that" if "Error" in out or "unable" in out.lower() else "done"


# ---------------------------------------------------------------- memory (prototype: a JSON file on the PC)

def load_memory():
    return json.loads(MEMORY_FILE.read_text(encoding="utf-8")) if MEMORY_FILE.exists() else []


def save_memory(facts):
    MEMORY_FILE.parent.mkdir(exist_ok=True)
    MEMORY_FILE.write_text(json.dumps(facts, indent=1, ensure_ascii=False), encoding="utf-8")


def words(text):
    """Meaningful words, with possessives removed ("boss's" -> "boss")."""
    found = {re.sub(r"'s?$", "", w) for w in re.findall(r"[a-z0-9']+", text.lower())}
    return {w for w in found if len(w) > 2 and w not in STOPWORDS}


def search_memory(query, k=3):
    """Keyword search. A fact is only returned if it shares a meaningful word with the
    request (a person, place or thing), not just an action word like "email"."""
    q = words(query) - GENERIC
    scored = sorted(((len(q & (words(f) - GENERIC)), f) for f in load_memory()), reverse=True)
    return [f for score, f in scored[:k] if score > 0]


RELATIONS = set("boss manager sister brother mom mother dad father landlord coach dentist doctor teacher neighbor "
                "cousin uncle aunt friend wife husband partner roommate tutor lawyer accountant lead".split())


def person_mismatch(request, address, sources):
    """The 'whose address is this?' check. If the request names one person ("my manager") but
    the address only appears in text about a different person ("my boss's email is …"), block it.
    Found in real use: v4 reused the boss's address for "email my manager"."""
    asked = words(request) & RELATIONS
    if not asked or address.lower() in request.lower():
        return None
    for text in sources:
        if address.lower() in text.lower():
            owner = words(text) & RELATIONS
            if owner and not owner & asked:
                return f"{address} belongs to your {'/'.join(sorted(owner))}, but you asked about your {'/'.join(sorted(asked))}"
    return None


def required_args(tools, name):
    tool = next((t for t in tools if t["function"]["name"] == name), None)
    return set(tool["function"]["parameters"].get("required", [])) if tool else set()


# What the harness actually did, said honestly (the training confirmations assume the
# action completed; here some only open a filled-in screen for the user to finish).
OPENED = {"send_email": "I've opened an email to {to}. Check it and tap Send.",
          "create_contact": "I've opened a new contact for {first_name} {last_name}. Check it and tap Save.",
          "create_calendar_event": "I've opened a new event \"{title}\". Check it and tap Save."}


# ---------------------------------------------------------------- doing actions

def execute(name, args):
    if name == "show_map":
        return start("-a", "android.intent.action.VIEW", "-d", "geo:0,0?q=" + urllib.parse.quote(args.get("query", "")))
    if name == "open_wifi_settings":
        return start("-a", "android.settings.WIFI_SETTINGS")
    if name in ("turn_on_flashlight", "turn_off_flashlight"):
        return flashlight(name == "turn_on_flashlight")
    if name == "create_calendar_event":
        when = datetime.fromisoformat(args["datetime"]) if args.get("datetime") else datetime.now()
        begin = int(when.timestamp() * 1000)
        return start("-a", "android.intent.action.INSERT", "-t", "vnd.android.cursor.dir/event",
                     "--es", "title", args.get("title", ""), "--el", "beginTime", begin,
                     "--el", "endTime", begin + 3600 * 1000)
    if name == "create_contact":
        extras = ["--es", "name", f"{args.get('first_name', '')} {args.get('last_name', '')}".strip()]
        if args.get("phone_number"):
            extras += ["--es", "phone", args["phone_number"]]
        if args.get("email"):
            extras += ["--es", "email", args["email"]]
        return start("-a", "android.intent.action.INSERT", "-t", "vnd.android.cursor.dir/contact", *extras)
    if name == "send_email":
        q = urllib.parse.urlencode({"subject": args.get("subject", ""), "body": args.get("body", "")},
                                   quote_via=urllib.parse.quote)
        return start("-a", "android.intent.action.SENDTO", "-d", f"mailto:{args.get('to', '')}?{q}")
    if name == "remember":
        facts = load_memory()
        facts.append(args["fact"])
        save_memory(facts)
        return "done"
    if name == "recall":
        found = search_memory(args.get("query", ""))
        return "\n".join(found) if found else "No saved facts found."
    if name == "forget":
        q = words(args.get("query", ""))
        facts = load_memory()
        kept = [f for f in facts if not (q & words(f))]
        save_memory(kept)
        return f"done (deleted {len(facts) - len(kept)})"
    if name == "operate_phone":
        return "error: screen navigation isn't built yet"
    return f"error: unknown action {name}"


# ---------------------------------------------------------------- the loop

class Sally:
    def __init__(self, model, server, name="Sally", confirm=True):
        self.tok = AutoTokenizer.from_pretrained(model)
        self.server = server.rstrip("/") + "/completion"
        self.name, self.confirm = name, confirm
        self.tools = all_seven_tools() + [OPERATE_PHONE] + MEMORY_TOOLS  # fixed order: keeps the cache warm
        self.tool_names = {t["function"]["name"] for t in self.tools}
        self.history = []

    def header(self):
        now = datetime.now().replace(microsecond=0)
        return (f"Current date and time given in YYYY-MM-DDTHH:MM:SS format: {now.isoformat()}\n"
                f"Day of week is {now.strftime('%A')}\n"
                "You are a model that can do function calling with the following functions\n")

    def generate(self, facts):
        msgs = add_name(add_tools_to_system([{"role": "system", "content": self.header()}] + self.history[-8:],
                                            self.tools, "cached", facts), self.name)
        prompt = self.tok.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False)[len(self.tok.bos_token):]
        body = json.dumps({"prompt": prompt, "n_predict": 120, "temperature": 0, "cache_prompt": True,
                           "return_tokens": True}).encode()
        req = urllib.request.Request(self.server, body, {"Content-Type": "application/json"})
        with urllib.request.urlopen(req) as resp:
            r = json.load(resp)
        return self.tok.decode(r["tokens"]).split("<|im_end|>")[0].strip()

    def handle(self, request):
        start_t = time.time()
        self.history.append({"role": "user", "content": request})
        facts = search_memory(request)                      # 1. always-on retrieval
        for _ in range(4):                                  # at most 4 model passes per request
            out = self.generate(facts)                      # 2. think
            calls = parse_tool_calls(out)
            if not calls:
                self.history.append({"role": "assistant", "content": out})
                return self.reply(out, start_t)
            self.history.append({"role": "assistant", "content": out})
            needs_model_again = False
            for c in calls:
                sources = [m["content"] for m in self.history if m["role"] in ("user", "tool")] + facts
                ok, problems = check_call(c, self.tool_names, sources)   # 3. grounding check
                for addr in re.findall(r"[\w.+-]+@[\w-]+\.[\w.-]+", " ".join(map(str, c["arguments"].values()))):
                    mismatch = person_mismatch(request, addr, sources)
                    if mismatch:
                        ok, problems = False, problems + [f"to: {mismatch}"]
                args_txt = ", ".join(f"{k}={v!r}" for k, v in c["arguments"].items())
                print(f"   Sally wants: {c['name']}({args_txt})")
                if not ok:
                    # Repair: if only OPTIONAL details were invented (e.g. a contact's phone
                    # number), drop them and continue with what the user actually said.
                    bad_args = {pr.split(":")[0] for pr in problems}
                    if "unknown tool" not in " ".join(problems) and not bad_args & required_args(self.tools, c["name"]):
                        for a in bad_args:
                            c["arguments"].pop(a, None)
                        print(f"   dropped invented optional details: {', '.join(sorted(bad_args))}")
                        ok = True
                if not ok:
                    print(f"   BLOCKED by grounding check: {'; '.join(problems)}")
                    result, needs_model_again = "error: blocked by the safety check: " + "; ".join(problems), True
                elif RISK.get(c["name"]) == "irreversible" and not self.ask_yes(c):   # 4. confirm
                    result, needs_model_again = "error: the user said no", True
                else:
                    wake()                                  # 5. act, visibly
                    result = execute(c["name"], c["arguments"])
                    if c["name"] == "recall" or result.startswith("error"):
                        needs_model_again = True
                print(f"   result: {result}")
                self.history.append({"role": "tool", "content": result})
            if not needs_model_again:                       # 7. talk back from templates (fast)
                text = " ".join(OPENED[c["name"]].format(**{"to": "", "first_name": "", "last_name": "", "title": "",
                                                            **c["arguments"]}).replace("  ", " ")
                                if c["name"] in OPENED else confirmation(c["name"], c["arguments"]) for c in calls)
                self.history.append({"role": "assistant", "content": text})
                return self.reply(text, start_t)
        return self.reply("Sorry, I got stuck on that one.", start_t)

    def ask_yes(self, call):
        desc = ", ".join(f"{k}={v!r}" for k, v in call["arguments"].items())
        if not self.confirm:
            print(f"   [confirm] {call['name']}({desc}) -> auto-yes (demo); it still only opens a draft")
            return True
        return input(f"   Sally: Should I {call['name'].replace('_', ' ')} ({desc})? [yes/no] ").strip().lower().startswith("y")

    def reply(self, text, start_t):
        notify(text)
        print(f"Sally ({time.time() - start_t:.1f}s): {text}\n")
        return text


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", required=True, help="Model folder (its chat template is used)")
    p.add_argument("--server", default="http://127.0.0.1:8081")
    p.add_argument("--name", default="Sally")
    p.add_argument("--demo", action="store_true", help="Run the scripted demo (auto-confirms, drafts only)")
    p.add_argument("--fresh-memory", action="store_true", help="Start with an empty memory file")
    args = p.parse_args()

    if args.fresh_memory:
        save_memory([])
    sally = Sally(args.model, args.server, args.name, confirm=not args.demo)
    requests = DEMO if args.demo else iter(lambda: input("You: "), "quit")
    for request in requests:
        if args.demo:
            print(f"You: {request}")
        sally.handle(request)
        if args.demo:
            time.sleep(2.5)  # time to see the phone screen
    adb("input", "keyevent", "KEYCODE_HOME")


if __name__ == "__main__":
    main()
