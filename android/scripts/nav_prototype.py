"""Prototype of Sally's screen navigation, run from the PC against the REAL phone screen and
the brain running inside the Sally app (adb forward tcp:8081 tcp:8080).

Loop: read the screen (accessibility tree) -> numbered element list -> Sally picks ONE
action (tap / type_text / scroll / go_back / open_app / finish / give_up) -> do it -> repeat.

python scripts/nav_prototype.py "Turn off Bluetooth"
"""

import json
import re
import subprocess
import sys
import time
import os
from pathlib import Path
import urllib.request
import xml.etree.ElementTree as ET
from datetime import datetime

REPO = Path(__file__).resolve().parents[2]  # repo root (android/scripts -> ../..)
ADB = os.environ.get("ADB") or str(REPO / "training" / "tools" / "platform-tools" / "adb.exe")
SERVER = "http://127.0.0.1:8081/completion"
MAX_STEPS = 8


def adb(*args):
    return subprocess.run([ADB, "shell", *args], capture_output=True, text=True, encoding="utf-8", errors="replace").stdout


def tool(tool_name, description, **params):
    return {"type": "function", "function": {"name": tool_name, "description": description, "parameters": {
        "type": "object", "properties": {p: {"type": "string", "description": d} for p, d in params.items()},
        "required": list(params)}}}


NAV_TOOLS = [
    tool("tap", "Tap an element on the screen.", element="The element's number from the screen list."),
    tool("type_text", "Type text into a text field.", element="The text field's number.", text="What to type."),
    tool("scroll", "Scroll the screen to see more.", direction="down or up"),
    tool("go_back", "Go back to the previous screen."),
    tool("open_app", "Open an app by its name.", name="The app's name, e.g. Settings, Clock, Chrome."),
    tool("finish", "The task is done.", summary="What was done, in a short sentence."),
    tool("give_up", "The task can't be done from here.", reason="Why, in a short sentence."),
]


def screen():
    """The accessibility tree as a numbered list of things you can see or tap."""
    adb("uiautomator", "dump", "/sdcard/nav.xml")
    root = ET.fromstring(adb("cat", "/sdcard/nav.xml"))
    elements, package = [], ""
    for node in root.iter("node"):
        package = package or node.get("package", "")
        b = re.findall(r"\d+", node.get("bounds", ""))
        if len(b) != 4:
            continue
        x1, y1, x2, y2 = map(int, b)
        if x2 - x1 < 5 or y2 - y1 < 5:
            continue
        own = (node.get("text") or node.get("content-desc") or "").strip()
        clickable = node.get("clickable") == "true" or node.get("checkable") == "true"
        cls = node.get("class", "").split(".")[-1]
        if clickable and not own:  # a tappable row: name it after the text inside it
            own = " / ".join(t for t in ((n.get("text") or n.get("content-desc") or "").strip() for n in node.iter("node")) if t)[:60]
        if not own or (not clickable and cls not in ("TextView",)):
            continue
        kind = ("switch" if node.get("checkable") == "true" else "text field" if "EditText" in cls
                else "button" if clickable else "text")
        state = (" (on)" if node.get("checked") == "true" else " (off)") if node.get("checkable") == "true" else ""
        elements.append({"label": own[:60], "kind": kind, "state": state, "center": ((x1 + x2) // 2, (y1 + y2) // 2)})
    # drop exact duplicates (a row and its own label)
    seen, unique = set(), []
    for e in elements:
        key = (e["label"], e["kind"])
        if key not in seen:
            seen.add(key)
            unique.append(e)
    return package, unique[:45]


def describe(elements):
    return "\n".join(f'[{i}] {e["kind"]} "{e["label"]}"{e["state"]}' for i, e in enumerate(elements, 1))


def ask(goal, package, elements, steps):
    now = datetime.now().replace(microsecond=0)
    system = ("Your name is Sally. You are a voice assistant on the user's phone.\n"
              "You are a model that can do function calling with the following functions\n"
              "List of tools: [" + ", ".join(json.dumps(t, ensure_ascii=False) for t in NAV_TOOLS) + "]\n"
              f"Current date and time given in YYYY-MM-DDTHH:MM:SS format: {now.isoformat()}\n"
              f"Day of week is {now.strftime('%A')}")
    user = (f"Operate the phone's screen to do this task: {goal}\n"
            f"Steps done so far: {'; '.join(steps) if steps else 'none'}\n"
            f"App on screen: {package}\nScreen:\n{describe(elements)}\n"
            "Choose the next single step.")
    prompt = f"<|im_start|>system\n{system}<|im_end|>\n<|im_start|>user\n{user}<|im_end|>\n<|im_start|>assistant\n"
    body = json.dumps({"prompt": prompt, "n_predict": 60, "temperature": 0, "cache_prompt": True,
                       "return_tokens": True}).encode()
    r = json.load(urllib.request.urlopen(urllib.request.Request(SERVER, body, {"Content-Type": "application/json"})))
    m = re.search(r"\[?\s*(\w+)\((.*?)\)\s*\]?", r["content"], re.S)
    if 10 not in r.get("tokens", []) or not m:
        return None, {}, r["content"], r["timings"]
    args = dict(re.findall(r"(\w+)=['\"](.*?)['\"]", m.group(2)))
    return m.group(1), args, r["content"], r["timings"]


def act(name, args, elements):
    def el():
        i = int(re.sub(r"\D", "", args.get("element", "0")) or 0)
        return elements[i - 1] if 1 <= i <= len(elements) else None
    if name == "tap":
        e = el()
        if not e:
            return "error: no such element"
        adb("input", "tap", *map(str, e["center"]))
        return f'tapped "{e["label"]}"'
    if name == "type_text":
        e = el()
        if e:
            adb("input", "tap", *map(str, e["center"]))
        adb("input", "text", args.get("text", "").replace(" ", "%s"))
        return f'typed "{args.get("text", "")}"'
    if name == "scroll":
        up = "up" in args.get("direction", "").lower()
        adb("input", "swipe", "540", "700" if up else "1700", "540", "1700" if up else "700", "300")
        return f"scrolled {'up' if up else 'down'}"
    if name == "go_back":
        adb("input", "keyevent", "KEYCODE_BACK")
        return "went back"
    if name == "open_app":
        out = adb("monkey", "-p", APPS.get(args.get("name", "").lower(), args.get("name", "")), "-c",
                  "android.intent.category.LAUNCHER", "1")
        return f'opened {args.get("name")}' if "Events injected" in out else f'error: no app called {args.get("name")}'
    return f"error: unknown action {name}"


APPS = {"settings": "com.android.settings", "clock": "com.sec.android.app.clockpackage", "chrome": "com.android.chrome",
        "maps": "com.google.android.apps.maps", "camera": "com.sec.android.app.camera", "contacts": "com.samsung.android.app.contacts",
        "calendar": "com.samsung.android.calendar", "gmail": "com.google.android.gm", "youtube": "com.google.android.youtube"}


def run(goal):
    print(f"\n=== TASK: {goal}")
    steps, last_screen = [], None
    for n in range(1, MAX_STEPS + 1):
        package, elements = screen()
        sig = describe(elements)
        if last_screen is not None and sig == last_screen and steps:
            steps[-1] += " (nothing changed)"
        last_screen = sig
        t0 = time.time()
        name, args, raw, timing = ask(goal, package, elements, steps)
        print(f"  step {n}: {len(elements)} elements on {package} | model {time.time() - t0:.1f}s "
              f"(read {timing.get('prompt_n')} tokens) -> {name}{args if name else ' TEXT: ' + raw[:80]!r}")
        if name in ("finish", "give_up") or name is None:
            return name, args
        result = act(name, args, elements)
        print(f"          {result}")
        steps.append(result)
        time.sleep(1.5)
    return "too many steps", {}


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    for goal in sys.argv[1:]:
        adb("input", "keyevent", "KEYCODE_HOME")
        time.sleep(1)
        print("RESULT:", run(goal))
