"""Sally's screen-navigation prompt format (v6). The phone app must build EXACTLY this.

One model call per step. The app sends:
  system: name line + the 7 nav tools + date/time   (same text every step except the clock)
  user:   the goal, the steps done so far, the app's package, and the numbered element list
and Sally answers with ONE call, e.g.  <|tool_call_start|>[tap(element='12')]<|tool_call_end|>

The tool list and prompt text are copied from android/scripts/nav_prototype.py (ask(), NAV_TOOLS).
The element list follows nav_prototype.screen()/describe(), written down precisely in
screen_elements() below, because the app ports it to Kotlin. See README "Sally v6".
"""

import json
import re
from datetime import datetime

from common import render_tool_calls


def _tool(tool_name, description, **params):
    # Same helper as nav_prototype.tool(): every parameter is a required string.
    return {"type": "function", "function": {"name": tool_name, "description": description, "parameters": {
        "type": "object", "properties": {p: {"type": "string", "description": d} for p, d in params.items()},
        "required": list(params)}}}


NAV_TOOLS = [
    _tool("tap", "Tap an element on the screen.", element="The element's number from the screen list."),
    _tool("type_text", "Type text into a text field.", element="The text field's number.", text="What to type."),
    _tool("scroll", "Scroll the screen to see more.", direction="down or up"),
    _tool("go_back", "Go back to the previous screen."),
    _tool("open_app", "Open an app by its name.", name="The app's name, e.g. Settings, Clock, Chrome."),
    _tool("finish", "The task is done.", summary="What was done, in a short sentence."),
    _tool("give_up", "The task can't be done from here.", reason="Why, in a short sentence."),
]
MAX_ELEMENTS = 45


def nav_system(name, now):
    """System message. Everything before the date line is identical on every step (cached on the phone)."""
    return (f"Your name is {name}. You are a voice assistant on the user's phone.\n"
            "You are a model that can do function calling with the following functions\n"
            "List of tools: [" + ", ".join(json.dumps(t, ensure_ascii=False) for t in NAV_TOOLS) + "]\n"
            f"Current date and time given in YYYY-MM-DDTHH:MM:SS format: {now.isoformat()}\n"
            f"Day of week is {now.strftime('%A')}")


def describe(elements):
    return "\n".join(f'[{i}] {e["kind"]} "{e["label"]}"{e["state"]}' for i, e in enumerate(elements, 1))


def nav_user(goal, steps, package, elements):
    return (f"Operate the phone's screen to do this task: {goal}\n"
            f"Steps done so far: {'; '.join(steps) if steps else 'none'}\n"
            f"App on screen: {package}\nScreen:\n{describe(elements)}\n"
            "Choose the next single step.")


def nav_messages(name, now, goal, steps, package, elements):
    return [{"role": "system", "content": nav_system(name, now)},
            {"role": "user", "content": nav_user(goal, steps, package, elements)}]


def nav_call(tool, args):
    return render_tool_calls([{"name": tool, "arguments": args}])


# What the app writes into "Steps done so far" after each action (nav_prototype.act()).
def step_text(name, args, label=None):
    if name == "tap":
        return f'tapped "{label}"'
    if name == "type_text":
        return f'typed "{args["text"]}"'
    if name == "scroll":
        return f"scrolled {'up' if args['direction'] == 'up' else 'down'}"
    if name == "go_back":
        return "went back"
    if name == "open_app":
        return f"opened {args['name']}"
    raise ValueError(name)


def clean(s):
    """Labels: all whitespace (including line breaks) squashed to single spaces."""
    return " ".join((s or "").split())


def visible_tree(nodes, root=0):
    """Pre-order walk (= uiautomator dump order) over visible nodes. Each node is visited once,
    even if the recorded tree lists it under two parents or loops back. Returns (order, children)."""
    order, kids_of, seen, stack = [], {}, set(), [(root, None)]
    while stack:
        i, parent = stack.pop()
        if i in seen:
            continue
        seen.add(i)
        order.append(i)
        if parent is not None:
            kids_of.setdefault(parent, []).append(i)
        kids = [c for c in nodes[i]["children"] if 0 <= c < len(nodes) and nodes[c]["visible"] and c not in seen]
        stack.extend((c, i) for c in reversed(kids))
    return order, kids_of


def screen_elements(nodes, root=0):
    """The numbered element list, from ONE window's accessibility tree (the active window).

    nodes: list of dicts with text, desc, hint, cls, clickable, checkable, checked, editable,
    visible, bounds (l, t, r, b) and children (indexes). Rules (= nav_prototype.screen()):
      - walk the tree depth-first in child order, skipping invisible nodes and everything under them
      - skip nodes smaller than 5 px in either direction
      - own label = text, else content description (an empty text field shows its hint as text)
      - tappable = clickable or checkable; a tappable node without its own label is named after
        the labels inside it, joined with " / " (first 60 characters)
      - keep a node if it has a label AND (it's tappable OR its class is TextView)
      - kind: checkable -> switch, editable or EditText class -> text field, tappable -> button, else text
      - switches get " (on)" / " (off)"
      - labels cut to 60 characters; drop repeats of the same (label, kind); keep the first 45
    Returns the elements, each with its node index and bounds (for mapping actions).
    """
    order, kids_of = visible_tree(nodes, root)

    def subtree(i):
        out, st = [], [i]
        while st:
            j = st.pop()
            out.append(j)
            st.extend(reversed(kids_of.get(j, [])))
        return out

    def own_text(n):
        text = n["text"] or (n["hint"] if n["editable"] or "EditText" in n["cls"] else "")
        return clean(text or n["desc"])

    elements = []
    for i in order:
        n = nodes[i]
        l, t, r, b = n["bounds"]
        if r - l < 5 or b - t < 5:
            continue
        own = own_text(n)
        tappable = n["clickable"] or n["checkable"]
        cls = n["cls"].split(".")[-1]
        if tappable and not own:
            own = " / ".join(x for x in (own_text(nodes[j]) for j in subtree(i)) if x)[:60]
        if not own or (not tappable and cls != "TextView"):
            continue
        kind = ("switch" if n["checkable"] else "text field" if n["editable"] or "EditText" in cls
                else "button" if tappable else "text")
        state = (" (on)" if n["checked"] else " (off)") if n["checkable"] else ""
        elements.append({"label": own[:60], "kind": kind, "state": state, "node": i, "bounds": [l, t, r, b]})
    seen, unique = set(), []
    for e in elements:
        key = (e["label"], e["kind"])
        if key not in seen:
            seen.add(key)
            unique.append(e)
    return unique[:MAX_ELEMENTS]


VERBS = {  # imperative -> past tense, for finish() summaries made from the task
    "open": "Opened", "search": "Searched", "add": "Added", "turn": "Turned", "check": "Checked", "view": "Viewed",
    "go": "Went", "find": "Found", "set": "Set", "create": "Created", "delete": "Deleted", "show": "Showed",
    "play": "Played", "share": "Shared", "send": "Sent", "select": "Selected", "change": "Changed",
    "enable": "Enabled", "disable": "Disabled", "book": "Booked", "buy": "Bought", "save": "Saved",
    "remove": "Removed", "mark": "Marked", "install": "Installed", "download": "Downloaded", "look": "Looked",
    "browse": "Browsed", "compare": "Compared", "follow": "Followed", "like": "Liked", "subscribe": "Subscribed",
    "rename": "Renamed", "edit": "Edited", "update": "Updated", "sort": "Sorted", "filter": "Filtered",
    "apply": "Applied", "read": "Read", "watch": "Watched", "listen": "Listened", "start": "Started",
    "stop": "Stopped", "record": "Recorded", "take": "Took", "write": "Wrote", "get": "Got", "make": "Made",
    "put": "Put", "use": "Used", "explore": "Explored", "navigate": "Navigated", "click": "Clicked",
    "tap": "Tapped", "visit": "Visited", "access": "Accessed", "reply": "Replied", "post": "Posted",
    "upload": "Uploaded", "join": "Joined", "leave": "Left", "pause": "Paused", "clear": "Cleared",
    "close": "Closed", "move": "Moved", "copy": "Copied", "pick": "Picked", "choose": "Chose",
    "order": "Ordered", "schedule": "Scheduled", "cancel": "Cancelled", "block": "Blocked", "unblock": "Unblocked",
    "archive": "Archived", "pin": "Pinned", "unpin": "Unpinned", "favorite": "Favorited", "bookmark": "Bookmarked",
    "rate": "Rated", "review": "Reviewed", "see": "Saw", "display": "Displayed", "log": "Logged",
    "sign": "Signed", "translate": "Translated", "convert": "Converted", "calculate": "Calculated",
    "increase": "Increased", "decrease": "Decreased", "reduce": "Reduced", "lower": "Lowered", "raise": "Raised",
    "switch": "Switched", "activate": "Activated", "deactivate": "Deactivated", "allow": "Allowed", "deny": "Denied",
    "reset": "Reset", "restore": "Restored", "refresh": "Refreshed", "sync": "Synced", "invite": "Invited",
    "call": "Called", "message": "Messaged", "text": "Texted", "email": "Emailed", "print": "Printed",
}
_LEADS = ("i want to ", "i would like to ", "i'd like to ", "i need to ", "please ", "can you ", "could you ",
          "help me ", "i wish to ", "i want you to ", "let's ", "lets ", "kindly ")


def summary_from_goal(goal):
    """Short past-tense summary for finish(), made mechanically from the task:
    'Open the Papa John's app and search for Chicken BBQ Pizza to see details' ->
    'Opened the Papa John's app and searched for Chicken BBQ Pizza to see details.'
    Only when the task starts with a plain action verb; otherwise just 'Done.' (never a strange claim)."""
    first = re.split(r"(?<=[.!?])\s", clean(goal).strip())[0].strip(" .!?")
    low = first.lower()
    for lead in _LEADS:
        if low.startswith(lead):
            first = first[len(lead):]
            low = first.lower()
    clauses = [c.strip() for c in re.split(r"\s*,\s*|\s+and\s+|\s+then\s+", first) if c.strip()]
    done = []
    for c in clauses[:2]:
        words = c.split()
        verb = VERBS.get(words[0].lower())
        if not verb:
            break
        done.append(" ".join([verb if not done else verb.lower()] + words[1:]))
    if not done:
        return "Done."
    words = " and ".join(done).split()[:12]
    while len(words) > 2 and words[-1].lower() in ("to", "for", "the", "a", "an", "and", "of", "in", "on", "with", "my", "from", "at", "by"):
        words.pop()
    return " ".join(words).rstrip(" ,.;:") + "."


def random_now(rng):
    return (datetime(2025, 1, 1) + (datetime(2026, 12, 31) - datetime(2025, 1, 1)) * rng.random()).replace(microsecond=0)
