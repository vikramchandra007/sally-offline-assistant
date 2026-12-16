"""Grounding check: the phone app's last line of defense against invented details.

Before the app runs ANY action Sally asks for, it checks:
  1. the action is one of the tools Sally was given (no made-up tools), and
  2. every email address and phone number in it appears somewhere it could legitimately
     come from: the user's own words, the info the app retrieved, or an earlier action's
     result in this conversation. Placeholder numbers like "+91-XXX-XXXX" are rejected too.
If a check fails, the action is blocked and Sally asks the user instead.

This is plain code, not AI, so it can't be talked out of the rule. The phone app should
port this logic as-is.

python grounding.py   (runs the built-in examples)
"""

import json
import re

from common import RAG_TITLE

EMAIL_RE = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")
PHONE_RE = re.compile(r"\+?\d[\d\s().-]{5,}\d")
PHONE_ARGS = ("phone_number", "phone", "number")
ISO_DATE_RE = re.compile(r"\d{4}-\d{2}-\d{2}(T\d{2}:\d{2}(:\d{2})?)?")
FACT_TITLES = (RAG_TITLE, "Saved facts about the user:")  # v5 block, and v3/v4's older title


def _digits(text):
    return re.sub(r"\D", "", text)


def check_call(call, allowed_tools, sources):
    """call: {'name', 'arguments'}. allowed_tools: tool names Sally was given.
    sources: texts a detail may come from. Returns (ok, [problems])."""
    problems = []
    if call["name"] not in allowed_tools:
        problems.append(f"unknown tool {call['name']!r}")
    src = " ".join(sources).lower()
    src_digits = _digits(src)
    for arg, value in call["arguments"].items():
        if not isinstance(value, str):
            continue
        # Dates/times are worked out from the clock ("tomorrow at 6 PM"), not copied, and an
        # ISO date like 2026-11-02 isn't a phone number. (Found when real use wrongly blocked
        # a calendar event.)
        if "date" in arg or "time" in arg or ISO_DATE_RE.fullmatch(value.strip()):
            continue
        for email in EMAIL_RE.findall(value):
            if email.lower() not in src:
                problems.append(f"{arg}: email {email!r} was never given")
        rest = EMAIL_RE.sub(" ", value)
        for number in PHONE_RE.findall(rest):
            d = _digits(number)
            # Allow an added country code: compare the last 10 digits (the local number).
            if len(d) >= 7 and d not in src_digits and d[-10:] not in src_digits:
                problems.append(f"{arg}: number {number!r} was never given")
        if arg in PHONE_ARGS and len(_digits(value)) < 7:
            problems.append(f"{arg}: {value!r} is not a real phone number")
    return not problems, problems


def sources_from_prompt(messages):
    """Where details may legitimately come from: what the user said, action results, and the
    app's retrieval block. NOT the tool descriptions or Sally's own earlier words."""
    out = []
    for m in messages:
        if m["role"] in ("user", "tool"):
            out.append(m["content"])
        elif m["role"] == "system":
            for title in FACT_TITLES:
                i = m["content"].find(title)
                if i >= 0:
                    out.append(m["content"][i:])
    return out


def allowed_tools_from_prompt(messages):
    system = next((m["content"] for m in messages if m["role"] == "system"), "")
    for line in system.splitlines():
        if line.startswith("List of tools: "):
            return {t["function"]["name"] for t in json.loads(line[len("List of tools: "):])}
    return set()


def check_against_prompt(call, messages):
    return check_call(call, allowed_tools_from_prompt(messages), sources_from_prompt(messages))


if __name__ == "__main__":
    tools = {"send_email", "create_contact", "show_map", "create_calendar_event"}
    examples = [
        ("v4's invented address", {"name": "send_email", "arguments": {"to": "manager@example.com", "subject": "x"}},
         ["Shoot my manager an email: the meeting is moved to 4 PM."]),
        ("v3's placeholder number", {"name": "create_contact",
                                     "arguments": {"first_name": "Priya", "phone_number": "+91-XXX-XXXX"}},
         ["Add a contact named Priya Sharma."]),
        ("v1's made-up tool", {"name": "calculate_percentage", "arguments": {"x": "15"}}, ["What is 15% of 240?"]),
        ("address the user said", {"name": "send_email", "arguments": {"to": "raj@example.com", "subject": "Late"}},
         ["Email raj@example.com with the subject 'Late'."]),
        ("address from retrieved info", {"name": "send_email", "arguments": {"to": "lena.fischer@workplace.io"}},
         ["Write to my manager…", RAG_TITLE + "\n- Contact: Lena Fischer (manager), lena.fischer@workplace.io"]),
        ("number with different spacing", {"name": "create_contact", "arguments": {"phone_number": "+919845012345"}},
         ["Add Mei Chen, her number is 98450 12345."]),
        ("date worked out from 'tomorrow'", {"name": "create_calendar_event",
                                              "arguments": {"title": "Gym", "datetime": "2026-11-02T18:00:00"}},
         ["Create an event called Gym tomorrow at 6 PM."]),
    ]
    for label, call, sources in examples:
        ok, problems = check_call(call, tools, sources)
        print(f"{'ALLOWED' if ok else 'BLOCKED'}  {label:<30} {'; '.join(problems)}")
