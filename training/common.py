"""Shared helpers: load google/mobile-actions, clean it, and parse model tool calls.

The dataset is stored in Arrow, which forces every row to share one schema. So each
tool lists *every* possible parameter (unused ones are null), and every tool call
lists every argument (unused ones are null). If we fed that straight into the chat
template, the model would learn to emit things like `email=None`. We strip the nulls
and pre-render the tool call text so the schema can't bring them back.
"""

import ast
import json
import re
from datetime import datetime

from datasets import load_dataset

DATASET_ID = "google/mobile-actions"
DEFAULT_MODEL = "LiquidAI/LFM2.5-1.2B-Instruct"

TOOL_CALL_START = "<|tool_call_start|>"
TOOL_CALL_END = "<|tool_call_end|>"


def _drop_nulls(obj):
    """Recursively remove keys whose value is None.

    Also turns timestamps back into text: the dataset stores the `datetime` argument
    as an Arrow timestamp, but the tools expect the string 'YYYY-MM-DDTHH:MM:SS'.
    """
    if isinstance(obj, dict):
        return {k: _drop_nulls(v) for k, v in obj.items() if v is not None}
    if isinstance(obj, list):
        return [_drop_nulls(v) for v in obj]
    if isinstance(obj, datetime):
        return obj.isoformat(timespec="seconds")
    return obj


def _lower_types(schema):
    """The dataset uses Gemini-style 'OBJECT'/'STRING'; LFM expects normal JSON Schema."""
    if isinstance(schema, dict):
        return {
            k: (v.lower() if k == "type" and isinstance(v, str) else _lower_types(v))
            for k, v in schema.items()
        }
    if isinstance(schema, list):
        return [_lower_types(v) for v in schema]
    return schema


def clean_tool(tool):
    """One tool definition -> plain JSON-schema dict with only its real parameters."""
    fn = _lower_types(_drop_nulls(tool["function"]))
    params = fn.setdefault("parameters", {"type": "object", "properties": {}})
    params.setdefault("properties", {})
    return {"type": "function", "function": fn}


def format_arg_value(value):
    """Same rules as the `format_arg_value` macro in LFM2.5's chat_template.jinja."""
    if isinstance(value, str):
        escaped = (
            value.replace("\\", "\\\\")
            .replace("'", "\\'")
            .replace("\n", "\\n")
            .replace("\r", "\\r")
        )
        return f"'{escaped}'"
    if isinstance(value, (dict, list)):
        return json.dumps(value)
    return str(value)


def render_tool_calls(tool_calls):
    """[{'function': {'name', 'arguments'}}] -> '<|tool_call_start|>[f(a='x')]<|tool_call_end|>'."""
    calls = []
    for call in tool_calls:
        fn = call.get("function", call)
        args = _drop_nulls(fn.get("arguments") or {})
        arg_str = ", ".join(f"{k}={format_arg_value(v)}" for k, v in args.items())
        calls.append(f"{fn['name']}({arg_str})")
    return f"{TOOL_CALL_START}[{', '.join(calls)}]{TOOL_CALL_END}"


def tools_text(tools):
    """Same text the LFM2.5 chat template adds to the system prompt when you pass tools=."""
    return "List of tools: [" + ", ".join(json.dumps(t, ensure_ascii=False) for t in tools) + "]"


# Prompt layouts.
#   original: date/time first, then the tool list. Exactly what the chat template does with
#             tools=, and what v1/v2 were trained on. The date changes every request, so
#             llama.cpp's prompt cache can't reuse anything after it.
#   cached:   instructions + tool list first (identical every request, so the phone reads it
#             once and caches it), then the parts that change: saved facts, date and time.
#             Used from v3 on.
DEFAULT_LAYOUT = "cached"
_DATE_RE = re.compile(r"Current date and time given in YYYY-MM-DDTHH:MM:SS format: [^\n]*\nDay of week is [^\n]*\n?")


def system_prompt(header, tools, layout=DEFAULT_LAYOUT, facts=None):
    """Build the system message text from the dataset's header (date + instructions) and tools."""
    if layout == "original":
        assert not facts, "the original layout has no place for saved facts"
        return (header + "\n" if header else "") + tools_text(tools)
    match = _DATE_RE.search(header or "")
    date = match.group(0).strip() if match else ""
    instructions = _DATE_RE.sub("", header or "").strip()
    parts = [instructions, tools_text(tools)]
    if facts is not None:
        # v5 "always-on retrieval": the app searches memory/contacts/calendar for every request
        # and lists what it found. An empty list still shows the block, so the model learns
        # "the app looked and found nothing -> ask, don't guess".
        items = "\n".join(f"- {f}" for f in facts) if facts else "- (nothing relevant found)"
        parts.append(f"{RAG_TITLE}\n{items}")
    parts.append(date)
    return "\n".join(p for p in parts if p)


RAG_TITLE = "Info found on the phone for this request:"
# Unrelated retrieved info, mixed into training prompts so the model learns to ignore what
# doesn't apply. Training-only: none of the held-out test facts or people appear here.
RAG_DISTRACTORS = [
    "My gym is Gold's Gym on MG Road",
    "I parked on level B2, spot 14",
    "My mom's birthday is March 14",
    "My home Wi-Fi network is called SkyNet_5G",
    "My gym locker is number 42",
    "My favorite cafe is Third Wave Coffee in Indiranagar",
    "I prefer dark mode",
    "My car is a blue Honda City",
    "Upcoming event: Dentist on Friday at 11 AM",
    "Upcoming event: Team lunch on Tuesday at 1 PM",
    "Contact: Arjun Patel (cousin), arjun.patel@example4.com",
    "Contact: Sofia Rossi (neighbor), sofia.rossi@example2.com, +91 98860 22113",
    "Contact: Wei Zhang (roommate), +91 99001 44556",
    "My yoga class is every Tuesday at 7 AM",
]


def add_tools_to_system(messages, tools, layout=DEFAULT_LAYOUT, facts=None):
    """Put the tool list (and any saved facts) into the system message."""
    if messages and messages[0]["role"] == "system":
        system = messages[0]["content"]
        rest = messages[1:]
    else:
        system, rest = "", messages
    return [{"role": "system", "content": system_prompt(system, tools, layout, facts)}] + rest


def _tool(name, description, **params):
    """Small helper to write a tool definition: params are name=(description, required)."""
    return {"type": "function", "function": {
        "name": name, "description": description,
        "parameters": {"type": "object",
                       "properties": {p: {"type": "string", "description": d} for p, (d, _) in params.items()},
                       "required": [p for p, (_, req) in params.items() if req]},
    }}


# Actions the phone app adds on top of google/mobile-actions' 7 tools (from v3 on).
OPERATE_PHONE = _tool(
    "operate_phone",
    "Do a task on the phone by using its screen like a person: open apps, tap, type, scroll, "
    "change settings. Use it only when none of the other tools can do the task.",
    goal=("The task, in plain words.", True))
REMEMBER = _tool("remember", "Save a fact the user tells you, so you can use it later.",
                 fact=("The fact, in the user's words.", True))
RECALL = _tool("recall", "Search the facts saved about the user. Use it when a request needs personal "
                         "information you don't have, like someone's email address or a place the user mentioned.",
               query=("What to look for.", True))
FORGET = _tool("forget", "Delete saved facts about the user that match.", query=("What to delete.", True))
MEMORY_TOOLS = [REMEMBER, RECALL, FORGET]


def clean_example(row, exclude_tools=(), layout=DEFAULT_LAYOUT, extra_tools=(), facts=None):
    """Raw dataset row -> {'prompt': [...], 'completion': [...], 'target': ...}.

    - 'developer' role becomes 'system' (the LFM template only knows system/user/assistant).
    - The tool list is written into the system message (see add_tools_to_system).
      Tools named in `exclude_tools` are left out (used to build "near-miss" examples);
      `extra_tools` are added at the end (e.g. operate_phone).
    - The assistant turn is pre-rendered to text so null arguments can't reappear.
    - 'target' keeps the clean expected calls for evaluation.
    """
    messages = []
    target = None
    for msg in row["messages"]:
        role = "system" if msg["role"] == "developer" else msg["role"]
        if role == "assistant":
            target = [
                {"name": c["function"]["name"], "arguments": _drop_nulls(c["function"]["arguments"] or {})}
                for c in (msg.get("tool_calls") or [])
            ]
            text = (msg.get("content") or "") + (render_tool_calls(msg["tool_calls"]) if msg.get("tool_calls") else "")
            messages.append({"role": "assistant", "content": text})
        else:
            messages.append({"role": role, "content": msg.get("content") or ""})

    tools = [clean_tool(t) for t in row["tools"] if t["function"]["name"] not in exclude_tools]
    messages = add_tools_to_system(messages, tools + list(extra_tools), layout, facts)

    # Split into prompt (everything before the last assistant turn) and completion.
    last_assistant = max(i for i, m in enumerate(messages) if m["role"] == "assistant")
    return {
        "prompt": messages[:last_assistant],
        "completion": messages[last_assistant:last_assistant + 1],
        "target": json.dumps(target),
    }


NAME_LINE = "Your name is {name}. You are a voice assistant on the user's phone."
# Training names: mostly the user's choice (Sally), plus others so the model learns to READ
# its name from the prompt instead of memorizing one. Held-out tests use different names.
TRAIN_NAMES = ["Sally"] * 6 + ["Aria", "Max", "Luna", "Kai"]


def add_name(messages, name):
    """Prepend the assistant's name to the system message. It's fixed, so it stays in the cached part."""
    if not name:
        return messages
    first = dict(messages[0], content=NAME_LINE.format(name=name) + "\n" + messages[0]["content"])
    return [first] + messages[1:]


def _clean_with_extras(row, idx, layout, operate_phone_frac, memory_frac=0.0, name_frac=0.0, rag_frac=0.0):
    # Deterministic "random" choices per row, so runs are repeatable.
    extra = []
    if (idx * 7919) % 100 < operate_phone_frac * 100:
        extra.append(OPERATE_PHONE)
    if (idx * 104729) % 100 < memory_frac * 100:  # memory tools listed, but the request needs none
        extra += MEMORY_TOOLS
    facts = None
    if (idx * 7) % 100 < rag_frac * 100:  # a retrieval block with 0-2 unrelated items to ignore
        n = len(RAG_DISTRACTORS)
        facts = list(dict.fromkeys(RAG_DISTRACTORS[(idx * (j + 3)) % n] for j in range((idx // 7) % 3)))
    ex = clean_example(row, layout=layout, extra_tools=tuple(extra), facts=facts)
    if (idx * 31) % 100 < name_frac * 100:
        ex["prompt"] = add_name(ex["prompt"], TRAIN_NAMES[(idx * 13) % len(TRAIN_NAMES)])
    return ex


def load_splits(limit_train=None, limit_eval=None, seed=42, layout=DEFAULT_LAYOUT, operate_phone_frac=0.0,
                memory_frac=0.0, name_frac=0.0, rag_frac=0.0):
    """Return (train, eval) datasets in TRL's conversational prompt-completion format.

    operate_phone_frac / memory_frac: share of TRAINING rows that also list operate_phone /
    the memory tools, so the model learns to still use the direct tool when it has what it needs.
    name_frac: share of TRAINING rows whose system prompt starts with "Your name is …".
    """
    raw = load_dataset(DATASET_ID, split="train")
    train = raw.filter(lambda r: r["metadata"] == "train")
    evals = raw.filter(lambda r: r["metadata"] == "eval")
    train = train.shuffle(seed=seed)
    if limit_train:
        train = train.select(range(min(limit_train, len(train))))
    if limit_eval:
        evals = evals.select(range(min(limit_eval, len(evals))))
    cols = raw.column_names
    return (
        train.map(_clean_with_extras, with_indices=True, remove_columns=cols,
                  fn_kwargs={"layout": layout, "operate_phone_frac": operate_phone_frac,
                             "memory_frac": memory_frac, "name_frac": name_frac, "rag_frac": rag_frac}),
        evals.map(clean_example, remove_columns=cols, fn_kwargs={"layout": layout}),
    )


# ---------- parsing model output (for evaluation and for the phone side) ----------

_CALL_RE = re.compile(re.escape(TOOL_CALL_START) + r"(.*?)" + re.escape(TOOL_CALL_END), re.S)


def _literal(node):
    if isinstance(node, ast.Name):  # JSON-style true/false/null
        return {"true": True, "false": False, "null": None}.get(node.id, node.id)
    return ast.literal_eval(node)


def parse_tool_calls(text):
    """'<|tool_call_start|>[f(a='x'), g()]<|tool_call_end|>' -> [{'name': 'f', 'arguments': {'a': 'x'}}, ...].

    Returns None if there is no tool call or it doesn't parse.
    """
    match = _CALL_RE.search(text)
    if not match:
        return None
    try:
        tree = ast.parse(match.group(1).strip(), mode="eval").body
        nodes = tree.elts if isinstance(tree, ast.List) else [tree]
        calls = []
        for node in nodes:
            if not isinstance(node, ast.Call):
                return None
            calls.append({
                "name": node.func.id if isinstance(node.func, ast.Name) else ast.unparse(node.func),
                "arguments": {kw.arg: _literal(kw.value) for kw in node.keywords},
            })
        return calls
    except (SyntaxError, ValueError):
        return None
