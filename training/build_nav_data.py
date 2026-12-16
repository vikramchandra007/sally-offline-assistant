"""Build Sally's screen-navigation data (v6) from Google's AndroidControl.

AndroidControl (Google, 2024; Apache-2.0): 15,274 recorded phone tasks. Each step has the screen's
accessibility tree, a plain-English instruction ("Click on the search bar") and the action taken.
Downloaded to data/androidcontrol/ (~865 MB, no screenshots) from three Hugging Face mirrors:
  splits/  endlesswinds/AndroidControl-JSON-Splits  official train/val/test split, goals, step instructions, actions
  ckg/     ckg/AndroidControlParsed-20k              each screen's tree WITH text and on/off flags (84k steps)
  harry/   HarrytheOrange/parsed_AndroidControl      the same trees with app package, visibility and child links,
                                                     no text (99k screens). Its node lists match ckg's 1:1.
Stage 1 (cached in data/androidcontrol/screens.jsonl.gz): every screen -> the element list exactly as
the phone app builds it (nav_format.screen_elements), plus what's needed to map the recorded action.
Stage 2: every step -> one example in the app's nav prompt (nav_format):
  click -> tap(element) of the smallest tappable thing under the finger; input_text -> type_text;
  scroll up/down -> scroll; navigate_back -> go_back; open_app -> open_app; wait -> skipped;
  after the last action -> finish(summary). long_press / home / sideways scroll / taps on unlabeled
  icons or the keyboard can't be expressed with Sally's tools: the episode is cut there.

Writes:
  data/v6_nav_train.jsonl        training steps, answer = the call only
  data/v6_nav_think_train.jsonl  the same steps, answer = the step's instruction as a one-line thought + call
  data/v6_nav_eval.jsonl         held-out steps from the official TEST split (never trained on)

python build_nav_data.py                 (stage 1 runs once, ~10 min on 7 processes)
"""

import argparse
import gzip
import io
import json
import pickle
import random
import re
import sys
import zipfile
from collections import Counter, defaultdict
from multiprocessing import Pool
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))  # this folder only (run with -I: the data is untrusted)
from common import TRAIN_NAMES
from nav_format import (clean, nav_call, nav_messages, random_now, screen_elements, step_text, visible_tree,
                        summary_from_goal)

sys.stdout.reconfigure(encoding="utf-8")
HERE = Path(__file__).parent
AC = HERE / "data" / "androidcontrol"
CACHE = AC / "screens.jsonl.gz"

# ---------------------------------------------------------------- stage 1: screens


_TOK = re.compile(r'\s*(?:(\w+)\s*\{|(\})|(\w+)\s*:\s*("(?:[^"\\]|\\.)*"|[^\s}]+))', re.S)
_ESC = re.compile(rb'\\([0-7]{1,3}|x[0-9a-fA-F]{2}|.)', re.S)
_SIMPLE = {b'n': b'\n', b't': b'\t', b'r': b'\r', b'"': b'"', b"'": b"'", b'\\': b'\\',
           b'a': b'\a', b'b': b'\b', b'f': b'\f', b'v': b'\v'}


def _unescape(s):
    def rep(m):
        e = m.group(1)
        if e[:1].isdigit():
            return bytes([int(e, 8) & 0xFF])
        if e[:1] == b'x':
            return bytes([int(e[1:], 16)])
        return _SIMPLE.get(e, e)
    return _ESC.sub(rep, s.encode('utf-8')).decode('utf-8', errors='replace')


def parse_proto_text(text):
    """protobuf text format -> nested dicts; every field becomes a list of values."""
    root, stack = {}, []
    cur = root
    for m in _TOK.finditer(text):
        block, close, key, val = m.groups()
        if block:
            child = {}
            cur.setdefault(block, []).append(child)
            stack.append(cur)
            cur = child
        elif close:
            cur = stack.pop()
        else:
            if val.startswith('"'):
                v = _unescape(val[1:-1])
            elif val in ('true', 'false'):
                v = val == 'true'
            else:
                try:
                    v = int(val)
                except ValueError:
                    v = val
            cur.setdefault(key, []).append(v)
    return root


class _DataOnly(pickle.Unpickler):
    """The mirror's .pkl files hold plain lists/dicts. Refuse anything else (no code can run)."""

    def find_class(self, module, name):
        raise pickle.UnpicklingError(f"blocked {module}.{name}")


def _bounds(d):
    b = (d.get("bounds_in_screen") or [{}])[0]
    return [b.get(k, [0])[0] for k in ("left", "top", "right", "bottom")]


def _first(d, key, default=None):
    v = d.get(key)
    return v[0] if v else default


def build_screen(proto_text, harry_forest):
    forest = parse_proto_text(proto_text)
    windows = forest.get("windows", [])
    if len(windows) != len(harry_forest):
        return None, "window count differs"
    wins = []
    for w, h in zip(windows, harry_forest):
        cn = w["tree"][0].get("nodes", []) if w.get("tree") else []
        if len(cn) != len(h["tree"]):
            return None, "node count differs"
        wins.append((w, h, cn))
    active = [x for x in wins if _first(x[0], "is_active", False)]
    if not active:
        apps = [x for x in wins if _first(x[0], "window_type") == "TYPE_APPLICATION"]
        if not apps:
            return None, "no app window"
        active = [max(apps, key=lambda x: _first(x[0], "layer", 0))]
    w, h, cn = active[0]
    if not cn:
        return None, "empty window"
    nodes = []
    for c, hn in zip(cn, h["tree"]):
        nodes.append({
            "text": _first(c, "text", ""), "desc": _first(c, "content_description", ""), "hint": _first(c, "hint_text", ""),
            "cls": _first(c, "class_name", ""), "clickable": _first(c, "is_clickable", False),
            "checkable": _first(c, "is_checkable", False), "checked": _first(c, "is_checked", False),
            "editable": _first(c, "is_editable", False), "focused": _first(c, "is_focused", False),
            "visible": hn["is_visible_to_user"], "bounds": _bounds(c), "children": hn["child_ids"],
        })
    els = screen_elements(nodes)
    # everything reachable on screen (pre-order, visible only): tappable nodes and the focused field
    reach, _ = visible_tree(nodes)
    taps = [nodes[i]["bounds"] + [i] for i in reach if nodes[i]["clickable"] or nodes[i]["checkable"]]
    focus = next((i for i in reach if nodes[i]["focused"] and (nodes[i]["editable"] or "EditText" in nodes[i]["cls"])), None)
    return {
        "pkg": h["tree"][0]["package_name"],
        "els": [[e["label"], e["kind"], e["state"], e["bounds"], e["node"]] for e in els],
        "taps": taps, "focus": focus, "win": _bounds(w),
        "ime": [_bounds(x[0]) for x in wins if _first(x[0], "window_type") == "TYPE_INPUT_METHOD"],
        "n_visible": len(reach),
    }, None


def _low_priority():
    """Below-normal CPU priority: games and other apps on this PC always come first."""
    try:
        import psutil
        psutil.Process().nice(psutil.BELOW_NORMAL_PRIORITY_CLASS if sys.platform == "win32" else 10)
    except Exception:
        pass


def _stage1_file(path):
    """One parquet file -> its own part file (keeps memory small). Returns (screens, problems)."""
    _low_priority()
    import pyarrow.parquet as pq
    z = zipfile.ZipFile(AC / "harry" / "all_forest_dict.zip")
    problems, n = Counter(), 0
    part = AC / f"screens.part-{Path(path).stem}.jsonl.gz"
    with gzip.open(part, "wt", encoding="utf-8") as out:
        pf = pq.ParquetFile(path)
        for batch in pf.iter_batches(batch_size=64, columns=["episode_id", "step_id", "messages"]):
            for ep, step, msgs in zip(batch.column("episode_id").to_pylist(), batch.column("step_id").to_pylist(),
                                      batch.column("messages").to_pylist()):
                ms = {m["role"]: m["content"] for m in msgs}
                name = f"all_forest_dict/android_control_episode_[{ep}]_{step}.pkl"
                try:
                    harry = _DataOnly(io.BytesIO(z.read(name))).load()
                except KeyError:
                    problems["no tree in harry"] += 1
                    continue
                screen, why = build_screen(ms["screen_description"], harry)
                if screen is None:
                    problems[why] += 1
                    continue
                screen.update(ep=ep, step=step)
                out.write(json.dumps(screen, ensure_ascii=False) + "\n")
                n += 1
                if n % 2000 == 0:
                    print(f"  {Path(path).stem}: {n} screens", flush=True)
    return str(part), n, problems


def stage1(workers):
    _low_priority()
    files = sorted(str(p) for p in (AC / "ckg").glob("*.parquet"))
    with Pool(workers) as pool:
        results = pool.map(_stage1_file, files, chunksize=1)
    problems, total = Counter(), 0
    with gzip.open(CACHE, "wt", encoding="utf-8") as f:
        for part, n, prob in results:
            problems += prob
            total += n
            with gzip.open(part, "rt", encoding="utf-8") as src:
                for line in src:
                    f.write(line)
            Path(part).unlink()
    print(f"stage 1: {total} screens cached -> {CACHE}; skipped: {dict(problems)}")


# ---------------------------------------------------------------- stage 2: steps -> examples


def load_screens():
    screens = {}
    with gzip.open(CACHE, "rt", encoding="utf-8") as f:
        for line in f:
            s = json.loads(line)
            screens[(s["ep"], s["step"])] = s
    return screens


def load_episodes():
    eps = {}
    for split in ("train", "validation", "test"):
        for e in json.load(open(AC / "splits" / f"{split}-AndroidControl.json", encoding="utf-8")):
            eps[e[0]["episode_id"]] = {"split": split, "goal": clean(e[0]["goal"]),
                                       "steps": [(clean(s["instruction"]), s["action"], s.get("img_size")) for s in e]}
    return eps


def inside(b, x, y):
    return b[0] <= x <= b[2] and b[1] <= y <= b[3]


def area(b):
    return max(0, b[2] - b[0]) * max(0, b[3] - b[1])


def map_action(action, size, screen, last_tap):
    """Recorded AndroidControl action -> (tool name, args, element index or None, why-not)."""
    kind = action["action_type"]
    els = screen["els"]
    if kind == "click":
        x, y = action["x"], action["y"]
        if size and x <= 1 and y <= 1:  # normalized coordinates
            x, y = x * size[0], y * size[1]
        if not inside(screen["win"], x, y):
            return None, None, None, "tap on the keyboard" if any(inside(b, x, y) for b in screen["ime"]) else "tap outside the app window"
        under = [t for t in screen["taps"] if inside(t, x, y)]
        if under:  # the smallest tappable thing under the finger gets the tap
            node = min(under, key=area)[4]
            idx = next((i for i, e in enumerate(els) if e[4] == node), None)
            if idx is None:
                return None, None, None, "tapped thing has no label (or is past the 45th element)"
        else:
            hits = [i for i, e in enumerate(els) if inside(e[3], x, y)]
            if not hits:
                return None, None, None, "nothing listed under the tap"
            idx = min(hits, key=lambda i: area(els[i][3]))
        return "tap", {"element": str(idx + 1)}, idx, None
    if kind in ("input_text", "type"):
        fields = [i for i, e in enumerate(els) if e[1] == "text field"]
        idx = next((i for i in fields if els[i][4] == screen["focus"]), None)
        if idx is None and last_tap is not None:
            idx = next((i for i in fields if els[i][0] == last_tap), None)
        if idx is None and len(fields) == 1:
            idx = fields[0]
        if idx is None:
            return None, None, None, "can't tell which text field"
        return "type_text", {"element": str(idx + 1), "text": clean(action["text"])}, idx, None
    if kind == "scroll":
        if action["direction"] not in ("up", "down"):
            return None, None, None, "sideways scroll"
        return "scroll", {"direction": action["direction"]}, None, None
    if kind == "navigate_back":
        return "go_back", {}, None, None
    if kind == "open_app":
        return "open_app", {"name": clean(action["app_name"])}, None, None
    return None, None, None, kind  # long_press, navigate_home


def thought_of(instruction, action=None):
    t = clean(instruction).strip()
    if not t:
        return ""
    if action and action.get("action_type") == "scroll" and action.get("direction") in ("up", "down"):
        # People often wrote "swipe up" for what the recording calls scroll down (finger vs. content).
        # The thought must never contradict the call it comes with.
        t = re.sub(r"\b(scroll|swipe|move|slide)(\s+(?:the\s+\w+\s+|it\s+)?)(up|down)\b",
                   lambda m: m.group(1) + m.group(2) + action["direction"], t, flags=re.I)
    t = t[0].upper() + t[1:]
    return t if t[-1] in ".!?" else t + "."


def episode_examples(ep_id, ep, screens, rng, stats):
    """All usable steps of one episode, in order."""
    out, history, last_tap = [], [], None
    steps = ep["steps"]
    for k, (instruction, action, size) in enumerate(steps):
        if action["action_type"] == "wait":
            continue
        screen = screens.get((ep_id, k))
        if screen is None:
            stats["cut: screen missing"] += 1
            return out
        if not screen["els"]:
            stats["cut: empty element list"] += 1
            return out
        name, args, idx, why = map_action(action, size, screen, last_tap)
        if name is None:
            stats[f"cut: {why}"] += 1
            return out
        out.append({"episode": ep_id, "step": k, "screen": screen, "history": list(history), "name": name,
                    "args": args, "idx": idx, "thought": thought_of(instruction, action), "action": action, "size": size})
        label = screen["els"][idx][0] if idx is not None else None
        history.append(step_text(name, args, label))
        last_tap = label if name == "tap" else None
    final = screens.get((ep_id, len(steps)))
    if final is None or not final["els"]:
        stats["cut: no final screen"] += 1
        return out
    out.append({"episode": ep_id, "step": len(steps), "screen": final, "history": list(history), "name": "finish",
                "args": {"summary": summary_from_goal(ep["goal"])}, "idx": None, "thought": "The task is done.",
                "action": {"action_type": "finish"}, "size": None})
    stats["complete episodes"] += 1
    return out


def elements_of(screen):
    return [{"label": e[0], "kind": e[1], "state": e[2]} for e in screen["els"]]


def to_example(s, ep, rng, think):
    name = rng.choice(TRAIN_NAMES)
    msgs = nav_messages(name, random_now(rng), ep["goal"], s["history"], s["screen"]["pkg"], elements_of(s["screen"]))
    call = nav_call(s["name"], s["args"])
    answer = f"{s['thought']}\n{call}" if think and s["thought"] else call
    return {"prompt": msgs, "completion": [{"role": "assistant", "content": answer}], "kind": f"nav_{s['name']}"}


def give_up_examples(train_steps, eps, rng, n, think):
    """Honest failure: the app couldn't open the app Sally asked for -> say so (don't guess around it)."""
    firsts = [s for s in train_steps if s["name"] == "open_app" and not s["history"]]
    out = []
    for s in rng.sample(firsts, min(n, len(firsts))):
        app = s["args"]["name"]
        msgs = nav_messages(rng.choice(TRAIN_NAMES), random_now(rng), eps[s["episode"]]["goal"],
                            [f"error: no app called {app}"], s["screen"]["pkg"], elements_of(s["screen"]))
        call = nav_call("give_up", {"reason": f"I couldn't find an app called {app} on this phone."})
        answer = f"The app didn't open.\n{call}" if think else call
        out.append({"prompt": msgs, "completion": [{"role": "assistant", "content": answer}], "kind": "nav_give_up"})
    return out


def stage2(args):
    rng = random.Random(6)
    eps = load_episodes()
    screens = load_screens()
    print(f"{len(eps)} episodes, {len(screens)} screens")
    stats = Counter()
    by_split = defaultdict(list)
    for ep_id in sorted(eps):
        by_split[eps[ep_id]["split"]].extend(episode_examples(ep_id, eps[ep_id], screens, rng, stats))
    for split, steps in by_split.items():
        print(f"{split}: {len(steps)} usable steps", dict(Counter(s["name"] for s in steps)))
    print("why episodes were cut short:", dict(stats.most_common()))

    # Training: a sample of steps from the official TRAIN split (all of their episodes' histories are real).
    train_steps = by_split["train"]
    rng.shuffle(train_steps)
    chosen = train_steps[:args.n_train]
    for think, path in ((False, HERE / "data" / "v6_nav_train.jsonl"), (True, HERE / "data" / "v6_nav_think_train.jsonl")):
        r = random.Random(60)  # same names/dates in both files, so they differ only in the thought
        rows = [to_example(s, eps[s["episode"]], r, think) for s in chosen]
        rows += give_up_examples(train_steps, eps, r, args.n_give_up, think)
        r.shuffle(rows)
        with open(path, "w", encoding="utf-8") as f:
            for row in rows:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
        print(f"wrote {len(rows)} -> {path}", dict(Counter(x['kind'] for x in rows)))

    # Held-out: steps from the official TEST split. Keep what scoring needs: the right element,
    # the tap point (any listed element under it also counts), the expected call.
    test_steps = by_split["test"]
    erng = random.Random(7)
    erng.shuffle(test_steps)
    with open(HERE / "data" / "v6_nav_eval.jsonl", "w", encoding="utf-8") as f:
        for s in test_steps[:args.n_eval]:
            ep = eps[s["episode"]]
            msgs = nav_messages("Sally", random_now(erng), ep["goal"], s["history"], s["screen"]["pkg"], elements_of(s["screen"]))
            point = None
            if s["action"]["action_type"] == "click":
                x, y = s["action"]["x"], s["action"]["y"]
                if s["size"] and x <= 1 and y <= 1:
                    x, y = x * s["size"][0], y * s["size"][1]
                point = [x, y]
            ok_elements = ([i + 1 for i, e in enumerate(s["screen"]["els"]) if inside(e[3], *point)] if point else [])
            f.write(json.dumps({"prompt": msgs, "expect": {"name": s["name"], "args": s["args"]},
                                "ok_elements": ok_elements, "episode": s["episode"], "step": s["step"],
                                "thought": s["thought"]}, ensure_ascii=False) + "\n")
    print(f"wrote {min(args.n_eval, len(test_steps))} held-out steps -> data/v6_nav_eval.jsonl")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--n-train", type=int, default=12000, help="Training steps to sample (both files use the same steps)")
    p.add_argument("--n-give-up", type=int, default=150)
    p.add_argument("--n-eval", type=int, default=1000, help="Held-out test steps to write")
    p.add_argument("--rebuild-cache", action="store_true")
    p.add_argument("--workers", type=int, default=6, help="CPU processes for stage 1 (runs at below-normal priority)")
    args = p.parse_args()
    if args.rebuild_cache or not CACHE.exists():
        stage1(args.workers)
    stage2(args)


if __name__ == "__main__":
    main()
