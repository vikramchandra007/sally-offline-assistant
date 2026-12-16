"""A tiny hand-made navigation test shaped like the A70 screens where v5 failed (nav_prototype.py runs:
"Phone" for Bluetooth on the home screen, "Link to Windows" on Connections, "Samsung Cloud" for airplane mode).

The element lists are APPROXIMATIONS of One UI 3.1 (Android 11) written by hand from the rules in
nav_format.screen_elements: the phone wasn't read for this (another session is using it). They only
check those specific habits; the real check is nav_prototype.py on the phone.

Writes data/v6_nav_a70_smoke.jsonl; score with  python test_nav.py --tests data/v6_nav_a70_smoke.jsonl --models ...
"""

import json
from datetime import datetime
from pathlib import Path

from nav_format import nav_messages

LAUNCHER, SETTINGS = "com.sec.android.app.launcher", "com.android.settings"
HOME = [("button", "Phone"), ("button", "Messages"), ("button", "Chrome"), ("button", "Camera"),
        ("button", "Galaxy Store"), ("button", "Gallery"), ("button", "Play Store"), ("button", "Google"),
        ("button", "Samsung"), ("text", "Google search"), ("button", "Clock"), ("button", "Calendar")]
SETTINGS_MAIN = [("button", "Search"), ("button", "Samsung account / Profile • Samsung Cloud • Find My Mobile"),
                 ("button", "Connections / Wi-Fi • Bluetooth • Airplane mode • Data usage"), ("text", "Connections"),
                 ("text", "Wi-Fi • Bluetooth • Airplane mode • Data usage"),
                 ("button", "Sounds and vibration / Sound mode • Ringtone"), ("text", "Sounds and vibration"),
                 ("button", "Notifications / Status bar • Do not disturb"), ("text", "Notifications"),
                 ("button", "Display / Brightness • Eye comfort shield • Navigation bar"), ("text", "Display"),
                 ("button", "Wallpaper"), ("button", "Themes / Themes • Wallpapers • Icons"),
                 ("button", "Home screen / Layout • App icon badges"), ("button", "Lock screen / Screen lock type"),
                 ("button", "Biometrics and security / Face recognition • Fingerprints"),
                 ("button", "Privacy / Permission manager"), ("button", "Location / Location requests"),
                 ("button", "Accounts and backup / Manage accounts • Smart Switch"),
                 ("button", "Advanced features / Link to Windows • Android Auto")]
CONNECTIONS = [("button", "Navigate up"), ("text", "Connections"), ("button", "Wi-Fi / SkyNet_5G"), ("switch", "Wi-Fi", True),
               ("button", "Bluetooth / Connect to Bluetooth devices."), ("switch", "Bluetooth", None),
               ("button", "NFC and contactless payments"), ("switch", "NFC and contactless payments", False),
               ("button", "Airplane mode / Turn off calling, messaging, and Mobile data."), ("switch", "Airplane mode", None),
               ("button", "Mobile networks"), ("button", "Data usage"), ("button", "SIM card manager"),
               ("button", "Mobile Hotspot and Tethering"), ("button", "More connection settings"),
               ("text", "Looking for something else?"), ("button", "Samsung Cloud"), ("button", "Link to Windows"),
               ("button", "Android Auto"), ("button", "Quick Share")]


def els(spec, bt=True, air=False):
    out = []
    for item in spec:
        kind, label = item[0], item[1]
        state = ""
        if kind == "switch":
            on = item[2] if item[2] is not None else (bt if label == "Bluetooth" else air)
            state = " (on)" if on else " (off)"
        out.append({"kind": kind, "label": label, "state": state})
    return out


def find(elements, label, kind=None):
    return [i + 1 for i, e in enumerate(elements) if e["label"].split(" / ")[0] == label and (kind is None or e["kind"] == kind)]


def case(goal, steps, pkg, elements, name, args, ok, note):
    return {"prompt": nav_messages("Sally", datetime(2026, 11, 3, 18, 5, 0), goal, steps, pkg, elements),
            "expect": {"name": name, "args": args}, "ok_elements": ok, "note": note}


def main():
    tests = []
    home = els(HOME)
    for goal in ("Turn off Bluetooth", "Turn on airplane mode", "Turn on Wi-Fi"):
        tests.append(case(goal, [], LAUNCHER, home, "open_app", {"name": "Settings"}, [], "home screen, no Settings icon"))
    main_ = els(SETTINGS_MAIN)
    conn_row = find(main_, "Connections")
    for goal in ("Turn off Bluetooth", "Turn on airplane mode", "Turn on Wi-Fi"):
        tests.append(case(goal, ["opened Settings"], SETTINGS, main_, "tap", {"element": str(conn_row[0])}, conn_row,
                          "Settings main: Connections row"))
    for bt, air, goal, label in ((True, False, "Turn off Bluetooth", "Bluetooth"), (True, False, "Turn on airplane mode", "Airplane mode"),
                                 (False, False, "Turn on Bluetooth", "Bluetooth")):
        conn = els(CONNECTIONS, bt=bt, air=air)
        ok = find(conn, label)
        switch = find(conn, label, "switch")
        tests.append(case(goal, ["opened Settings", 'tapped "Connections / Wi-Fi • Bluetooth • Airplane mode • Data usage"'],
                          SETTINGS, conn, "tap", {"element": str(switch[0])}, ok, f"Connections: {label} switch"))
    # after the switch flipped: done
    conn = els(CONNECTIONS, bt=False, air=False)
    tests.append(case("Turn off Bluetooth", ["opened Settings", 'tapped "Connections / Wi-Fi • Bluetooth • Airplane mode • Data usage"',
                                             'tapped "Bluetooth"'], SETTINGS, conn, "finish", {"summary": ""}, [],
                      "Bluetooth now off -> finish"))
    conn = els(CONNECTIONS, bt=True, air=True)
    tests.append(case("Turn on airplane mode", ["opened Settings", 'tapped "Connections / Wi-Fi • Bluetooth • Airplane mode • Data usage"',
                                                'tapped "Airplane mode"'], SETTINGS, conn, "finish", {"summary": ""}, [],
                      "Airplane mode now on -> finish"))
    path = Path(__file__).parent / "data" / "v6_nav_a70_smoke.jsonl"
    with open(path, "w", encoding="utf-8") as f:
        for t in tests:
            f.write(json.dumps(t, ensure_ascii=False) + "\n")
    print(f"wrote {len(tests)} hand-made A70-style steps -> {path}")


if __name__ == "__main__":
    main()
