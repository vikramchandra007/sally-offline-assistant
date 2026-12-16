"""Send typed requests to the Sally app on the phone (over adb) and print what she did.

python scripts/app_demo.py                      the standard demo
python scripts/app_demo.py "Turn on the flashlight."  "What's your name?"
python scripts/app_demo.py --stay "Open YouTube."    (leave the last screen up, don't press Home)
"""

import re
import subprocess
import sys
import time
import os
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]  # repo root (android/scripts -> ../..)
ADB = os.environ.get("ADB") or str(REPO / "training" / "tools" / "platform-tools" / "adb.exe")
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


def adb(*args):
    return subprocess.run([ADB, *args], capture_output=True, text=True, encoding="utf-8", errors="replace").stdout


def sally_lines():
    out = adb("logcat", "-d", "-s", "Sally:I")
    return [re.sub(r"^.*?Sally\s*:\s", "", line) for line in out.splitlines() if " Sally " in line or "Sally   :" in line]


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    stay = "--stay" in sys.argv
    requests = [a for a in sys.argv[1:] if a != "--stay"] or DEMO
    for req in requests:
        adb("logcat", "-c")
        if not stay:
            adb("shell", "input", "keyevent", "KEYCODE_HOME")
        adb("shell", f"am start-foreground-service -n com.sally.assistant/.SallyService -a com.sally.COMMAND --es text \"{req}\"")
        for _ in range(90):
            if any(line.startswith("(took") for line in sally_lines()):
                break
            time.sleep(1)
        for line in sally_lines():
            print(line)
        print()
        time.sleep(2.5)  # time to see the phone screen
    if not stay:
        if not stay:
            adb("shell", "input", "keyevent", "KEYCODE_HOME")


if __name__ == "__main__":
    main()
