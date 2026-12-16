"""Voice test of Sally's yes/no confirmations, fed in as if from the mic:
1. "Hey Sally, text five five five, zero one three four, saying hello from Sally."  -> she writes it and asks "Should I send it?"
2. "No."  (NO wake word: she listens for the answer by herself)  -> "Okay, I won't."  Nothing is sent.

Run with the training venv (it has Kokoro/sherpa-onnx):
  ..\\training\\.venv\\Scripts\\python.exe scripts\\confirm_voice_test.py
"""

import subprocess
import sys
import time

import voice_demo as vd   # reuses its Kokoro clip maker, adb helpers and phone folder

CLIPS = [
    ("20_text_request", "owner", "Hey Sally, text five five five, zero one three four, saying hello from Sally."),
    ("21_answer_no", "owner", "No."),
]


def wait_for(pred, seconds):
    end = time.time() + seconds
    while time.time() < end:
        log = vd.sally_log()
        if any(pred(line) for line in log):
            return log
        time.sleep(0.5)
    return vd.sally_log()


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    vd.SCRIPT = CLIPS
    vd.make_clips()
    vd.adb("shell", f"mkdir -p {vd.PHONE_DIR}")
    for name, _, _ in CLIPS:
        subprocess.run([vd.ADB, "push", str(vd.OUT / f"{name}.wav"), f"{vd.PHONE_DIR}/"], capture_output=True)
    vd.adb("shell", "input keyevent KEYCODE_WAKEUP; wm dismiss-keyguard; input keyevent KEYCODE_HOME")
    vd.adb("logcat", "-c")

    def inject(name):
        vd.adb("shell", f"am start-foreground-service -n com.sally.assistant/.SallyService "
                        f"-a com.sally.INJECT_AUDIO --es path {vd.PHONE_DIR}/{name}.wav")

    print("### 1. the request (with wake word)")
    inject(CLIPS[0][0])
    log = wait_for(lambda l: "Listening for your answer" in l or l.startswith("Sally: That's not"), 60)
    for line in log:
        print("   ", line)
    vd.adb("logcat", "-c")
    print("### 2. the answer, no wake word")
    inject(CLIPS[1][0])
    log = wait_for(lambda l: l.startswith("(took"), 40)
    for line in log:
        print("   ", line)
    time.sleep(2)
    vd.adb("shell", "input keyevent KEYCODE_HOME")


if __name__ == "__main__":
    main()
