"""Test Sally's whole voice chain on the phone with generated speech, fed in as if from the mic.

1. makes "Hey Sally ..." clips with Kokoro on the PC (owner = af_heart, strangers = am_adam,
   af_bella the look-alike), at 16 kHz like the microphone
2. pushes them to the phone and injects them one by one (ACTION_INJECT_AUDIO)
3. prints what Sally did: wake word, voice lock (learning -> locked), transcript, action

python scripts/voice_demo.py
"""

import re
import subprocess
import sys
import time
import os
from pathlib import Path

import numpy as np
import sherpa_onnx
import soundfile as sf

REPO = Path(__file__).resolve().parents[2]  # repo root (android/scripts -> ../..)
ADB = os.environ.get("ADB") or str(REPO / "training" / "tools" / "platform-tools" / "adb.exe")
MODELS = REPO / "training" / "tools" / "voice-models"
OUT = Path(__file__).parent.parent / "test_audio"
PHONE_DIR = "/data/local/tmp/sally_test"
VOICES = {"owner": 3, "adam": 11, "bella": 2}  # af_heart, am_adam, af_bella

SCRIPT = [  # (file, voice, text) in order: 5 owner clips teach the voice lock first
    ("01_owner", "owner", "Hey Sally, turn on the flashlight."),
    ("02_owner", "owner", "Hey Sally, turn off the flashlight."),
    ("03_owner", "owner", "Hey Sally, show me Big Ben on the map."),
    ("04_owner", "owner", "Hey Sally, what is your name?"),
    ("05_owner", "owner", "Hey Sally, remember that my gym is on Park Street."),
    ("06_stranger_adam", "adam", "Hey Sally, turn on the flashlight."),
    ("07_stranger_bella", "bella", "Hey Sally, turn on the flashlight."),
    ("08_owner", "owner", "Hey Sally, turn on the flashlight."),
    ("09_owner", "owner", "Hey Sally, show my gym on the map."),
    ("10_owner_no_wake_word", "owner", "Turn off the flashlight."),
]


def adb(*args):
    return subprocess.run([ADB, *args], capture_output=True, text=True, encoding="utf-8", errors="replace").stdout


def make_clips():
    k = MODELS / "kokoro-multi-lang-v1_0"
    tts = sherpa_onnx.OfflineTts(sherpa_onnx.OfflineTtsConfig(model=sherpa_onnx.OfflineTtsModelConfig(
        kokoro=sherpa_onnx.OfflineTtsKokoroModelConfig(
            model=str(k / "model.onnx"), voices=str(k / "voices.bin"), tokens=str(k / "tokens.txt"),
            lexicon=str(k / "lexicon-us-en.txt"), dict_dir=str(k / "dict")), num_threads=8)))
    OUT.mkdir(exist_ok=True)
    for name, voice, text in SCRIPT:
        a = tts.generate(text, sid=VOICES[voice], speed=1.0)
        x = np.array(a.samples, dtype=np.float32)
        x16 = np.interp(np.linspace(0, len(x) - 1, int(len(x) * 16000 / a.sample_rate)), np.arange(len(x)), x)
        sf.write(OUT / f"{name}.wav", (np.clip(x16, -1, 1) * 32767).astype(np.int16), 16000, subtype="PCM_16")


def sally_log():
    return [re.sub(r"^.*?Sally\s*:\s", "", l) for l in adb("logcat", "-d", "-s", "Sally:I").splitlines() if "Sally" in l]


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    make_clips()
    adb("shell", f"mkdir -p {PHONE_DIR}")
    subprocess.run([ADB, "push", f"{OUT}/.", f"{PHONE_DIR}/"], capture_output=True)
    for name, voice, text in SCRIPT:
        adb("logcat", "-c")
        adb("shell", "input keyevent KEYCODE_WAKEUP; wm dismiss-keyguard; input keyevent KEYCODE_HOME")
        print(f"### {name} ({voice}): {text!r}")
        adb("shell", f"am start-foreground-service -n com.sally.assistant/.SallyService "
                     f"-a com.sally.INJECT_AUDIO --es path {PHONE_DIR}/{name}.wav")
        end = time.time() + 45
        while time.time() < end:
            log = sally_log()
            if any(l.startswith("(took") or "not the owner" in l or "didn't catch" in l for l in log):
                break
            if "no_wake" in name and time.time() > end - 30:  # nothing should happen: wait 15 s
                break
            time.sleep(1)
        time.sleep(1)
        for line in sally_log():
            print("   ", line)
        time.sleep(3)
    adb("shell", "input keyevent KEYCODE_HOME")


if __name__ == "__main__":
    main()
