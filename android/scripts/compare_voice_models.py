"""Compare Sally's voice models against the candidates, on the PC, before changing anything on the phone.

  1. SPEECH TO TEXT  Parakeet 110M (current) vs Moonshine Tiny v2 vs Moonshine Base v2.
                     Clips: the 48 command clips (6 voices) + harder ones (spoken numbers, times,
                     names, song titles), each also NOISY (SNR 10 dB) and with ROOM ECHO.
                     Score: word error rate (numbers compared as digits) + time per clip.
  2. VOICE ID        TitaNet-Small (current) vs CAM++ vs ERes2Net vs ResNet34.
                     The way the app now checks: enroll on 5 "Hey Sally"s, test on new "Hey Sally"s
                     (clean / noisy / echo) of the owner and of other voices (incl. a look-alike).
                     Threshold = the app's rule (halfway between the closest reference voice and the
                     owner's weakest enrollment clip, capped at 0.6).

Synthetic voices are cleaner than real people, so this ranks the models; the user's own voice
is the final test.

  ..\\training\\.venv\\Scripts\\python.exe scripts\\compare_voice_models.py
"""

import re
import sys
import time
from pathlib import Path

import numpy as np
import sherpa_onnx
import soundfile as sf

sys.stdout.reconfigure(encoding="utf-8")
REPO = Path(__file__).resolve().parents[2]  # repo root (android/scripts -> ../..)
OLD = REPO / "training" / "tools" / "voice-models"
NEW = REPO / "training" / "tools" / "voice-models-new"
CLIPS = REPO / "training" / "outputs" / "voice_test"
WORK = REPO / "training" / "outputs" / "voice-eval"
WORK.mkdir(parents=True, exist_ok=True)
RNG = np.random.default_rng(7)

VOICES = {"af_heart": 3, "af_bella": 2, "am_adam": 11, "am_michael": 16, "bf_emma": 21, "bm_george": 26}
COMMANDS = ["Hey Sally, turn on the flashlight.", "Show me the Gateway of India on the map.",
            "Email my boss that I'll be late today.", "Create an event called Gym tomorrow at six PM.",
            "Add a contact named Priya Sharma.", "Remember that my gym is on MG Road.",
            "Hey Sally, what's on my calendar today?", "Turn on Bluetooth and open the Wi-Fi settings."]
HARD = ["Text five five five zero one three four saying I'm running late.",
        "Set an alarm for six thirty tomorrow morning.",
        "Play What Makes You Beautiful on YouTube.",
        "Turn on the flashlight and turn it off after six seconds.",
        "Set a timer for twenty five minutes.",
        "Call Rohan and tell him I'm on my way.",
        "Open YouTube and play One Direction.",
        "What did we talk about yesterday?"]
HARD_VOICES = {"af_heart": 3, "am_adam": 11, "bf_emma": 21, "bm_george": 26}
COHORT = {"af_alloy": 0, "af_aoede": 1, "af_jessica": 4, "af_kore": 5, "af_nicole": 6, "af_nova": 7, "af_river": 8,
          "af_sarah": 9, "af_sky": 10, "am_echo": 12, "am_eric": 13, "am_fenrir": 14, "am_liam": 15, "am_onyx": 17,
          "am_puck": 18, "am_santa": 19, "bf_alice": 20, "bf_isabella": 22, "bf_lily": 23, "bm_daniel": 24,
          "bm_fable": 25, "bm_lewis": 27}
IMPOSTORS = {"af_bella": 2, "am_adam": 11, "am_michael": 16, "bf_emma": 21, "bm_george": 26}   # af_bella = look-alike


# ------------------------------------------------------------------ audio helpers

def tts():
    k = OLD / "kokoro-multi-lang-v1_0"
    return sherpa_onnx.OfflineTts(sherpa_onnx.OfflineTtsConfig(model=sherpa_onnx.OfflineTtsModelConfig(
        kokoro=sherpa_onnx.OfflineTtsKokoroModelConfig(model=str(k / "model.onnx"), voices=str(k / "voices.bin"),
            tokens=str(k / "tokens.txt"), lexicon=str(k / "lexicon-us-en.txt"), dict_dir=str(k / "dict")),
        num_threads=8)))


def to16k(x, sr):
    if sr == 16000:
        return x.astype(np.float32)
    return np.interp(np.linspace(0, len(x) - 1, int(len(x) * 16000 / sr)), np.arange(len(x)), x).astype(np.float32)


def noisy(x, snr_db=10.0):
    p = np.mean(x ** 2) + 1e-12
    return (x + RNG.normal(0, np.sqrt(p / 10 ** (snr_db / 10)), len(x))).astype(np.float32)


def echo(x, rt60=0.35):
    n = int(16000 * rt60)
    rir = RNG.normal(0, 1, n) * np.exp(-6.9 * np.arange(n) / n)
    rir[0] = 1.0
    y = np.convolve(x, rir / np.abs(rir).sum() * 3)[: len(x)]
    return (y / (np.abs(y).max() + 1e-9) * np.abs(x).max()).astype(np.float32)


def say(engine, text, sid, speed=1.0):
    a = engine.generate(text, sid=sid, speed=speed)
    return to16k(np.array(a.samples, dtype=np.float32), a.sample_rate)


# ------------------------------------------------------------------ 1. speech to text

NUM = {w: str(i) for i, w in enumerate("zero one two three four five six seven eight nine ten eleven twelve".split())}
NUM.update({"twenty": "20", "thirty": "30", "forty": "40", "fifty": "50", "oh": "0"})


def norm(s):
    s = s.lower().replace("wi-fi", "wifi").replace("-", " ")
    s = re.sub(r"[^a-z0-9' ]", " ", s)
    out = []
    for w in s.split():
        w = NUM.get(w, w)
        out.extend(list(w) if w.isdigit() else [w])   # numbers compared digit by digit
    return out


def wer(ref, hyp):
    r, h = norm(ref), norm(hyp)
    d = np.zeros((len(r) + 1, len(h) + 1), dtype=int)
    d[:, 0] = range(len(r) + 1)
    d[0, :] = range(len(h) + 1)
    for i in range(1, len(r) + 1):
        for j in range(1, len(h) + 1):
            d[i, j] = min(d[i - 1, j] + 1, d[i, j - 1] + 1, d[i - 1, j - 1] + (r[i - 1] != h[j - 1]))
    return d[len(r), len(h)], len(r)


def stt_models():
    p = OLD / "sherpa-onnx-nemo-parakeet_tdt_ctc_110m-en-36000-int8"
    yield "Parakeet 110M (now)", sherpa_onnx.OfflineRecognizer.from_nemo_ctc(
        model=str(p / "model.int8.onnx"), tokens=str(p / "tokens.txt"), num_threads=2)
    for name, d in [("Moonshine Tiny v2", "sherpa-onnx-moonshine-tiny-en-quantized-2026-02-27"),
                    ("Moonshine Base v2", "sherpa-onnx-moonshine-base-en-quantized-2026-02-27")]:
        m = NEW / d
        yield name, sherpa_onnx.OfflineRecognizer.from_moonshine_v2(
            encoder=str(m / "encoder_model.ort"), decoder=str(m / "decoder_model_merged.ort"),
            tokens=str(m / "tokens.txt"), num_threads=2)


def stt_test(engine):
    sets = {"clean": [], "noisy": [], "echo": []}
    for f in sorted(CLIPS.glob("*_0[0-7].wav")):
        voice, idx = f.stem.rsplit("_", 1)
        if voice not in VOICES:
            continue
        x, sr = sf.read(f, dtype="float32")
        x = to16k(x, sr)
        ref = COMMANDS[int(idx)]
        sets["clean"].append((x, ref)); sets["noisy"].append((noisy(x), ref)); sets["echo"].append((echo(x), ref))
    for v, sid in HARD_VOICES.items():
        for text in HARD:
            x = say(engine, text, sid)
            sets["clean"].append((x, text)); sets["noisy"].append((noisy(x), text)); sets["echo"].append((echo(x), text))
    print(f"\n1. SPEECH TO TEXT: {len(sets['clean'])} clips x 3 conditions (clean / noisy SNR 10 dB / room echo)")
    print(f"{'model':22} {'clean WER':>10} {'noisy WER':>10} {'echo WER':>9} {'digits OK':>10} {'s/clip':>7}")
    for name, rec in stt_models():
        res, t0, n = {}, time.time(), 0
        digits_ok = digits_n = 0
        examples = []
        for cond, items in sets.items():
            errs = words = 0
            for x, ref in items:
                st = rec.create_stream(); st.accept_waveform(16000, x); rec.decode_stream(st)
                hyp = st.result.text
                e, w = wer(ref, hyp); errs += e; words += w; n += 1
                if "five five five" in ref:
                    digits_n += 1; digits_ok += int(e == 0)
                    if cond == "clean" and len(examples) < 2: examples.append(hyp.strip())
            res[cond] = 100 * errs / words
        secs = (time.time() - t0) / n
        print(f"{name:22} {res['clean']:9.1f}% {res['noisy']:9.1f}% {res['echo']:8.1f}% {digits_ok:>5}/{digits_n:<4} {secs:6.2f}")
        print(f"{'':22}   phone number heard as: {examples[0] if examples else '-'}")


# ------------------------------------------------------------------ 2. voice ID

def spk_models():
    yield "TitaNet-Small (now)", OLD / "nemo_en_titanet_small.onnx"
    yield "CAM++ (wespeaker)", NEW / "wespeaker_en_voxceleb_CAM++_LM.onnx"
    yield "ERes2Net (3D-Speaker)", NEW / "3dspeaker_speech_eres2net_sv_en_voxceleb_16k.onnx"
    yield "ResNet34 (wespeaker)", NEW / "wespeaker_en_voxceleb_resnet34_LM.onnx"


def spk_test(engine):
    hey = "Hey Sally."
    enroll = [say(engine, hey, 3, s) for s in (0.9, 0.95, 1.0, 1.05, 1.1)]
    owner = []
    for s in (0.88, 0.97, 1.03, 1.12):
        x = say(engine, "Hey Sally!", 3, s)
        owner += [x, noisy(x), echo(x)]
    impost = {}
    for v, sid in IMPOSTORS.items():
        impost[v] = []
        for s in (0.92, 1.0, 1.08):
            x = say(engine, hey, sid, s)
            impost[v] += [x, noisy(x), echo(x)]
    cohort = [say(engine, hey, sid, s) for sid in COHORT.values() for s in (0.95, 1.05)]
    print(f"\n2. VOICE ID on \"Hey Sally\": enroll 5 | owner tests {len(owner)} | "
          f"{len(IMPOSTORS)} other voices x {len(impost['am_adam'])} | reference voices {len(cohort)}")
    print(f"{'model':22} {'owner OK':>9} {'others in':>10} {'look-alike in':>14} {'EER':>6} {'owner min':>10} {'others max':>11} {'threshold':>10} {'ms/clip':>8}")
    for name, path in spk_models():
        ex = sherpa_onnx.SpeakerEmbeddingExtractor(sherpa_onnx.SpeakerEmbeddingExtractorConfig(model=str(path), num_threads=2))

        def emb(x):
            st = ex.create_stream(); st.accept_waveform(16000, x); st.input_finished()
            v = np.array(ex.compute(st)); return v / (np.linalg.norm(v) + 1e-9)

        t0 = time.time()
        e_en = [emb(x) for x in enroll]
        c = np.mean(e_en, axis=0); c /= np.linalg.norm(c)
        own_enroll = [float(e @ (np.mean([o for o in e_en if o is not e], axis=0) /
                                 np.linalg.norm(np.mean([o for o in e_en if o is not e], axis=0)))) for e in e_en]
        closest = max(float(emb(x) @ c) for x in cohort)
        thr = float(np.clip((closest + min(own_enroll)) / 2, max(closest + 0.15, 0.35), 0.6))
        o = [float(emb(x) @ c) for x in owner]
        imp = {v: [float(emb(x) @ c) for x in xs] for v, xs in impost.items()}
        ms = (time.time() - t0) * 1000 / (len(enroll) + len(cohort) + len(owner) + sum(len(v) for v in imp.values()))
        allimp = [s for v in imp.values() for s in v]
        # equal error rate: the threshold where wrongly-rejected owner = wrongly-accepted others
        best = min(((abs(np.mean([s < t for s in o]) - np.mean([s >= t for s in allimp])),
                     (np.mean([s < t for s in o]) + np.mean([s >= t for s in allimp])) / 2)
                    for t in np.linspace(-0.2, 1, 241)))
        print(f"{name:22} {sum(s >= thr for s in o):>4}/{len(o):<4} {sum(s >= thr for s in allimp):>5}/{len(allimp):<4} "
              f"{sum(s >= thr for s in imp['af_bella']):>8}/{len(imp['af_bella']):<5} {100 * best[1]:5.1f}% "
              f"{min(o):10.2f} {max(allimp):11.2f} {thr:10.2f} {ms:8.0f}")


if __name__ == "__main__":
    engine = tts()
    stt_test(engine)
    spk_test(engine)
