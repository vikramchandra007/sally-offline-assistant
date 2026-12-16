"""Test Sally's voice parts on the A70, using generated speech as stand-in "people".

1. make clips   Kokoro (on the PC) speaks typical Sally commands in 6 voices
                (US/UK, female/male), plus look-alike wake words ("Hey Siri", "Hey Sarah").
2. ears         speech-to-text ON THE PHONE (Parakeet 110M and Nemotron 0.6B): accuracy + speed.
3. wake word    "Hey Sally" keyword spotting ON THE PHONE: hits and false alarms.
4. voice lock   TitaNet-Small on the PC: can it tell the enrolled voice from the others?

Caveat: these are synthetic voices, clean and close-mic. Real voices, rooms and noise are
harder, so this shows speed and gives a first accuracy check, not the final word.

python voice_test.py
"""

import json
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
import sentencepiece as spm
import sherpa_onnx
import soundfile as sf

sys.stdout.reconfigure(encoding="utf-8")

HERE = Path(__file__).parent
ADB = str(HERE / "tools" / "platform-tools" / "adb.exe")
MODELS = HERE / "tools" / "voice-models"
CLIPS = HERE / "outputs" / "voice_test"
PHONE = "/data/local/tmp/sherpa"

VOICES = {"af_heart": 3, "af_bella": 2, "am_adam": 11, "am_michael": 16, "bf_emma": 21, "bm_george": 26}
COMMANDS = [
    "Hey Sally, turn on the flashlight.",
    "Show me the Gateway of India on the map.",
    "Email my boss that I'll be late today.",
    "Create an event called Gym tomorrow at six PM.",
    "Add a contact named Priya Sharma.",
    "Remember that my gym is on MG Road.",
    "Hey Sally, what's on my calendar today?",
    "Turn on Bluetooth and open the Wi-Fi settings.",
]
LOOKALIKES = ["Hey Siri, turn on the flashlight.", "Hey Sarah, can you help me?", "Hey sorry, my bad.",
              "Hello, how are you today?"]


def adb(cmd, timeout=900):
    r = subprocess.run([ADB, "shell", cmd], capture_output=True, text=True, encoding="utf-8", errors="replace",
                       timeout=timeout)
    return r.stdout + r.stderr


def make_clips():
    k = MODELS / "kokoro-multi-lang-v1_0"
    tts = sherpa_onnx.OfflineTts(sherpa_onnx.OfflineTtsConfig(model=sherpa_onnx.OfflineTtsModelConfig(
        kokoro=sherpa_onnx.OfflineTtsKokoroModelConfig(
            model=str(k / "model.onnx"), voices=str(k / "voices.bin"), tokens=str(k / "tokens.txt"),
            lexicon=str(k / "lexicon-us-en.txt"), dict_dir=str(k / "dict")),
        num_threads=8)))
    CLIPS.mkdir(parents=True, exist_ok=True)
    clips = []
    for voice, sid in VOICES.items():
        texts = COMMANDS + (LOOKALIKES if voice in ("af_heart", "am_adam") else [])
        for i, text in enumerate(texts):
            audio = tts.generate(text, sid=sid, speed=1.0)
            path = CLIPS / f"{voice}_{i:02d}.wav"
            sf.write(path, np.array(audio.samples, dtype=np.float32), audio.sample_rate)
            clips.append({"file": path.name, "voice": voice, "text": text})
    (CLIPS / "clips.json").write_text(json.dumps(clips, indent=1), encoding="utf-8")
    return clips


def words(text):
    text = text.lower().replace("6", "six").replace("wi-fi", "wifi").replace("wi fi", "wifi")
    return re.findall(r"[a-z']+", text)


def wer(ref, hyp):
    r, h = words(ref), words(hyp)
    d = [[i + j if i * j == 0 else 0 for j in range(len(h) + 1)] for i in range(len(r) + 1)]
    for i in range(1, len(r) + 1):
        for j in range(1, len(h) + 1):
            d[i][j] = min(d[i - 1][j] + 1, d[i][j - 1] + 1, d[i - 1][j - 1] + (r[i - 1] != h[j - 1]))
    return d[len(r)][len(h)] / max(len(r), 1)


def parse_texts(output, files):
    """Map each clip to its transcript. Both recognizers print results in the order the files
    were given (the offline one prints all file names first, then all results)."""
    texts = re.findall(r'"text": "([^"]*)"', output)
    return dict(zip(files, texts)) if len(texts) == len(files) else {}


def speed(output):
    """Total compute time / total audio time (under 1.0 = faster than real time)."""
    pairs = re.findall(r"Elapsed seconds: ([\d.]+), Audio duration \(s\): ([\d.]+)", output)  # streaming, per file
    if pairs:
        return round(sum(float(a) for a, _ in pairs) / sum(float(b) for _, b in pairs), 3)
    m = re.search(r"RTF\): ([\d.]+) / ([\d.]+)", output)  # offline, one total
    return round(float(m.group(1)) / float(m.group(2)), 3) if m else None


def known_words():
    """Words Kokoro can pronounce. sherpa-onnx 2.0 silently SKIPS any other word."""
    lex = MODELS / "kokoro-multi-lang-v1_0" / "lexicon-us-en.txt"
    return {line.split()[0].lower() for line in lex.read_text(encoding="utf-8").splitlines() if line.strip()}


def spoken(text, vocab):
    """The words Kokoro actually said: the text minus the words it skipped."""
    return " ".join(w for w in re.findall(r"[A-Za-z'-]+", text) if w.lower() in vocab)


def ears(clips):
    files = [c["file"] for c in clips]
    paths = " ".join(f"clips/{f}" for f in files)
    results = {}
    runs = {
        "Parakeet 110M (2 threads)": "LD_LIBRARY_PATH=lib bin/sherpa-onnx-offline --nemo-ctc-model=models/"
        "sherpa-onnx-nemo-parakeet_tdt_ctc_110m-en-36000-int8/model.int8.onnx --tokens=models/"
        "sherpa-onnx-nemo-parakeet_tdt_ctc_110m-en-36000-int8/tokens.txt --num-threads=2",
        "Nemotron 0.6B streaming (2 threads)": "N=models/sherpa-onnx-nemotron-speech-streaming-en-0.6b-560ms-int8-2026-04-25 "
        "&& LD_LIBRARY_PATH=lib bin/sherpa-onnx --encoder=$N/encoder.int8.onnx --decoder=$N/decoder.int8.onnx "
        "--joiner=$N/joiner.int8.onnx --tokens=$N/tokens.txt --num-threads=2",
    }
    vocab = known_words()
    for label, cmd in runs.items():
        out = adb(f"cd {PHONE} && {cmd} {paths}")
        texts = parse_texts(out, files)
        commands = [c for c in clips if c["text"] in COMMANDS]
        # Score against what Kokoro actually said (it skips unknown words like "Priya").
        scored = [(wer(spoken(c["text"], vocab), texts.get(c["file"], "")), c["voice"], spoken(c["text"], vocab),
                   texts.get(c["file"], "")) for c in commands]
        errors = [s[0] for s in scored]
        results[label] = {"wer": sum(errors) / len(errors), "perfect": sum(e == 0 for e in errors), "n": len(commands),
                          "rtf": speed(out), "worst": sorted(scored, reverse=True)[:3]}
    return results


def wake_word(clips):
    # The "-mobile" variant crashes in sherpa-onnx 2.0.1 (even on its own test audio); use the regular one.
    kws = MODELS / "sherpa-onnx-kws-zipformer-gigaspeech-3.3M-2024-01-01"
    sp = spm.SentencePieceProcessor(model_file=str(kws / "bpe.model"))
    pieces = sp.encode("HEY SALLY", out_type=str)
    vocab = {line.split()[0] for line in (kws / "tokens.txt").read_text(encoding="utf-8").splitlines() if line.strip()}
    assert all(p in vocab for p in pieces), f"unknown pieces {pieces}"
    (CLIPS / "keywords.txt").write_text(" ".join(pieces) + " @HEY_SALLY\n", encoding="utf-8")
    subprocess.run([ADB, "push", str(CLIPS / "keywords.txt"), f"{PHONE}/clips/keywords.txt"], capture_output=True)
    m = f"models/{kws.name}"
    hits = {}
    for c in clips:  # one clip at a time, so every detection belongs to a known clip
        out = adb(f"cd {PHONE} && LD_LIBRARY_PATH=lib bin/sherpa-onnx-keyword-spotter "
                  f"--encoder={m}/encoder-epoch-12-avg-2-chunk-16-left-64.onnx "
                  f"--decoder={m}/decoder-epoch-12-avg-2-chunk-16-left-64.onnx "
                  f"--joiner={m}/joiner-epoch-12-avg-2-chunk-16-left-64.onnx "
                  f"--tokens={m}/tokens.txt --keywords-file=clips/keywords.txt --num-threads=1 clips/{c['file']}")
        hits[c["file"]] = "HEY_SALLY" in out
    positive = [c for c in clips if c["text"].startswith("Hey Sally")]
    negative = [c for c in clips if not c["text"].startswith("Hey Sally")]
    lookalike = [c for c in negative if c["text"] in LOOKALIKES]
    return {"pieces": pieces, "caught": sum(hits[c["file"]] for c in positive), "positive": len(positive),
            "false_alarms": sum(hits[c["file"]] for c in negative), "negative": len(negative),
            "lookalike_alarms": [c["text"] for c in lookalike if hits[c["file"]]],
            "missed": [(c["voice"], c["text"]) for c in positive if not hits[c["file"]]]}


def voice_lock(clips):
    ex = sherpa_onnx.SpeakerEmbeddingExtractor(sherpa_onnx.SpeakerEmbeddingExtractorConfig(
        model=str(MODELS / "nemo_en_titanet_small.onnx"), num_threads=4))

    def embed(name):
        samples, rate = sf.read(CLIPS / name, dtype="float32")
        if rate != 16000:  # TitaNet wants 16 kHz
            samples = np.interp(np.linspace(0, len(samples) - 1, int(len(samples) * 16000 / rate)),
                                np.arange(len(samples)), samples).astype(np.float32)
        s = ex.create_stream()
        s.accept_waveform(16000, samples)
        s.input_finished()
        v = np.array(ex.compute(s))
        return v / np.linalg.norm(v)

    owner = [c for c in clips if c["voice"] == "af_heart" and c["text"] in COMMANDS]
    enroll, genuine = owner[:3], owner[3:]
    centroid = np.mean([embed(c["file"]) for c in enroll], axis=0)
    centroid /= np.linalg.norm(centroid)
    g = [float(embed(c["file"]) @ centroid) for c in genuine]
    imp = {}
    for c in clips:
        if c["voice"] != "af_heart" and c["text"] in COMMANDS:
            imp.setdefault(c["voice"], []).append(float(embed(c["file"]) @ centroid))
    return {"genuine_min": min(g), "genuine_avg": sum(g) / len(g),
            "impostor_max": {v: max(s) for v, s in imp.items()}}


def main():
    print("1. making clips with Kokoro on the PC...")
    clips = make_clips()
    print(f"   {len(clips)} clips -> {CLIPS}")
    vocab = known_words()
    skipped = sorted({w for c in clips for w in re.findall(r"[A-Za-z'-]+", c["text"]) if w.lower() not in vocab})
    print(f"   ⚠ words Kokoro could NOT say (silently skipped): {skipped}")
    adb(f"mkdir -p {PHONE}/clips")
    subprocess.run([ADB, "push", f"{CLIPS}/.", f"{PHONE}/clips/"], capture_output=True)

    print("2. speech-to-text on the phone...")
    for label, r in ears(clips).items():
        print(f"   {label}: word error rate {r['wer']:.1%}, perfect {r['perfect']}/{r['n']}, "
              f"speed {r['rtf']}x real time (lower is faster)")
        for w, voice, ref, hyp in r["worst"]:
            if w:
                print(f"      {voice}: said {ref!r} -> heard {hyp!r}")

    print("3. 'Hey Sally' wake word on the phone...")
    k = wake_word(clips)
    print(f"   tokens {k['pieces']}: caught {k['caught']}/{k['positive']}, "
          f"false alarms {k['false_alarms']}/{k['negative']} (look-alikes that fired: {k['lookalike_alarms']})")
    for voice, text in k["missed"]:
        print(f"      missed: {voice}: {text!r}")

    print("4. voice lock (TitaNet-Small) on the PC: enrolled af_heart with 3 clips...")
    v = voice_lock(clips)
    print(f"   same voice, new sentences: lowest {v['genuine_min']:.2f}, average {v['genuine_avg']:.2f}")
    for voice, s in sorted(v["impostor_max"].items(), key=lambda x: -x[1]):
        print(f"   other voice {voice:<11} highest {s:.2f}")


if __name__ == "__main__":
    main()
