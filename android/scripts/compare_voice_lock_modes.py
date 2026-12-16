"""Which voice-lock setup keeps OTHER voices out while still accepting the owner?

Compares, for TitaNet-Small, ERes2Net and the two combined (average of both scores):
  A. wake word only:  enroll on 5 "Hey Sally"s, check the "Hey Sally" part
  B. full requests:   enroll on 5 full requests ("Hey Sally, open YouTube"), check the full request
Every test clip clean, noisy (SNR 10 dB) and with room echo. Look-alike voice = af_bella.
Threshold = the app's rule (halfway between the closest of 44 reference clips and the owner's weakest
enrollment clip, at least 0.15 above that reference voice).

  ..\\training\\.venv\\Scripts\\python.exe scripts\\compare_voice_lock_modes.py
"""

import sys

import numpy as np
import sherpa_onnx

import compare_voice_models as cv

sys.stdout.reconfigure(encoding="utf-8")
REQS = ["Hey Sally, open YouTube.", "Hey Sally, turn on the flashlight.", "Hey Sally, what time is it?",
        "Hey Sally, set an alarm for six thirty.", "Hey Sally, call my mom."]
TESTS = ["Hey Sally, play some music.", "Hey Sally, turn off Bluetooth.", "Hey Sally, what's the weather like?",
         "Hey Sally, text Rahul that I'm late."]


def main():
    tts = cv.tts()
    say = lambda t, sid, s=1.0: cv.say(tts, t, sid, s)
    variants = lambda x: [x, cv.noisy(x), cv.echo(x)]
    data = {
        "A": {"enroll": [say("Hey Sally.", 3, s) for s in (0.9, 0.95, 1.0, 1.05, 1.1)],
              "owner": [v for s in (0.88, 0.97, 1.03, 1.12) for v in variants(say("Hey Sally!", 3, s))],
              "others": {v: [w for s in (0.92, 1.08) for w in variants(say("Hey Sally.", sid, s))] for v, sid in cv.IMPOSTORS.items()},
              "cohort": [say("Hey Sally.", sid, s) for sid in cv.COHORT.values() for s in (0.95, 1.05)]},
        "B": {"enroll": [say(t, 3, s) for t, s in zip(REQS, (0.95, 1.0, 1.05, 0.98, 1.02))],
              "owner": [v for t in TESTS for v in variants(say(t, 3, 1.0))],
              "others": {v: [w for t in TESTS[:3] for w in variants(say(t, sid))] for v, sid in cv.IMPOSTORS.items()},
              "cohort": [say(t, sid) for sid in cv.COHORT.values() for t in REQS[:2]]},
    }
    models = {"TitaNet": cv.OLD / "nemo_en_titanet_small.onnx",
              "ERes2Net": cv.NEW / "3dspeaker_speech_eres2net_sv_en_voxceleb_16k.onnx"}
    ex = {n: sherpa_onnx.SpeakerEmbeddingExtractor(sherpa_onnx.SpeakerEmbeddingExtractorConfig(model=str(p), num_threads=2))
          for n, p in models.items()}

    def emb(n, x):
        st = ex[n].create_stream(); st.accept_waveform(16000, x); st.input_finished()
        v = np.array(ex[n].compute(st)); return v / (np.linalg.norm(v) + 1e-9)

    print(f"{'setup':34} {'owner OK':>9} {'others in':>10} {'look-alike in':>14} {'EER':>6} {'owner min':>10} {'others max':>11} {'thr':>5}")
    for mode, d in data.items():
        E = {n: {k: ([emb(n, x) for x in v] if k != "others" else {o: [emb(n, x) for x in xs] for o, xs in v.items()})
                 for k, v in d.items()} for n in models}
        for setup in ["TitaNet", "ERes2Net", "both (average)"]:
            names = list(models) if setup.startswith("both") else [setup]

            def score(group, i=None, other=None):
                vals = []
                for n in names:
                    c = np.mean(E[n]["enroll"], axis=0); c /= np.linalg.norm(c)
                    vals.append(c)
                return vals

            cents = {n: (lambda c: c / np.linalg.norm(c))(np.mean(E[n]["enroll"], axis=0)) for n in names}
            sc = lambda key, idx, sub=None: float(np.mean([(E[n][key][sub][idx] if sub else E[n][key][idx]) @ cents[n] for n in names]))
            own_enroll = []
            for i in range(5):   # each enrollment clip vs the average of the other four
                vals = []
                for n in names:
                    rest = np.mean([e for j, e in enumerate(E[n]["enroll"]) if j != i], axis=0)
                    vals.append(float(E[n]["enroll"][i] @ (rest / np.linalg.norm(rest))))
                own_enroll.append(np.mean(vals))
            closest = max(sc("cohort", i) for i in range(len(d["cohort"])))
            thr = float(np.clip((closest + min(own_enroll)) / 2, max(closest + 0.15, 0.35), 0.6))
            o = [sc("owner", i) for i in range(len(d["owner"]))]
            others = {v: [sc("others", i, v) for i in range(len(xs))] for v, xs in d["others"].items()}
            allo = [s for v in others.values() for s in v]
            eer = min((abs(np.mean([s < t for s in o]) - np.mean([s >= t for s in allo])),
                       (np.mean([s < t for s in o]) + np.mean([s >= t for s in allo])) / 2) for t in np.linspace(-0.2, 1, 241))[1]
            label = f"{'A wake word only' if mode == 'A' else 'B full requests'} | {setup}"
            print(f"{label:34} {sum(s >= thr for s in o):>4}/{len(o):<4} {sum(s >= thr for s in allo):>5}/{len(allo):<4} "
                  f"{sum(s >= thr for s in others['af_bella']):>8}/{len(others['af_bella']):<5} {100 * eer:5.1f}% "
                  f"{min(o):10.2f} {max(allo):11.2f} {thr:5.2f}")


if __name__ == "__main__":
    main()
