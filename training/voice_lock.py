"""Sally's voice lock with AUTOMATIC enrollment: no recording session needed.

How it works (this is the logic the app will run):
  1. LEARNING  For the first few "Hey Sally" requests, Sally works for anyone but quietly
               keeps a voiceprint (TitaNet embedding) of each clip. It only learns while the
               phone is unlocked with the screen on (the owner is holding it).
  2. CHECK     Before locking, the clips must all sound like ONE person. Clips that don't
               match the group (e.g. a friend spoke during setup) are thrown out, not learned.
  3. THRESHOLD Set automatically: Sally compares the owner's voiceprint with a built-in set of
               other voices (synthetic "cohort" voices) and puts the "is it you?" bar above
               all of them but below the owner's own clips.
  4. LOCKED    Only the owner is obeyed. Very confident matches nudge the voiceprint slowly,
               so it adapts to a cold, a new room or the mic, without drifting to someone else.

python voice_lock.py     runs the simulations with the stand-in voices
"""

import json
import sys
from pathlib import Path

import numpy as np
import sherpa_onnx
import soundfile as sf

sys.stdout.reconfigure(encoding="utf-8")

HERE = Path(__file__).parent
MODELS = HERE / "tools" / "voice-models"
CLIPS = HERE / "outputs" / "voice_test"
COHORT_DIR = HERE / "outputs" / "voice_cohort"

ENROLL_CLIPS = 5          # consistent clips needed before locking
CONSISTENT = 0.75         # each clip vs the average of the OTHER clips (a look-alike friend scored 0.73)
MARGIN = 0.04             # threshold sits at least this far above the closest other voice
OWNER_SLACK = 0.08        # ...and as close below the owner's weakest clip as this allows
ADAPT_ABOVE = 0.08        # adapt only when this far above the threshold (very confident)
ADAPT_RATE = 0.05         # how much one confident clip moves the voiceprint


class Embedder:
    """Clip -> voiceprint (TitaNet-Small, unit length)."""

    def __init__(self, threads=4):
        self.ex = sherpa_onnx.SpeakerEmbeddingExtractor(sherpa_onnx.SpeakerEmbeddingExtractorConfig(
            model=str(MODELS / "nemo_en_titanet_small.onnx"), num_threads=threads))

    def __call__(self, path):
        samples, rate = sf.read(path, dtype="float32")
        if rate != 16000:  # TitaNet wants 16 kHz
            samples = np.interp(np.linspace(0, len(samples) - 1, int(len(samples) * 16000 / rate)),
                                np.arange(len(samples)), samples).astype(np.float32)
        s = self.ex.create_stream()
        s.accept_waveform(16000, samples)
        s.input_finished()
        v = np.array(self.ex.compute(s))
        return v / np.linalg.norm(v)


def unit(v):
    return v / np.linalg.norm(v)


class VoiceProfile:
    def __init__(self, cohort):
        self.cohort = cohort      # voiceprints of other voices, for the automatic threshold
        self.pending = []         # clips collected while learning
        self.centroid = None
        self.threshold = None
        self.rejected_during_setup = 0
        self.adaptations = 0

    @property
    def locked(self):
        return self.centroid is not None

    def hear(self, emb, owner_present=True):
        """One "Hey Sally" request. Returns (obey, note)."""
        if not self.locked:
            if not owner_present:
                return True, "learning, but phone locked: not learned"
            self.pending.append(emb)
            self._try_lock()
            return True, f"learning ({len(self.pending)}/{ENROLL_CLIPS})" if not self.locked else "learned: lock ON"
        score = float(emb @ self.centroid)
        if score < self.threshold:
            return False, f"not the owner ({score:.2f} < {self.threshold:.2f})"
        if owner_present and score >= self.threshold + ADAPT_ABOVE:
            self.centroid = unit((1 - ADAPT_RATE) * self.centroid + ADAPT_RATE * emb)
            self.adaptations += 1
        return True, f"owner ({score:.2f})"

    def _try_lock(self):
        if len(self.pending) < ENROLL_CLIPS:
            return
        # Keep the biggest group of clips that sound like one person. Each clip is scored
        # against the average of the OTHER clips (so it can't vouch for itself); the worst
        # one is dropped until all remaining clips pass.
        group = list(self.pending)
        while len(group) >= 2:
            scores = [float(e @ unit(np.mean([g for j, g in enumerate(group) if j != i], axis=0)))
                      for i, e in enumerate(group)]
            worst = int(np.argmin(scores))
            if scores[worst] >= CONSISTENT:
                break
            group.pop(worst)
        self.rejected_during_setup += len(self.pending) - len(group)  # counts across rounds
        if len(group) < ENROLL_CLIPS:  # not enough consistent clips yet: keep learning
            self.pending = group
            return
        self.centroid = unit(np.mean(group, axis=0))
        self.threshold = self._calibrate(group)

    def _calibrate(self, group):
        own = []
        for i, e in enumerate(group):  # how the owner scores against a voiceprint made WITHOUT that clip
            others = unit(np.mean([g for j, g in enumerate(group) if j != i], axis=0))
            own.append(float(e @ others))
        closest_other = max(float(c @ self.centroid) for c in self.cohort)
        # As strict as the owner's own voice allows (strangers can be closer than any
        # reference voice), but never below "closest reference voice + margin".
        threshold = max(closest_other + MARGIN, min(own) - OWNER_SLACK)
        # If that's above the owner's own weakest clip, settle halfway between the two.
        if threshold > min(own) - 0.02:
            threshold = (closest_other + min(own)) / 2
        self.calibration = {"owner_min": min(own), "closest_other": closest_other}
        return float(np.clip(threshold, 0.5, 0.9))


# ---------------------------------------------------------------- simulations

COHORT_VOICES = {"af_alloy": 0, "af_aoede": 1, "af_jessica": 4, "af_kore": 5, "af_nicole": 6, "af_nova": 7,
                 "af_river": 8, "af_sarah": 9, "af_sky": 10, "am_echo": 12, "am_eric": 13, "am_fenrir": 14,
                 "am_liam": 15, "am_onyx": 17, "am_puck": 18, "bf_alice": 20, "bf_isabella": 22, "bf_lily": 23,
                 "bm_daniel": 24, "bm_fable": 25, "bm_lewis": 27}  # none of these are used as test voices
COHORT_TEXT = ["Can you set a reminder for my meeting?", "Open the camera and take a picture.",
               "What time is it in London right now?"]


def make_cohort():
    COHORT_DIR.mkdir(parents=True, exist_ok=True)
    if len(list(COHORT_DIR.glob("*.wav"))) >= len(COHORT_VOICES) * len(COHORT_TEXT):
        return
    k = MODELS / "kokoro-multi-lang-v1_0"
    tts = sherpa_onnx.OfflineTts(sherpa_onnx.OfflineTtsConfig(model=sherpa_onnx.OfflineTtsModelConfig(
        kokoro=sherpa_onnx.OfflineTtsKokoroModelConfig(
            model=str(k / "model.onnx"), voices=str(k / "voices.bin"), tokens=str(k / "tokens.txt"),
            lexicon=str(k / "lexicon-us-en.txt"), dict_dir=str(k / "dict")), num_threads=8)))
    for voice, sid in COHORT_VOICES.items():
        for i, text in enumerate(COHORT_TEXT):
            a = tts.generate(text, sid=sid, speed=1.0)
            sf.write(COHORT_DIR / f"{voice}_{i}.wav", np.array(a.samples, dtype=np.float32), a.sample_rate)


def main():
    make_cohort()
    embed = Embedder()
    cohort = [embed(p) for p in sorted(COHORT_DIR.glob("*.wav"))]
    clips = json.loads((CLIPS / "clips.json").read_text(encoding="utf-8"))
    e = {c["file"]: embed(CLIPS / c["file"]) for c in clips}
    owner = [c["file"] for c in clips if c["voice"] == "af_heart"]
    others = {v: [c["file"] for c in clips if c["voice"] == v] for v in {c["voice"] for c in clips} - {"af_heart"}}
    print(f"cohort: {len(cohort)} clips from {len(COHORT_VOICES)} voices | owner af_heart: {len(owner)} clips | "
          f"test strangers: {', '.join(sorted(others))}\n")

    # A) Normal first use: the owner's first 5 requests teach Sally, then the lock is tested.
    p = VoiceProfile(cohort)
    for f in owner[:5]:
        p.hear(e[f])
    print(f"A) normal setup: locked={p.locked}, threshold {p.threshold:.2f} "
          f"(owner's weakest {p.calibration['owner_min']:.2f}, closest other voice {p.calibration['closest_other']:.2f})")
    accepted = sum(p.hear(e[f])[0] for f in owner[5:])
    print(f"   owner, new sentences: obeyed {accepted}/{len(owner[5:])}")
    for v, fs in sorted(others.items()):
        print(f"   stranger {v:<11} obeyed {sum(p.hear(e[f], owner_present=False)[0] for f in fs)}/{len(fs)}")

    # B) A friend talks during setup: their clips must be thrown out, not learned.
    p = VoiceProfile(cohort)
    sequence = [owner[0], others["am_adam"][0], owner[1], owner[2], others["af_bella"][1], owner[3], owner[4]]
    for f in sequence:
        p.hear(e[f])
    stranger_ok = sum(p.hear(e[f], owner_present=False)[0] for fs in others.values() for f in fs)
    print(f"\nB) friends spoke during setup (am_adam, af_bella): locked={p.locked}, "
          f"clips thrown out={p.rejected_during_setup}, threshold {p.threshold:.2f}")
    print(f"   owner obeyed {sum(p.hear(e[f])[0] for f in owner[5:])}/{len(owner[5:])}, "
          f"strangers obeyed {stranger_ok}/{sum(map(len, others.values()))}")

    # C) Phone locked during setup: nothing is learned from it.
    p = VoiceProfile(cohort)
    for f in others["am_michael"][:3]:
        p.hear(e[f], owner_present=False)
    print(f"\nC) someone talks to a LOCKED phone during setup: clips learned={len(p.pending)} (should be 0)")

    # D) Risk case: a stranger does the WHOLE setup on an unlocked phone.
    p = VoiceProfile(cohort)
    for f in others["af_bella"][:5]:
        p.hear(e[f])
    print(f"\nD) a stranger (af_bella) does the whole setup: she becomes the 'owner' "
          f"(owner af_heart obeyed {sum(p.hear(e[f])[0] for f in owner[5:])}/{len(owner[5:])}). "
          "That's why setup must also show 'Is this you? Tap to confirm' on screen.")


if __name__ == "__main__":
    main()
