# Sally

Sally is a voice assistant that runs entirely offline on a Samsung Galaxy A70, a 2019 phone with a Snapdragon 675 and 6 GB of RAM. You say "Hey Sally, ...". It checks that it is your voice, works out what you want, does it visibly on the screen and answers out loud. Nothing leaves the phone.

The "brain" is Liquid AI's LFM2.5-1.2B-Instruct. It was fine-tuned with LoRA in six rounds to:
- call phone tools
- say no when it can't help
- use what it finds on the phone instead of making details up
- move through app screens

It runs as a 4-bit GGUF file under llama.cpp on the phone's CPU. Speech recognition, the wake word, the voice lock and the speech output run on the phone too, with sherpa-onnx.

- `training/`: building the data, fine-tuning and testing the model (Python, PyTorch, Unsloth, TRL)
- `android/`: the app (Kotlin)

## How it works

```text
mic --> "Hey Sally"? --> record until you stop --> your voice? --> speech to text --> the model
        keyword spotter   Silero VAD                ERes2Net        Parakeet 110M     LFM2.5 1.2B, llama.cpp
                                                                                           |
spoken reply <-- action on the screen <-- checks: real tool? details grounded? right person's address?
Kokoro            under a coloured glow      (and a memory search before every request)
```

Routing:
- Skills: Clear phone tasks, like Wi-Fi, Bluetooth, timers or "open YouTube and play ...", go to skills. These are plain Kotlin code (`Skills.kt`) that act through Android's Accessibility service, then check that the task really worked: the switch changed, or the right song is playing.
- The model: Everything else goes to the model. It can call 7 phone tools (flashlight on and off, email, contact, calendar event, map, Wi-Fi settings) and the memory tools (remember, recall, forget). It can also hand a task to screen control (`operate_phone`) or simply answer.
- Screen control: For tasks no skill covers, the model sees the screen as a list of elements, built the same way as in training (`training/nav_format.py`). It picks one action at a time: tap, type_text, scroll, go_back, open_app, finish or give_up.
- Everything happens on screen: Every action is done in the open, under a glow that shows what Sally is doing:

  | Colour | State |
  |---|---|
  | blue | listening |
  | purple | thinking |
  | orange | acting |
  | yellow | waiting for your yes or no |
  | green | done |
  | red | failed |

  There is always a Stop button. Emails and messages open filled in, and Sally asks "Should I send it?" before pressing Send. Any button that would commit you to something you didn't ask for (Subscribe, Install, Buy, Delete) needs your OK first.

### Not making things up

Four layers, each catching what the one before misses:

1. Search: Before every request, the app searches its memory, contacts, calendar and app list, and puts the best matches in the prompt. The section is there even when the search found nothing.
2. Recall: The model can search memory itself with `recall`.
3. Habits from training: Use relevant information exactly, ignore unrelated information, and ask when nothing was found.
4. Code checks: Before any action runs, code (`training/grounding.py`, `Grounding.kt`) checks that:
   - the tool exists
   - every email address and phone number appeared in what you said, in the search results or in an earlier result
   - an address saved for one person is not being used for someone else

The fourth layer is code, not AI. It blocked every real invention seen in testing:
- a made-up `calculate_percentage` tool (v1)
- a phone number written with X's (v3)
- `manager@example.com` (v4)

## Training

The base model is `LiquidAI/LFM2.5-1.2B-Instruct`, fine-tuned with LoRA (rank 16) using Unsloth and TRL on an RTX 5070 Ti: 2 epochs, learning rate 2e-4, batch size 4. Each version added data for a problem found in the one before:

| Version | Added | Result on held-out tests |
|---|---|---|
| v1 | Google's mobile-actions dataset (about 9.6k examples, 7 tools) | Exact calls 81 % → 92 % (100 tests). But it invented an action for all 18 requests it could not do: every training example had a tool call. |
| v2 | 2,438 examples of saying no: 1,500 with the needed tool removed, 411 impossible requests, 527 chat | Invented an action for 1 of 18. Declined 100 of 100. |
| v3 | Memory, handing off to screen control, follow-ups, saying when an action failed | 54 % → 96 % on 232 skill tests |
| v4 | Its name and identity, contacts without made-up details | 96 % on 256. But for new phrasings like "Shoot my manager an email" it sometimes invented an address. |
| v5 | Search results in about 60 % of prompts | 96 % on 316. Actions with an invented email or number: 14 → 0. When the search finds nothing it asks instead of guessing, 17 of 20. |
| v6 | 12,000 screen-navigation steps from AndroidControl, 150 `give_up` examples, 588 fixes for v5 habits | 98 % on 316. Navigation steps right: 10 % → 58 %. |

The v6 run used 27,283 examples: 3,412 steps over 2 epochs, 1 h 44 min, at most 3.9 GB of graphics memory.

### Screen navigation (v6)

1,000 held-out steps from AndroidControl's official test split (`training/test_nav.py`). A step counts as right when both the action and its target are right: the element, the text, the direction or the app.

| Action (steps) | v5: right action / right step | v6: right action / right step |
|---|---|---|
| All (1,000) | 44 % / 10 % | 79 % / 58 % |
| tap (509) | 68 % / 8 % | 85 % / 53 % |
| open_app (148) | 51 % / 28 % | 94 % / 75 % |
| scroll (112) | 15 % / 11 % | 64 % / 64 % |
| finish (88) | 1 % / 1 % | 61 % / 61 % |
| go_back (85) | 6 % / 6 % | 45 % / 45 % |
| type_text (58) | 2 % / 0 % | 90 % / 55 % |

Other checks:
- A70 screens: On 11 hand-made steps copied from the A70's own Settings screens, v6 got 9 right (v5 got none).
- Phone file: The 4-bit file scores close to the full model: 57.7 % against 59.0 % right steps on 300 steps.
- Thinking first: A small pilot tested writing a one-line thought before each action. It scored lower (47 % against 49 % on 500 steps) and cost about 8 more tokens per step, so v6 answers with the action only.

## On the phone

Measured on the A70:

- Model speed: The model (Q4_0, 696 MB) reads the prompt at 74 tokens/s and writes at 12 to 16 tokens/s. Q4_0 beat Q4_K_M here because llama.cpp has ARM dot-product kernels for it.
- Prompt cache: llama-server runs with `-t 2 -tb 8 -ub 64 -np 1`. LFM2 is a hybrid model with convolution layers, so llama.cpp can only rewind its prompt cache to saved checkpoints. With these settings, each request after the first re-reads about 70 tokens instead of about 500. That brings a request down from 7 to 8 s to 1.9 to 3.7 s.
- End to end: From a spoken request to the finished action takes about 3.3 to 4 s.
- Speech to text: NVIDIA Parakeet TDT-CTC 110M (int8): 99.1 % of words right on 48 test commands, 13 times faster than real time.
- Wake word: "Hey Sally" was caught 12 of 12 times, with no false alarms on 44 other phrases, including "Hey Siri", "Hey Sarah" and "Hello".
- Voice lock: 3D-Speaker ERes2Net learns your voice from your first 5 requests. On the test voices it let in 0 of 45 other voices and 0 of 9 look-alikes, and accepted 9 of 12 owner clips (the misses were the noisy and echo clips). EER 2.2 %.
- Spoken replies: Kokoro with the af_heart voice runs at about half of real-time speed on this phone. So fixed replies are made ahead of time and cached, and long replies are spoken sentence by sentence.
- Tests: A typed demo through adb (`android/scripts/app_demo.py`) got 10 of 10 requests right. The unit test `SkillsParseTest` runs 99 phrasings through the skill matcher on a PC, and all 99 pass.

The voice tests used synthetic speech (Kokoro voices) fed in as if from the microphone, with added noise and echo for the voice-lock test. A real voice in a noisy room is still to be tested.

## Building the app

Requirements:
- JDK 17, Android SDK 35 and Gradle 8.11.1 (the project uses AGP 8.7.3 and Kotlin 2.0.21)
- an arm64 phone with Android 11 or newer

### 1. Add the native libraries

They are not in this repo because of their size. Put them in `android/app/src/main/jniLibs/arm64-v8a/`:

- From the Android arm64 build of llama.cpp release b12023:
  - `llama-server`, renamed to `libllamaserver.so`
  - `libllama.so`, `libllama-common.so`, `libllama-server-impl.so`, `libmtmd.so`, `libggml.so`, `libggml-base.so`
  - the `libggml-cpu-android_armv8.*.so` files

  Android only unpacks files named `lib*.so`, which is why the server is renamed. The app starts it as a separate process on `127.0.0.1:8080`.
- From sherpa-onnx v1.13.8's Android package (`sherpa-onnx-v1.13.8-android.tar.bz2`): `libsherpa-onnx-jni.so` and `libonnxruntime.so`.

### 2. Build and install

```powershell
cd android
gradle assembleDebug
adb install -r app\build\outputs\apk\debug\app-debug.apk
adb shell appops set com.sally.assistant SYSTEM_ALERT_WINDOW allow
adb shell pm grant com.sally.assistant android.permission.RECORD_AUDIO
```

### 3. Copy the models

The models live in the app's private storage. Push each one to `/data/local/tmp` with adb, then copy it in with `adb shell run-as com.sally.assistant cp ...`. Copied this way, they survive reinstalls of the same debug build. The layout is:

```text
files/models/sally.gguf                           the fine-tuned model, Q4_0
files/models/navigator.ok                         an empty file; turns screen navigation on
files/voice/kws/                                  sherpa-onnx keyword spotter (zipformer gigaspeech 3.3M), plus android/sally_keywords.txt
files/voice/silero_vad.onnx                       voice activity detector
files/voice/parakeet/                             Parakeet TDT-CTC 110M: model.int8.onnx, tokens.txt
files/voice/3dspeaker_eres2net_en_voxceleb.onnx   voice lock
files/voice/kokoro/                               Kokoro v1.0, for speech output
```

### 4. Set up the phone

Turn on three switches by hand; the app has a button for each:
- Accessibility → Installed services → Sally screen control
- Allow changing settings
- Allow Do Not Disturb

Then teach it your voice:
1. Open Sally and tap Reset voice.
2. With the phone unlocked, say 5 requests that start with "Hey Sally".
3. After the 5th, the voice lock knows your voice.

### Testing from a PC

- `gradle testDebugUnitTest` runs `SkillsParseTest`.
- `android/scripts/app_demo.py` sends typed requests through adb.
- `android/scripts/voice_demo.py` plays generated speech into the app as if it came from the microphone.
- `adb logcat -s Sally` shows the log.

The scripts look for adb in `training/tools/platform-tools/`, or in the `ADB` environment variable.

## Training it yourself

Install (CUDA 13.0 build of PyTorch; `constraints.txt` stops other installs from replacing it with a CPU-only one):

```powershell
cd training
python -m venv .venv
.venv\Scripts\python.exe -m pip install --index-url https://download.pytorch.org/whl/cu130 "torch==2.14.1+cu130" "torchvision==0.29.1+cu130" "xformers==0.0.35"
.venv\Scripts\python.exe -m pip install --index-url https://download.pytorch.org/whl/cu130 --extra-index-url https://pypi.org/simple -c constraints.txt unsloth unsloth_zoo
.venv\Scripts\Activate.ps1
```

Build the data:

```powershell
python build_no_call_data.py      # v2: saying no
python build_v3_data.py           # skills, memory, names, search results -> data/v5_train.jsonl, data/v5_eval.jsonl
python build_nav_data.py          # v6: downloads AndroidControl (~865 MB, no screenshots) and builds navigation steps
python build_v6_extra.py          # v6: fixes for v5 habits
```

Train and test:

```powershell
python train.py --output outputs/lfm25-mobile-actions-v6 --checkpointing on --save-steps 300 --extra-data data/v5_train.jsonl data/v6_extra_train.jsonl data/v6_nav_train.jsonl
python test_skills.py --models outputs/lfm25-mobile-actions-v6/merged --tests data/v5_eval.jsonl
python test_nav.py --models outputs/lfm25-mobile-actions-v6/merged
python test_out_of_scope.py --models outputs/lfm25-mobile-actions-v6/merged
python evaluate.py --model outputs/lfm25-mobile-actions-v6/merged --limit 100
```

To make the phone file:
1. Convert the merged model with llama.cpp's `convert_hf_to_gguf.py` (`--outtype f16`).
2. Quantize it with `llama-quantize ... Q4_0`.

`after_train_v6.sh` runs the tests, the conversion and a check of the phone file one after another.

## Layout

```text
training/common.py              loads google/mobile-actions and formats it like Liquid's chat template
training/train.py               LoRA fine-tune (Unsloth + TRL); saves the adapter and a merged model
training/build_no_call_data.py  examples where the right answer is not a tool call
training/build_v3_data.py       skills, memory, names, contacts, search results, held-out tests
training/build_nav_data.py      AndroidControl -> navigation steps
training/build_v6_extra.py      fixes for v5 habits
training/build_a70_smoke.py     11 hand-made navigation steps on A70-style screens
training/nav_format.py          the navigation prompt; the app builds exactly the same text
training/evaluate.py            right function / exact arguments on held-out examples
training/test_skills.py         held-out skill tests, per skill (GPU model or GGUF through llama-server)
training/test_nav.py            navigation tests
training/test_out_of_scope.py   requests no tool can handle, and near-misses
training/grounding.py           the code checks that block made-up tools, emails and numbers
training/sally_agent.py         the whole loop on a real phone from a PC, used before the app existed
training/voice_lock.py          the voice lock with automatic enrollment, plus simulations
training/voice_test.py          voice parts measured on the phone
training/phone_latency.py       request-by-request delay on the phone
training/*.sh                   the thought pilot, all v6 tests, and the after-training chain
android/app/src/main/java/com/sally/assistant/   the app (see below)
android/app/src/main/java/com/k2fsa/sherpa/onnx/ sherpa-onnx's Kotlin API (Apache-2.0, unchanged)
android/app/src/main/assets/    tool lists generated from the training code, and reference voiceprints for the voice lock
android/app/src/test/           SkillsParseTest
android/scripts/                PC-side test scripts (adb)
android/test_audio/             synthetic test requests (Kokoro voices)
```

The app's main files:

| File | What it does |
|---|---|
| `SallyService.kt` | Always-on foreground service; starts the model and the voice parts, runs one request at a time |
| `LlamaServer.kt` | Starts llama-server and talks to it |
| `Agent.kt` | The loop: search → model → checks → action → reply, with the prompt built exactly as in training |
| `ToolCalls.kt` | Reads and writes LFM2's tool-call format |
| `Grounding.kt` | Blocks made-up tools, emails and numbers, and addresses used for the wrong person |
| `Memory.kt` | Saved facts and keyword search |
| `Actions.kt` | Intents for Maps, Gmail, Contacts, Calendar and Wi-Fi, plus the flashlight |
| `Skills.kt` | Screen-control skills: understanding the request (including spoken numbers), doing it and checking it |
| `Navigator.kt` | The v6 step loop for tasks no skill covers |
| `Picker.kt` | Finding things by name, search-and-pick, outcome checks, numbered labels |
| `SallyAccessibility.kt` | Accessibility service: reads windows, taps, types, scrolls |
| `ScreenEyes.kt` | Screenshots and on-device text recognition (ML Kit) |
| `NowPlaying.kt` | What is playing, to check that the right song started |
| `Voice.kt` | Microphone loop: wake word → voice detector → voice lock → speech to text |
| `VoiceLock.kt` | Automatic voice enrollment (port of `training/voice_lock.py`) |
| `Mouth.kt` | Kokoro speech; fixed replies cached on disk |
| `Overlay.kt` | The glow and the Stop banner |
| `ConversationLog.kt` | Timestamped chat record, for "what did we talk about yesterday?" |
| `MainActivity.kt` | On/off, voice status, permission buttons, Reset voice, typed requests, live log |

## Limitations

- Slow navigation: The first real run, finding the Android version in Settings, took 5 steps and 88 s, at 12 to 19 s per step. Most of that time goes to reading the screen's element list.
- Limited testing: It was tested on one phone, in English, and mostly with synthetic voices.
- Untested final step: The last step, Sally pressing Send or placing a call after you say yes, was not tested end to end, because testing it would really send.
- Open service: The service accepts commands over adb for testing, so other apps on the phone could send it commands too. It is meant for a spare phone.

## Credits

- LFM2.5-1.2B-Instruct by Liquid AI. The fine-tuned weights are not in this repo.
- Training data: Google's mobile-actions dataset, and AndroidControl (Google, Apache-2.0).
- llama.cpp (MIT) and sherpa-onnx (Apache-2.0, license in `android/sherpa-LICENSE.txt`).
- Models: NVIDIA Parakeet TDT-CTC 110M, Kokoro (Apache-2.0), Silero VAD (MIT) and 3D-Speaker ERes2Net.
- ML Kit text recognition.
- Unsloth and TRL.
