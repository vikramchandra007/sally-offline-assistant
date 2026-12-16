package com.sally.assistant

import android.app.KeyguardManager
import android.content.Context
import android.media.AudioFormat
import android.media.AudioRecord
import android.media.MediaRecorder
import android.os.PowerManager
import com.k2fsa.sherpa.onnx.FeatureConfig
import com.k2fsa.sherpa.onnx.KeywordSpotter
import com.k2fsa.sherpa.onnx.KeywordSpotterConfig
import com.k2fsa.sherpa.onnx.OfflineModelConfig
import com.k2fsa.sherpa.onnx.OfflineNemoEncDecCtcModelConfig
import com.k2fsa.sherpa.onnx.OfflineRecognizer
import com.k2fsa.sherpa.onnx.OfflineRecognizerConfig
import com.k2fsa.sherpa.onnx.OnlineModelConfig
import com.k2fsa.sherpa.onnx.OnlineTransducerModelConfig
import com.k2fsa.sherpa.onnx.SileroVadModelConfig
import com.k2fsa.sherpa.onnx.SpeakerEmbeddingExtractor
import com.k2fsa.sherpa.onnx.SpeakerEmbeddingExtractorConfig
import com.k2fsa.sherpa.onnx.Vad
import com.k2fsa.sherpa.onnx.VadModelConfig
import java.io.File
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.util.concurrent.Executors

/** Marks words heard WITHOUT the wake word (in an answer window): they may only answer a question. */
const val VIA_ANSWER = "\u0001"

/**
 * Sally's ears. A chain where each step only runs if the one before passes:
 *   mic -> "Hey Sally" (keyword spotter, always on, cheap)
 *       -> record until you stop talking (Silero voice detector)
 *       -> is it the owner? (TitaNet voice lock, auto-enrolled)
 *       -> speech to text (NVIDIA Parakeet 110M: 99% words, 13x real time on the A70)
 *       -> Sally's brain
 * Sally's own voice never triggers it: listening pauses while she speaks or works.
 */
class Voice(
    private val ctx: Context,
    private val dir: File,
    private val overlay: Overlay,
    private val mouth: Mouth,
    val lock: VoiceLock,
    private val isBusy: () -> Boolean,
    private val onCommand: (String) -> Unit,
) {
    private val rate = 16000
    @Volatile private var running = false
    @Volatile private var injecting = false  // test audio playing: ignore the real mic meanwhile
    private val work = Executors.newSingleThreadExecutor()

    private val kws = KeywordSpotter(config = KeywordSpotterConfig(
        featConfig = FeatureConfig(rate, 80),
        modelConfig = OnlineModelConfig(
            transducer = OnlineTransducerModelConfig(
                encoder = "$dir/kws/encoder-epoch-12-avg-2-chunk-16-left-64.onnx",
                decoder = "$dir/kws/decoder-epoch-12-avg-2-chunk-16-left-64.onnx",
                joiner = "$dir/kws/joiner-epoch-12-avg-2-chunk-16-left-64.onnx",
            ),
            tokens = "$dir/kws/tokens.txt", numThreads = 1,
        ),
        keywordsFile = "$dir/kws/sally_keywords.txt",
    ))
    private var kwsStream = kws.createStream()

    private val vad = Vad(config = VadModelConfig(
        sileroVadModelConfig = SileroVadModelConfig(model = "$dir/silero_vad.onnx", minSilenceDuration = 0.25f,
            minSpeechDuration = 0.2f, maxSpeechDuration = 15f),
        sampleRate = rate, numThreads = 1,
    ))

    private val stt = OfflineRecognizer(config = OfflineRecognizerConfig(
        featConfig = FeatureConfig(rate, 80),
        modelConfig = OfflineModelConfig(
            nemo = OfflineNemoEncDecCtcModelConfig(model = "$dir/parakeet/model.int8.onnx"),
            tokens = "$dir/parakeet/tokens.txt", numThreads = 2,
        ),
    ))

    private val speaker = SpeakerEmbeddingExtractor(config = SpeakerEmbeddingExtractorConfig(
        model = "$dir/${VoiceLock.MODEL_FILE}", numThreads = 2))   // ERes2Net (better than TitaNet-Small in tests)

    // --- listening state ---
    private enum class State { WAITING, HEARING, PROCESSING }
    @Volatile private var state = State.WAITING
    private val preroll = ArrayDeque<FloatArray>()   // the last ~1.5 s, so the wake word is included
    private val heard = mutableListOf<FloatArray>()
    private var hearStart = 0L
    private var speechStarted = false
    private var silenceMs = 0
    // After Sally asks a yes/no question, the next words are heard WITHOUT "Hey Sally".
    @Volatile private var expectAnswer = false
    @Volatile private var answerAfter = 0L
    private var answerMode = false

    @Volatile private var answerWindowMs = 6_000L

    @Volatile private var answerStrict = true
    /** Sally just said "Yes?" after a bare "Hey Sally": the next words are the request itself. */
    @Volatile private var commandFollowUp = false
    /** The first part of a request that was cut off ("I want you to open"), waiting for the rest. */
    @Volatile private var continuation: String? = null

    /** "Open what?" if a request clearly stops mid-sentence; null if it's complete. */
    private fun unfinished(text: String): String? {
        val t = text.lowercase().trim().trimEnd('.', ',', '!', '?', ' ')
        Regex("\\b(open|play|call|text|message|show me|show|search for|search|find|send|tell|look up|go to|navigate to|turn on|turn off|set)$")
            .find(t)?.let { m ->
                val verb = m.value.replaceFirstChar { it.uppercase() }
                return if (m.value in setOf("call", "text", "message", "tell")) "$verb who?" else "$verb what?"
            }
        if (Regex("\\b(to|the|a|an|my|and|for|on|in|at|with|about|of|then)$").containsMatchIn(t)) return "Go on?"
        return null
    }
    /** Right after Sally answered: a follow-up may come without "Hey Sally", if it sounds like the owner. */
    @Volatile private var conversationFollowUp = false
    private var wakeClip: FloatArray? = null

    /** After Sally answers a spoken request: a few seconds to follow up without "Hey Sally". */
    fun listenForFollowUp() {
        conversationFollowUp = true
        listenForAnswer(6_000, strict = false)
    }

    fun listenForAnswer(windowMs: Long = 6_000, strict: Boolean = true) {
        answerWindowMs = windowMs
        answerStrict = strict
        answerAfter = System.currentTimeMillis() + 400
        expectAnswer = true
    }

    fun start() {
        running = true
        Thread({ micLoop() }, "sally-mic").start()
        SallyLog.add("Listening for \"Hey Sally\" (${lock.status})")
    }

    fun stop() { running = false }

    private fun micLoop() {
        val min = AudioRecord.getMinBufferSize(rate, AudioFormat.CHANNEL_IN_MONO, AudioFormat.ENCODING_PCM_16BIT)
        val rec = AudioRecord(MediaRecorder.AudioSource.VOICE_RECOGNITION, rate, AudioFormat.CHANNEL_IN_MONO,
            AudioFormat.ENCODING_PCM_16BIT, maxOf(min, rate))
        rec.startRecording()
        val buf = ShortArray(rate / 10) // 0.1 s
        while (running) {
            val n = rec.read(buf, 0, buf.size)
            if (n > 0 && !injecting) feed(FloatArray(n) { buf[it] / 32768f })
        }
        rec.stop(); rec.release()
    }

    /** For testing from the PC: play a 16 kHz mono 16-bit WAV into the pipeline as if it came from the mic. */
    fun inject(wav: File) = Thread {
        val bytes = wav.readBytes()
        val dataAt = (12 until bytes.size - 8).first { String(bytes, it, 4) == "data" } + 8
        val pcm = ByteBuffer.wrap(bytes, dataAt, bytes.size - dataAt).order(ByteOrder.LITTLE_ENDIAN).asShortBuffer()
        val all = FloatArray(pcm.remaining()) { pcm.get() / 32768f }
        SallyLog.add("Test audio: ${wav.name} (%.1f s)".format(all.size / rate.toFloat()))
        val silence = FloatArray(rate / 10)
        injecting = true
        try {
            repeat(5) { feed(silence); Thread.sleep(100) } // a little quiet first
            for (i in all.indices step rate / 10) {
                feed(all.copyOfRange(i, minOf(i + rate / 10, all.size)))
                Thread.sleep(100) // real time, like a microphone
            }
            repeat(15) { feed(silence); Thread.sleep(100) } // 1.5 s of quiet after the speech
        } finally {
            injecting = false
        }
    }.start()

    @Synchronized
    private fun feed(chunk: FloatArray) {
        when (state) {
            State.WAITING -> {
                preroll.addLast(chunk)
                while (preroll.size > 15) preroll.removeFirst()
                if (mouth.speaking || isBusy()) return               // never wake on Sally's own voice
                if (expectAnswer && System.currentTimeMillis() > answerAfter) {
                    expectAnswer = false
                    state = State.HEARING
                    answerMode = true
                    heard.clear()                                      // not Sally's own last words
                    hearStart = System.currentTimeMillis(); speechStarted = false; silenceMs = 0
                    vad.reset()
                    if (answerWindowMs <= 6_000) overlay.show(Mood.CONFIRM, "Listening for your answer…")
                    quietOthers(true)                                  // so Sally hears you, not the music
                    SallyLog.add("Listening for your answer (no wake word needed)")
                    return
                }
                kwsStream.acceptWaveform(chunk, rate)
                while (kws.isReady(kwsStream)) kws.decode(kwsStream)
                if (kws.getResult(kwsStream).keyword.isNotEmpty()) {
                    kws.reset(kwsStream)
                    kwsStream.release(); kwsStream = kws.createStream()
                    state = State.HEARING
                    answerMode = false
                    heard.clear(); heard.addAll(preroll)
                    wakeClip = concat(preroll.toList())          // "Hey Sally" itself: what the voice lock checks
                    hearStart = System.currentTimeMillis(); speechStarted = false; silenceMs = 0
                    vad.reset()
                    overlay.show(Mood.LISTENING, "Listening…")
                    SallyLog.add("Heard \"Hey Sally\"")
                }
            }
            State.HEARING -> {
                heard.add(chunk)
                var i = 0
                while (i + 512 <= chunk.size) { vad.acceptWaveform(chunk.copyOfRange(i, i + 512)); i += 512 }
                vad.clear()
                if (vad.isSpeechDetected()) { speechStarted = true; silenceMs = 0 } else if (speechStarted) silenceMs += 100
                val elapsed = System.currentTimeMillis() - hearStart
                // Done when: you stopped talking, or 10 s passed, or nothing more was said
                // (the request may have come in the same breath as "Hey Sally").
                if (answerMode && !speechStarted && elapsed > answerWindowMs) {   // no answer: stop listening quietly
                    state = State.WAITING
                    answerMode = false
                    overlay.hide()
                    quietOthers(false)
                    SallyLog.add("No answer heard")
                    return
                }
                // (After "Hey Sally", wait up to 5 s for the request to START: people pause.)
                // (Short pauses mid-sentence are normal: 1.3 s of silence ends a request, not 0.8 s.)
                if ((speechStarted && silenceMs >= 1300) || elapsed > 12_000 || (!answerMode && !speechStarted && elapsed > 5_000)) {
                    state = State.PROCESSING
                    val audio = concat(heard)
                    val isAnswer = answerMode
                    answerMode = false
                    if (isAnswer) quietOthers(false)
                    work.execute { process(audio, isAnswer) }
                }
            }
            State.PROCESSING -> Unit
        }
    }

    private fun process(audio: FloatArray, isAnswer: Boolean = false) {
        try {
            val t0 = System.currentTimeMillis()
            // 1. Is it the owner? (Short answers are checked but never learned from.)
            // Voiceprints of the "Hey Sally" part (compared with "Hey Sally"s) and, for a long enough
            // request, of the whole request (compared with whole requests: the most reliable check).
            fun embed(x: FloatArray): FloatArray {
                val s = speaker.createStream()
                s.acceptWaveform(x, rate); s.inputFinished()
                return speaker.compute(s).also { s.release() }
            }
            val wakePart = if (!isAnswer) wakeClip else null
            wakeClip = null
            val wakeEmb = embed(wakePart ?: audio)
            val fullEmb = if (wakePart != null && audio.size >= rate * VoiceLock.FULL_SECONDS) embed(audio) else null
            val before = lock.learned
            val present = ownerPresent()
            val conversation = isAnswer && conversationFollowUp
            val (obey, note) = lock.hear(wakeEmb, fullEmb, present, learn = !isAnswer, slack = if (conversation) 0.1f else 0f)
            SallyLog.add("Voice lock: $note")
            if (!obey && !isAnswer) {
                val tip = if (present) "Sorry, I didn't recognize your voice. Try again a bit closer to the phone."
                else "Sorry, I didn't recognize your voice. Unlock the phone and try again."
                overlay.show(Mood.FAILED, tip)
                mouth.speak(tip)
                return
            }
            // Tell the user how learning their voice is going.
            if (!isAnswer && lock.enabled && before < VoiceLock.ENROLL) {
                when {
                    lock.locked -> { overlay.show(Mood.DONE, "Got it, I know your voice now."); mouth.speak("Got it, I know your voice now.") }
                    !present -> mouth.speak("Unlock the phone so I can learn your voice.")
                    lock.learned > before -> overlay.show(Mood.LISTENING, "Learning your voice: ${lock.learned} of ${VoiceLock.ENROLL}")
                }
            }
            // 2. Speech to text.
            val st = stt.createStream()
            st.acceptWaveform(audio, rate)
            stt.decode(st)
            val raw = stt.getResult(st).text
            st.release()
            val text = raw.replace(Regex("^\\W*(hey|hi|hay|a|okay)?\\W*(sally|sali|sale|sal)\\W*", RegexOption.IGNORE_CASE), "").trim()
            SallyLog.add("Heard: \"$raw\" (${System.currentTimeMillis() - t0} ms)")
            val wasFollowUp = commandFollowUp || (conversation && obey)   // these ARE requests, not just answers
            commandFollowUp = false
            conversationFollowUp = false
            if (text.isEmpty()) {
                // Only "Hey Sally" (people pause to wait for the assistant): answer "Yes?" and listen
                // for the command, with no second wake word. The owner was just checked on "Hey Sally".
                if (!isAnswer && obey) {
                    SallyLog.add("Only \"Hey Sally\" heard: asking \"Yes?\" and listening for the request")
                    overlay.show(Mood.LISTENING, "Yes?")
                    mouth.speak("Yes?")
                    commandFollowUp = true
                    listenForAnswer(7_000, strict = false)
                } else overlay.show(Mood.FAILED, "I didn't catch that.")
                return
            }
            // Heard without "Hey Sally": marked, so it can only ever count as an ANSWER (music lyrics
            // in the room once became a request: "Today"). The exception: the request right after
            // Sally's own "Yes?", which IS the command the user woke her for.
            fun mark(t: String) = (if (isAnswer && !wasFollowUp) VIA_ANSWER else "") + t.replaceFirstChar { it.uppercase() }
            if (conversation && !obey) {
                SallyLog.add("  follow-up ignored: didn't sound like you")
                return
            }
            if (!obey && isAnswer && !answerStrict) {
                // Pointer moves and number picks are too short for the voice lock to judge, and only
                // follow a request the owner just made: accept them.
                onCommand(mark(text))
                return
            }
            if (!obey) {
                // A "no" is always safe (it only cancels). A "yes" must be provably the owner.
                // (A short "no" is often transcribed as "now".)
                if (Regex("^(no|nope|nah|don'?t|do not|cancel|stop|never ?mind|wait|not now)\\b|^now\\W*$", RegexOption.IGNORE_CASE)
                        .containsMatchIn(text)) {
                    onCommand(mark(text))
                } else {
                    val tip = "I couldn't tell it was you. Say it again, starting with Hey Sally."
                    overlay.show(Mood.CONFIRM, tip)
                    SallyLog.add("Sally: $tip")
                    mouth.speak(tip)
                }
                return
            }
            // A request cut off mid-sentence ("I want you to open"): ASK for the rest ("Open what?")
            // and join it on, instead of guessing (the brain once opened Wi-Fi settings for it).
            val joined = continuation?.let { "$it $text" } ?: text
            continuation = null
            if (!isAnswer || wasFollowUp) unfinished(joined)?.let { question ->
                continuation = joined
                SallyLog.add("Unfinished request \"$joined\": asking \"$question\"")
                overlay.show(Mood.LISTENING, question)
                mouth.speak(question)
                commandFollowUp = true
                listenForAnswer(8_000, strict = false)
                return
            }
            onCommand(mark(joined))
        } catch (e: Exception) {
            SallyLog.add("Voice error: ${e.message}")
        } finally {
            state = State.WAITING
        }
    }

    private var focus: android.media.AudioFocusRequest? = null

    /** While listening for an answer, other apps lower their volume (or pause), then come back. */
    private fun quietOthers(on: Boolean) {
        val am = ctx.getSystemService(android.media.AudioManager::class.java)
        if (on && focus == null) {
            focus = android.media.AudioFocusRequest.Builder(android.media.AudioManager.AUDIOFOCUS_GAIN_TRANSIENT_MAY_DUCK)
                .setAudioAttributes(android.media.AudioAttributes.Builder()
                    .setUsage(android.media.AudioAttributes.USAGE_ASSISTANT).build()).build()
                .also { am.requestAudioFocus(it) }
        } else if (!on) {
            focus?.let { am.abandonAudioFocusRequest(it) }
            focus = null
        }
    }

    /** The owner is holding the phone: screen on and unlocked. */
    private fun ownerPresent(): Boolean =
        ctx.getSystemService(PowerManager::class.java).isInteractive &&
            !ctx.getSystemService(KeyguardManager::class.java).isKeyguardLocked

    private fun concat(parts: List<FloatArray>): FloatArray {
        val out = FloatArray(parts.sumOf { it.size })
        var o = 0
        for (p in parts) { p.copyInto(out, o); o += p.size }
        return out
    }
}
