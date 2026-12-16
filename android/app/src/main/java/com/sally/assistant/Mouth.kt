package com.sally.assistant

import android.media.AudioAttributes
import android.media.AudioFormat
import android.media.AudioTrack
import com.k2fsa.sherpa.onnx.OfflineTts
import com.k2fsa.sherpa.onnx.OfflineTtsConfig
import com.k2fsa.sherpa.onnx.OfflineTtsKokoroModelConfig
import com.k2fsa.sherpa.onnx.OfflineTtsModelConfig
import java.io.File
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.security.MessageDigest
import java.util.concurrent.Executors

/**
 * Sally's voice: Kokoro af_heart (speaker 3), via sherpa-onnx v1.13.8, which falls back to
 * espeak for unknown words so names get spoken. On the A70 Kokoro is ~2x slower than real
 * time, so fixed replies are made once and cached on disk: they play instantly.
 */
class Mouth(private val dir: File, cacheDir: File) {
    private val queued = java.util.concurrent.atomic.AtomicInteger(0)    // replies waiting to be made
    private val playing = java.util.concurrent.atomic.AtomicInteger(0)   // sentences made, waiting to play / playing
    @Volatile private var making = false                                  // Kokoro is generating right now
    private val player = Executors.newSingleThreadExecutor()

    /** True from the moment a reply is queued until its last sentence has played (the mic ignores Sally's own voice). */
    val speaking: Boolean get() = queued.get() > 0 || making || playing.get() > 0

    /**
     * Wait (up to [maxMs]) while speech is being MADE. Making it uses the same 2 fast cores as the
     * brain (both at once: one brain request took 23 s instead of 4). Playing it costs ~nothing.
     */
    fun waitIdle(maxMs: Long) {
        val end = System.currentTimeMillis() + maxMs
        while ((queued.get() > 0 || making) && System.currentTimeMillis() < end) Thread.sleep(100)
    }
    private val cache = File(cacheDir, "tts_cache").apply { mkdirs() }
    private val queue = Executors.newSingleThreadExecutor()
    private val tts: OfflineTts = OfflineTts(config = OfflineTtsConfig(
        model = OfflineTtsModelConfig(
            kokoro = OfflineTtsKokoroModelConfig(
                model = "$dir/model.onnx", voices = "$dir/voices.bin", tokens = "$dir/tokens.txt",
                dataDir = "$dir/espeak-ng-data", lexicon = "$dir/lexicon-us-en.txt", dictDir = "$dir/dict",
            ),
            numThreads = 2, // the A70's 2 fast cores: measured fastest
        ),
        maxNumSentences = 1,
    ))
    private val sampleRate = tts.sampleRate()

    /**
     * Speak in order (one reply after another), without blocking the caller. A long reply is made
     * sentence by sentence and each plays as soon as it's ready, while the next one is being made.
     * Pre-made fixed replies play whole, straight from the cache.
     */
    fun speak(text: String) {
        if (text.isBlank()) return
        queued.incrementAndGet()
        queue.execute {
            try {
                val parts = if (cacheFile(text).exists()) listOf(text)
                else text.split(Regex("(?<=[.!?])\\s+")).map { it.trim() }.filter { it.isNotEmpty() }
                for (p in parts) {
                    making = true
                    val audio = try { audioFor(p) } finally { making = false }
                    playing.incrementAndGet()
                    player.execute { try { play(audio) } finally { playing.decrementAndGet() } }
                }
            } catch (e: Exception) {
                SallyLog.add("Voice error: ${e.message}")
            } finally {
                queued.decrementAndGet()
            }
        }
    }

    /** Make the fixed replies ahead of time, in the background. */
    fun prepare(phrases: List<String>) = queue.execute {
        val t0 = System.currentTimeMillis()
        var made = 0
        for (p in phrases) if (!cacheFile(p).exists()) { audioFor(p); made++ }
        if (made > 0) SallyLog.add("Voice: pre-made $made fixed replies in ${(System.currentTimeMillis() - t0) / 1000} s")
    }

    private fun audioFor(text: String): FloatArray {
        val f = cacheFile(text)
        if (f.exists()) return ByteBuffer.wrap(f.readBytes()).order(ByteOrder.LITTLE_ENDIAN).asFloatBuffer().let { b -> FloatArray(b.remaining()).also { b.get(it) } }
        val samples = tts.generate(text, sid = 3, speed = 1.0f).samples
        if (text.length < 120) { // cache short replies (fixed ones repeat)
            val bb = ByteBuffer.allocate(samples.size * 4).order(ByteOrder.LITTLE_ENDIAN)
            bb.asFloatBuffer().put(samples)
            f.writeBytes(bb.array())
        }
        return samples
    }

    private fun cacheFile(text: String): File {
        val h = MessageDigest.getInstance("MD5").digest(text.toByteArray()).joinToString("") { "%02x".format(it) }
        return File(cache, "$h.f32")
    }

    private fun play(samples: FloatArray) {
        if (samples.isEmpty()) return
        val track = AudioTrack.Builder()
            .setAudioAttributes(AudioAttributes.Builder().setUsage(AudioAttributes.USAGE_ASSISTANT)
                .setContentType(AudioAttributes.CONTENT_TYPE_SPEECH).build())
            .setAudioFormat(AudioFormat.Builder().setEncoding(AudioFormat.ENCODING_PCM_FLOAT)
                .setSampleRate(sampleRate).setChannelMask(AudioFormat.CHANNEL_OUT_MONO).build())
            .setBufferSizeInBytes(samples.size * 4)
            .setTransferMode(AudioTrack.MODE_STATIC)
            .build()
        track.write(samples, 0, samples.size, AudioTrack.WRITE_BLOCKING)
        track.play()
        Thread.sleep(samples.size * 1000L / sampleRate + 150)
        track.release()
    }
}
