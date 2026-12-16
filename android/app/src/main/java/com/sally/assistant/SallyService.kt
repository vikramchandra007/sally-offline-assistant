package com.sally.assistant

import android.app.Notification
import android.app.NotificationChannel
import android.app.NotificationManager
import android.app.PendingIntent
import android.app.Service
import android.content.Intent
import android.os.IBinder
import java.util.concurrent.Executors

/**
 * Sally's always-on service: owns the brain (llama-server), the agent loop and the overlay.
 * Android requires a permanent notification for this; it has a "Stop listening" button.
 *
 * Commands for testing from the PC:
 *   adb shell am start-foreground-service -n com.sally.assistant/.SallyService \
 *       -a com.sally.COMMAND --es text "Turn on the flashlight."
 */
class SallyService : Service() {
    companion object {
        const val ACTION_COMMAND = "com.sally.COMMAND"
        const val ACTION_STOP = "com.sally.STOP"
        const val ACTION_INJECT = "com.sally.INJECT_AUDIO"   // test: --es path /data/local/tmp/x.wav
        const val ACTION_RESET_VOICE = "com.sally.RESET_VOICE"
        const val ACTION_EYES = "com.sally.EYES"            // from CaptureActivity: the screen-capture OK
        @Volatile var running = false
        @Volatile var ready = false
        @Volatile var voiceStatus = "voice: not started"
    }

    private lateinit var llm: LlamaServer
    private lateinit var memory: Memory
    private lateinit var overlay: Overlay
    private lateinit var agent: Agent
    private lateinit var eyes: ScreenEyes
    private lateinit var skills: Skills
    private lateinit var chats: ConversationLog
    private val timers = android.os.Handler(android.os.Looper.getMainLooper())
    private var mouth: Mouth? = null
    private var voice: Voice? = null
    @Volatile private var busy = false
    private val worker = Executors.newSingleThreadExecutor() // one request at a time, in order

    /** Fixed replies, made ahead of time so they play instantly (Kokoro is ~2x slower than real time on the A70). */
    private val fixedReplies = listOf(
        "The flashlight is on.", "The flashlight is off.", "Got it, I'll remember that.", "Okay, I've deleted that.",
        "I've opened the Wi-Fi settings.", "Sorry, I can't do that yet.", "Stopped.", "Sorry, I got stuck on that one.",
        "I can't do that on the screen yet. I'm still learning to find my way around apps.", "You can call me Sally.",
        "Bluetooth is on.", "Bluetooth is off.", "Wi-Fi is on.", "Wi-Fi is off.", "Airplane mode is on.", "Airplane mode is off.",
        "Location is on.", "Location is off.", "Screenshot taken.", "Went back.", "You're on the home screen.",
        "Screen control is off. Turn on Sally in Settings, then Accessibility.", "Okay, I won't.", "Sent.", "Calling.",
        "Photo taken.", "The phone is on vibrate.", "Sound is on.",
        "I didn't catch that.", "That's not my owner's voice.", "Yes?",
    )

    override fun onCreate() {
        super.onCreate()
        running = true
        SallyLog.file = java.io.File(filesDir, "sally_log.txt")
        startForeground(1, notification("Starting…"))
        llm = LlamaServer(this)
        memory = Memory(this)
        overlay = Overlay(this) { agent.cancelled = true; overlay.hide(); SallyLog.add("Stop pressed") }
        eyes = ScreenEyes(this, overlay)
        chats = ConversationLog(this)
        skills = Skills(this, memory, overlay, eyes, chats)
        agent = Agent(this, llm, memory, Actions(this, memory, skills), skills, overlay) { text -> mouth?.speak(text) }
        agent.later = { ms, text -> timers.postDelayed({ runCommand(text, fromTimer = true) }, ms) }
        agent.beforeThinking = { mouth?.waitIdle(20_000) }
        // Things Sally wasn't asked to do: she asks first, out loud, and listens for the answer.
        skills.picker.askOnOwn = { q, a -> agent.askNow(q, a); voice?.listenForAnswer(a.windowMs, a.kind == "yes/no") }
        worker.execute { bootBrain(); bootVoice() }
    }

    private fun bootVoice() {
        if (!ready) return
        val dir = java.io.File(filesDir, "voice")
        if (!java.io.File(dir, "parakeet/model.int8.onnx").exists()) {
            SallyLog.add("Voice models missing in $dir: typed commands only")
            return
        }
        try {
            val t0 = System.currentTimeMillis()
            val m = Mouth(java.io.File(dir, "kokoro"), filesDir)
            mouth = m
            val lock = VoiceLock(this)
            voice = Voice(this, dir, overlay, m, lock, { busy || worker.isShutdown }) { text -> runCommand(text, fromVoice = true) }
            voice?.start()
            voiceStatus = lock.status
            lock.newModelNote?.let { note -> SallyLog.add("Sally: $note"); overlay.show(Mood.LISTENING, note); m.speak(note) }
            SallyLog.add("Voice ready in ${(System.currentTimeMillis() - t0) / 1000} s")
            update("Listening for \"Hey Sally\"")
            m.prepare(fixedReplies)
        } catch (e: Throwable) {
            SallyLog.add("Voice failed to start: ${e.message}")
        }
    }

    private fun runCommand(text: String, fromTimer: Boolean = false, fromVoice: Boolean = false) {
        busy = true
        worker.execute {
            try {
                if (!ready) { SallyLog.add("Not ready yet: \"$text\" skipped"); return@execute }
                SallyLog.add(if (fromTimer) "Timer: $text" else "You: ${text.removePrefix(VIA_ANSWER)}")
                val t0 = System.currentTimeMillis()
                try {
                    val reply = agent.handle(text)
                    if (reply.isNotEmpty()) chats.add(if (fromTimer) "(Sally's timer) $text" else text.removePrefix(VIA_ANSWER), reply)   // the timestamped chat record
                    if (agent.awaitingAnswer) voice?.listenForAnswer(agent.answerWindowMs, agent.answerStrict)   // answers need no wake word
                    else if (fromVoice && reply.isNotEmpty()) voice?.listenForFollowUp()   // a conversation: follow up without "Hey Sally"
                } catch (e: Exception) {
                    SallyLog.add("Error: ${e.message}")
                    overlay.show(Mood.FAILED, "Something went wrong")
                }
                SallyLog.add("(took ${"%.1f".format((System.currentTimeMillis() - t0) / 1000.0)} s)")
            } finally {
                busy = false
                voice?.let { voiceStatus = it.lock.status }
            }
        }
    }

    private fun bootBrain() {
        if (!llm.modelFile.exists()) {
            SallyLog.add("Model missing. Push it to ${llm.modelFile}")
            update("Model missing")
            return
        }
        val t0 = System.currentTimeMillis()
        SallyLog.add("Starting Sally's brain…")
        llm.start()
        if (!llm.waitReady()) {
            SallyLog.add("Brain failed to start. Last log lines:\n" +
                llm.logFile.takeIf { it.exists() }?.readLines()?.takeLast(8)?.joinToString("\n"))
            update("Brain failed")
            return
        }
        SallyLog.add("Brain loaded in ${(System.currentTimeMillis() - t0) / 1000} s, warming up…")
        agent.warmUp()
        ready = true
        SallyLog.add("Ready (${(System.currentTimeMillis() - t0) / 1000} s total)")
        update("Ready")
    }

    override fun onStartCommand(intent: Intent?, flags: Int, startId: Int): Int {
        when (intent?.action) {
            ACTION_STOP -> {
                stopSelf()
                return START_NOT_STICKY
            }
            ACTION_COMMAND -> intent.getStringExtra("text")?.takeIf { it.isNotBlank() }?.let {
                // Testing only: --ez no_screen_control true = act as if screen control were off.
                skills.picker.pretendNoScreenControl = intent.getBooleanExtra("no_screen_control", false)
                runCommand(it)
            }
            ACTION_EYES -> {
                val code = intent.getIntExtra("code", 0)
                @Suppress("DEPRECATION") val data = intent.getParcelableExtra<Intent>("data")
                if (data != null) worker.execute { try { eyes.startProjection(code, data) } catch (e: Exception) { SallyLog.add("Screen capture failed: ${e.message}") } }
            }
            ACTION_INJECT -> intent.getStringExtra("path")?.let { p ->
                val v = voice
                if (v == null) SallyLog.add("Voice not ready") else v.inject(java.io.File(p))
            }
            ACTION_RESET_VOICE -> voice?.lock?.let { it.reset(); voiceStatus = it.status; SallyLog.add("Voice reset: ${it.status}") }
        }
        return START_STICKY
    }

    override fun onDestroy() {
        running = false
        ready = false
        voice?.stop()
        if (::eyes.isInitialized) eyes.stop()
        llm.stop()
        overlay.hide()
        worker.shutdownNow()
        SallyLog.add("Sally stopped")
        super.onDestroy()
    }

    override fun onBind(intent: Intent?): IBinder? = null

    private fun update(text: String) = getSystemService(NotificationManager::class.java).notify(1, notification(text))

    private fun notification(text: String): Notification {
        val nm = getSystemService(NotificationManager::class.java)
        nm.createNotificationChannel(NotificationChannel("sally", "Sally", NotificationManager.IMPORTANCE_LOW))
        val stop = PendingIntent.getService(this, 0, Intent(this, SallyService::class.java).setAction(ACTION_STOP),
            PendingIntent.FLAG_IMMUTABLE)
        val open = PendingIntent.getActivity(this, 0, Intent(this, MainActivity::class.java), PendingIntent.FLAG_IMMUTABLE)
        return Notification.Builder(this, "sally")
            .setContentTitle("Sally")
            .setContentText(text)
            .setSmallIcon(android.R.drawable.ic_btn_speak_now)
            .setOngoing(true)
            .setContentIntent(open)
            .addAction(Notification.Action.Builder(null, "Stop listening", stop).build())
            .build()
    }
}
