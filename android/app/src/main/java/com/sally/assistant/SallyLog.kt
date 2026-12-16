package com.sally.assistant

import android.os.Handler
import android.os.Looper
import android.util.Log
import java.io.File
import java.text.SimpleDateFormat
import java.util.Date
import java.util.Locale

/** A small shared log: shown in the app and in `adb logcat -s Sally`. */
object SallyLog {
    private val lines = ArrayDeque<String>()
    private val main = Handler(Looper.getMainLooper())
    var listener: ((String) -> Unit)? = null

    /** Also kept on disk (files/sally_log.txt, ~1 MB + one old copy), so problems can be looked at later. */
    @Volatile var file: File? = null

    @Synchronized
    fun add(msg: String) {
        Log.i("Sally", msg)
        val now = Date()
        lines.addLast(SimpleDateFormat("HH:mm:ss", Locale.US).format(now) + "  " + msg)
        file?.let { f ->
            try {
                if (f.length() > 1_000_000) f.renameTo(File(f.parentFile, "sally_log.old.txt"))
                f.appendText(SimpleDateFormat("yyyy-MM-dd HH:mm:ss", Locale.US).format(now) + "  " + msg + "\n")
            } catch (e: Exception) { /* logging must never break Sally */ }
        }
        while (lines.size > 300) lines.removeFirst()
        val snapshot = text()
        main.post { listener?.invoke(snapshot) }
    }

    @Synchronized
    fun text(): String = lines.joinToString("\n")
}
