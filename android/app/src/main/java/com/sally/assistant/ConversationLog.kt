package com.sally.assistant

import android.content.Context
import org.json.JSONObject
import java.io.File

/**
 * Every exchange with its time, on disk (files/conversation.jsonl). Questions like "what did we
 * talk about yesterday?" are answered from this record by code, so the answer can't be made up.
 */
class ConversationLog(ctx: Context) {
    data class Turn(val at: Long, val you: String, val sally: String)

    private val file = File(ctx.filesDir, "conversation.jsonl")

    @Synchronized
    fun add(you: String, sally: String) {
        if (you.isBlank()) return
        try {
            file.appendText(JSONObject().put("at", System.currentTimeMillis()).put("you", you).put("sally", sally).toString() + "\n")
            if (file.length() > 2_000_000) {   // keep the newest ~5,000 exchanges
                val keep = file.readLines().takeLast(5_000)
                file.writeText(keep.joinToString("\n", postfix = "\n"))
            }
        } catch (e: Exception) { SallyLog.add("Couldn't save the chat: ${e.message}") }
    }

    @Synchronized
    fun all(): List<Turn> = if (!file.exists()) emptyList() else file.readLines().mapNotNull { line ->
        try { JSONObject(line).let { Turn(it.getLong("at"), it.getString("you"), it.getString("sally")) } } catch (e: Exception) { null }
    }
}
