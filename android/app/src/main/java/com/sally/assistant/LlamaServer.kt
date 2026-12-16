package com.sally.assistant

import android.content.Context
import org.json.JSONObject
import java.io.File
import java.net.HttpURLConnection
import java.net.URL

/**
 * Sally's brain: llama.cpp's llama-server, running as a separate process inside the app.
 *
 * It's shipped as lib/arm64-v8a/libllamaserver.so so Android unpacks it to an executable
 * folder. Settings are the ones measured fastest on the A70: 8 threads to read the prompt,
 * 2 (the fast cores) to write, small batches + one slot so the prompt cache reuses almost
 * everything on LFM2's hybrid layers.
 */
class LlamaServer(private val ctx: Context) {
    private var process: Process? = null
    private val base = "http://127.0.0.1:8080"

    /** Internal storage first (fast); the shared Android/data folder as a fallback (easy to copy to). */
    val modelFile: File
        get() = File(ctx.filesDir, "models/sally.gguf").takeIf { it.exists() }
            ?: File(ctx.getExternalFilesDir("models"), "sally.gguf")
    val logFile: File get() = File(ctx.filesDir, "llama-server.log")

    fun start() {
        if (process?.isAlive == true) return
        val libDir = ctx.applicationInfo.nativeLibraryDir
        val cmd = listOf(
            "$libDir/libllamaserver.so", "-m", modelFile.absolutePath,
            "-c", "4096", "-t", "2", "-tb", "8", "-ub", "64", "-np", "1",
            "--host", "127.0.0.1", "--port", "8080",
        )
        val pb = ProcessBuilder(cmd).redirectErrorStream(true).redirectOutput(logFile)
        pb.environment()["LD_LIBRARY_PATH"] = libDir
        process = pb.start()
    }

    fun isAlive() = process?.isAlive == true

    /** Wait until the model is loaded (llama-server answers /health with "ok"). */
    fun waitReady(timeoutMs: Long = 180_000): Boolean {
        val end = System.currentTimeMillis() + timeoutMs
        while (System.currentTimeMillis() < end) {
            if (!isAlive()) return false
            try {
                if (get("/health").contains("ok")) return true
            } catch (_: Exception) {
            }
            Thread.sleep(500)
        }
        return false
    }

    fun stop() {
        process?.destroy()
        process = null
    }

    data class Result(val content: String, val tokens: List<Int>, val newPromptTokens: Int, val ms: Double)

    /**
     * One model pass. return_tokens lets us see the special tokens llama-server hides from
     * the text: <|tool_call_start|> = 10, <|tool_call_end|> = 11.
     */
    fun complete(prompt: String, nPredict: Int = 120): Result {
        val body = JSONObject()
            .put("prompt", prompt).put("n_predict", nPredict).put("temperature", 0)
            .put("cache_prompt", true).put("return_tokens", true)
        val r = JSONObject(post("/completion", body.toString()))
        val toks = r.optJSONArray("tokens")?.let { a -> List(a.length()) { a.getInt(it) } } ?: emptyList()
        val t = r.optJSONObject("timings")
        return Result(
            r.optString("content"), toks, t?.optInt("prompt_n") ?: 0,
            (t?.optDouble("prompt_ms") ?: 0.0) + (t?.optDouble("predicted_ms") ?: 0.0),
        )
    }

    private fun get(path: String): String {
        val c = URL(base + path).openConnection() as HttpURLConnection
        c.connectTimeout = 2000
        c.readTimeout = 2000
        return c.inputStream.bufferedReader().use { it.readText() }
    }

    private fun post(path: String, json: String): String {
        val c = URL(base + path).openConnection() as HttpURLConnection
        c.requestMethod = "POST"
        c.doOutput = true
        c.connectTimeout = 5000
        c.readTimeout = 180_000
        c.setRequestProperty("Content-Type", "application/json")
        c.outputStream.use { it.write(json.toByteArray()) }
        return c.inputStream.bufferedReader().use { it.readText() }
    }

    companion object {
        const val TOOL_CALL_START = 10
    }
}
