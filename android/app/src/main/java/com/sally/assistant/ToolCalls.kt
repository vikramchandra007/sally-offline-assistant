package com.sally.assistant

/** One action Sally asked for, e.g. show_map(query='Big Ben'). */
data class ToolCall(val name: String, val args: MutableMap<String, Any?>) {
    fun str(key: String): String = args[key]?.toString() ?: ""
}

/**
 * Reads and writes LFM2's tool-call format: [name(arg='value', other="x"), next()]
 * (Python-style keyword calls; strings escaped like the chat template does).
 */
object ToolCalls {
    fun parse(text: String): List<ToolCall>? {
        val s = text
        var i = s.indexOf('[')
        if (i < 0) return null
        i++
        val calls = mutableListOf<ToolCall>()
        fun ws() {
            while (i < s.length && s[i].isWhitespace()) i++
        }
        fun ident(): String {
            val b = i
            while (i < s.length && (s[i].isLetterOrDigit() || s[i] == '_' || s[i] == '.')) i++
            return s.substring(b, i)
        }
        fun value(): Any? {
            ws()
            val q = s[i]
            if (q == '\'' || q == '"') {
                i++
                val sb = StringBuilder()
                while (i < s.length && s[i] != q) {
                    if (s[i] == '\\' && i + 1 < s.length) {
                        i++
                        sb.append(
                            when (s[i]) {
                                'n' -> '\n'
                                'r' -> '\r'
                                't' -> '\t'
                                else -> s[i]
                            }
                        )
                    } else sb.append(s[i])
                    i++
                }
                i++
                return sb.toString()
            }
            val b = i
            while (i < s.length && s[i] != ',' && s[i] != ')') i++
            val raw = s.substring(b, i).trim()
            return when (raw) {
                "True", "true" -> true
                "False", "false" -> false
                "None", "null" -> null
                else -> raw.toLongOrNull() ?: raw.toDoubleOrNull() ?: raw
            }
        }
        try {
            while (true) {
                ws()
                if (i >= s.length) return null
                if (s[i] == ']') break
                val name = ident()
                if (name.isEmpty()) return null
                ws()
                if (s[i] != '(') return null
                i++
                val args = linkedMapOf<String, Any?>()
                while (true) {
                    ws()
                    if (s[i] == ')') {
                        i++; break
                    }
                    val key = ident()
                    ws()
                    if (s[i] != '=') return null
                    i++
                    args[key] = value()
                    ws()
                    if (s[i] == ',') i++
                }
                calls.add(ToolCall(name, args))
                ws()
                if (i < s.length && s[i] == ',') i++
            }
        } catch (e: IndexOutOfBoundsException) {
            return null
        }
        return calls
    }

    /** Back to the exact text the model was trained on (for the conversation history). */
    fun render(calls: List<ToolCall>): String =
        "<|tool_call_start|>[" + calls.joinToString(", ") { c ->
            c.name + "(" + c.args.entries.joinToString(", ") { (k, v) -> "$k=" + fmt(v) } + ")"
        } + "]<|tool_call_end|>"

    private fun fmt(v: Any?): String = when (v) {
        is String -> "'" + v.replace("\\", "\\\\").replace("'", "\\'").replace("\n", "\\n").replace("\r", "\\r") + "'"
        null -> "None"
        is Boolean -> if (v) "True" else "False"
        else -> v.toString()
    }
}
