package com.sally.assistant

/**
 * The safety net that runs before EVERY action (port of grounding.py + the harness checks).
 * Plain code, not AI, so it can't be talked out of the rules:
 *  - the action must be one of Sally's real tools;
 *  - every email and phone number must appear in what the user said, the retrieved info, or
 *    an earlier action result;
 *  - "whose address is this?": asking about your manager can't use an address that only
 *    appears in text about your boss.
 */
object Grounding {
    private val EMAIL = Regex("[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\\.[A-Za-z]{2,}")
    private val PHONE = Regex("\\+?\\d[\\d\\s().-]{5,}\\d")
    private val ISO_DATE = Regex("\\d{4}-\\d{2}-\\d{2}(T\\d{2}:\\d{2}(:\\d{2})?)?")
    private val PHONE_ARGS = setOf("phone_number", "phone", "number")
    private val RELATIONS = ("boss manager sister brother mom mother dad father landlord coach dentist doctor teacher " +
        "neighbor cousin uncle aunt friend wife husband partner roommate tutor lawyer accountant lead").split(" ").toSet()

    private fun digits(s: String) = s.filter { it.isDigit() }

    fun emailsIn(call: ToolCall): List<String> = call.args.values.flatMap { v -> EMAIL.findAll(v?.toString() ?: "").map { it.value }.toList() }

    /** Returns problems as "arg: reason"; empty = allowed. */
    fun check(call: ToolCall, allowedTools: Set<String>, sources: List<String>): List<String> {
        val problems = mutableListOf<String>()
        if (call.name !in allowedTools) problems.add("tool: unknown tool '${call.name}'")
        val src = sources.joinToString(" ").lowercase()
        val srcDigits = digits(src)
        for ((arg, value) in call.args) {
            if (value !is String) continue
            // Dates are worked out from the clock ("tomorrow at 6 PM"), not copied.
            if ("date" in arg || "time" in arg || ISO_DATE.matches(value.trim())) continue
            for (m in EMAIL.findAll(value)) if (m.value.lowercase() !in src) problems.add("$arg: email '${m.value}' was never given")
            val rest = EMAIL.replace(value, " ")
            for (m in PHONE.findAll(rest)) {
                val d = digits(m.value)
                if (d.length >= 7 && d !in srcDigits && d.takeLast(10) !in srcDigits) problems.add("$arg: number '${m.value}' was never given")
            }
            if (arg in PHONE_ARGS && digits(value).length < 7) problems.add("$arg: '$value' is not a real phone number")
        }
        return problems
    }

    fun personMismatch(request: String, address: String, sources: List<String>): String? {
        val asked = Memory.words(request) intersect RELATIONS
        if (asked.isEmpty() || address.lowercase() in request.lowercase()) return null
        for (text in sources) {
            if (address.lowercase() in text.lowercase()) {
                val owner = Memory.words(text) intersect RELATIONS
                if (owner.isNotEmpty() && (owner intersect asked).isEmpty())
                    return "$address belongs to your ${owner.sorted().joinToString("/")}, but you asked about your ${asked.sorted().joinToString("/")}"
            }
        }
        return null
    }
}
