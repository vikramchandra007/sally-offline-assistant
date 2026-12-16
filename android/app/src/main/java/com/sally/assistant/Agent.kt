package com.sally.assistant

import android.content.Context
import org.json.JSONArray
import java.time.LocalDateTime
import java.time.format.DateTimeFormatter
import java.time.format.TextStyle
import java.util.Locale

/**
 * Sally's control loop (port of sally_agent.py):
 *   retrieve -> think (model) -> check (grounding) -> act visibly -> continue -> talk back.
 * The prompt text is built EXACTLY like training (common.py, "cached" layout): fixed part
 * first (name, instructions, tools) so the phone's prompt cache reuses it, then the
 * retrieved info and the clock.
 */
class Agent(
    private val ctx: Context,
    private val llm: LlamaServer,
    private val memory: Memory,
    private val actions: Actions,
    private val skills: Skills,
    private val overlay: Overlay,
    private val speak: (String) -> Unit,
) {
    var name = "Sally"
    @Volatile var cancelled = false

    /** Run a request after a delay (set by the service): "turn it on for 6 seconds" turns it off later. */
    var later: ((Long, String) -> Unit)? = null

    /** Called before the brain thinks: waits for Sally's voice to finish (set by the service). */
    var beforeThinking: (() -> Unit)? = null

    /** The trained screen navigator (v6), for tasks no skill covers. Off until v6 is installed. */
    private val navigator by lazy { Navigator(ctx, llm, overlay, skills, { beforeThinking?.invoke() }, { cancelled }) }

    /** What Sally last switched on or off, so "turn it off" knows what "it" is. */
    @Volatile private var lastSubject: String? = null

    /** A question waiting for the user's answer ("Should I send it?", "Which number?"). Expires after 45 s. */
    private class Pending(val ask: Skills.Ask, val until: Long)
    @Volatile private var pending: Pending? = null
    val awaitingAnswer: Boolean get() = pending != null
    val answerWindowMs: Long get() = pending?.ask?.windowMs ?: 6_000
    /** Only yes/no answers (send, call) must pass the voice lock; pointer moves and number picks are too short to check. */
    val answerStrict: Boolean get() = pending?.ask?.kind == "yes/no"

    // Same as Python's isoformat(timespec="seconds"): always includes seconds.
    private val ISO_SECONDS = DateTimeFormatter.ofPattern("yyyy-MM-dd'T'HH:mm:ss")

    private val toolsLine = ctx.assets.open("tools_text.txt").bufferedReader().use { it.readText() }.trim()
    private val tools = JSONArray(toolsLine.removePrefix("List of tools: "))
    private val toolNames = (0 until tools.length()).map { tools.getJSONObject(it).getJSONObject("function").getString("name") }.toSet()
    private val history = mutableListOf<Pair<String, String>>() // (role, content)

    private fun required(tool: String): Set<String> {
        for (i in 0 until tools.length()) {
            val f = tools.getJSONObject(i).getJSONObject("function")
            if (f.getString("name") == tool) {
                val r = f.optJSONObject("parameters")?.optJSONArray("required") ?: return emptySet()
                return (0 until r.length()).map { r.getString(it) }.toSet()
            }
        }
        return emptySet()
    }

    private fun systemPrompt(facts: List<String>): String {
        val now = LocalDateTime.now().withNano(0)
        val items = if (facts.isEmpty()) "- (nothing relevant found)" else facts.joinToString("\n") { "- $it" }
        return "Your name is $name. You are a voice assistant on the user's phone.\n" +
            "You are a model that can do function calling with the following functions\n" +
            toolsLine + "\n" +
            "Info found on the phone for this request:\n" + items + "\n" +
            "Current date and time given in YYYY-MM-DDTHH:MM:SS format: " + now.format(ISO_SECONDS) + "\n" +
            "Day of week is " + now.dayOfWeek.getDisplayName(TextStyle.FULL, Locale.US)
    }

    private fun prompt(facts: List<String>): String =
        "<|im_start|>system\n" + systemPrompt(facts) + "<|im_end|>\n" +
            history.takeLast(8).joinToString("") { (role, content) -> "<|im_start|>$role\n$content<|im_end|>\n" } +
            "<|im_start|>assistant\n"

    /** Read the fixed part of the prompt once, so the first real request is fast too. */
    fun warmUp() {
        llm.complete(prompt(emptyList()), nPredict = 1)
    }

    fun handle(heard: String): String {
        cancelled = false
        val viaAnswer = heard.startsWith(VIA_ANSWER)
        val request = heard.removePrefix(VIA_ANSWER)
        answer(request)?.let { return it }
        if (viaAnswer) {
            // No "Hey Sally" and not an answer to her question: background sound (music, TV). Ignore it,
            // keep the question open, and keep listening.
            SallyLog.add("  ignored \"$request\": heard without Hey Sally, and it isn't an answer")
            return ""
        }
        dropQuestion()      // a new request: whatever Sally was asking is over
        timed(request)?.let { return it }
        compound(request)?.let { return it }
        val resolved = resolveIt(request)
        // 0. Clear phone tasks: plain code, no guessing. (A skill bug must never block a request: the brain takes over.)
        val skill = try { skills.match(resolved) } catch (e: Exception) { SallyLog.add("  skill check failed: ${e.message}"); null }
        skill?.let { return runSkill(request, it) }
        overlay.show(Mood.THINKING, "Thinking…")
        history.add("user" to request)
        val facts = memory.search(request)                       // 1. always-on retrieval
        repeat(4) {                                              // at most 4 model passes
            if (cancelled) return finish("Stopped.", Mood.FAILED)
            val p = prompt(facts)
            java.io.File(ctx.filesDir, "last_prompt.txt").writeText(p) // for checking against training format
            beforeThinking?.invoke()                             // don't share the fast cores with speech
            val r = llm.complete(p)                              // 2. think
            SallyLog.add("  model: ${r.ms.toInt()} ms, read ${r.newPromptTokens} new tokens")
            val parsed = if (LlamaServer.TOOL_CALL_START in r.tokens) ToolCalls.parse(r.content) else null
            if (parsed == null) {
                val text = r.content.trim()
                history.add("assistant" to text)
                return finish(text, Mood.DONE)
            }
            val calls = parsed.map { fits(it, request) }
            history.add("assistant" to ToolCalls.render(calls))
            var needsModelAgain = false
            var instantReply: String? = null  // known problems get a ready-made reply (no extra model pass)
            var operateReply: String? = null  // what a screen skill actually did
            var emailBody: String? = null     // an email draft Sally can send after a "yes"
            for (c in calls) {
                if (cancelled) return finish("Stopped.", Mood.FAILED)
                SallyLog.add("  Sally wants: ${c.name}${c.args}")
                val sources = history.filter { it.first == "user" || it.first == "tool" }.map { it.second } + facts
                val problems = Grounding.check(c, toolNames, sources).toMutableList()   // 3. check
                Grounding.emailsIn(c).forEach { a -> Grounding.personMismatch(request, a, sources)?.let { problems.add("to: $it") } }
                if (problems.isNotEmpty() && problems.none { "unknown tool" in it }) {
                    // Repair: if only OPTIONAL details were invented, drop them and continue.
                    val bad = problems.map { it.substringBefore(":") }.toSet()
                    if ((bad intersect required(c.name)).isEmpty()) {
                        bad.forEach { c.args.remove(it) }
                        SallyLog.add("  dropped invented optional details: $bad")
                        problems.clear()
                    }
                }
                val result = if (problems.isNotEmpty()) {
                    SallyLog.add("  BLOCKED: ${problems.joinToString("; ")}")
                    instantReply = blockedReply(problems)
                    "error: blocked by the safety check: " + problems.joinToString("; ")
                } else {
                    overlay.show(Mood.ACTING, describe(c))         // 5. act, visibly
                    actions.wake()
                    actions.execute(c).also {
                        when {
                            c.name == "operate_phone" && it == Actions.NO_SKILL -> {
                                val (reply, worked) = noSkillReply(c.str("goal"))
                                if (worked) operateReply = reply else instantReply = reply
                            }
                            c.name == "operate_phone" && it.startsWith("error") -> instantReply = Skills.say(it)
                            c.name == "operate_phone" -> operateReply = Skills.say(it)
                            c.name == "send_email" && !it.startsWith("error") && SallyAccessibility.instance != null ->
                                emailBody = c.str("body")
                            c.name == "recall" || it.startsWith("error") -> needsModelAgain = true
                        }
                    }
                }
                SallyLog.add("  result: $result")
                history.add("tool" to result)
            }
            instantReply?.let { text ->
                history.add("assistant" to text)
                return finish(text, Mood.FAILED)
            }
            if (!needsModelAgain) {                                // 7. talk back (templates: instant)
                val text = calls.joinToString(" ") { c ->
                    when {
                        c.name == "operate_phone" -> operateReply ?: "Done."
                        c.name == "send_email" && emailBody != null -> "I've written an email to ${c.str("to")}. Should I send it?"
                        else -> reply(c)
                    }
                }
                history.add("assistant" to text)
                val body = emailBody
                val skillQuestion = skills.takeFollowUp()   // e.g. a call/text started through operate_phone
                when {
                    body != null -> ask(skills.yesNo { skills.tapSend(body) })
                    skillQuestion != null -> ask(skillQuestion)
                }
                return finish(text, if (body != null || skillQuestion != null) Mood.CONFIRM else Mood.DONE)
            }
        }
        return finish("Sorry, I got stuck on that one.", Mood.FAILED)
    }

    /**
     * A clear phone task done by a skill. Kept OUT of the brain's short chat history: every skill
     * turn there shifted the 8-message window and threw away the brain's prompt cache (a brain
     * request took 17 s instead of ~4). "It" is tracked by lastSubject, and past chats by ConversationLog.
     */
    private fun runSkill(request: String, m: Skills.Match, suffix: (String) -> String = { "" }): String {
        SallyLog.add("  skill: ${m.name} (plain code, no AI needed)")
        overlay.show(Mood.ACTING, m.banner)
        actions.wake()
        val result = try { m.act() } catch (e: Exception) { "error: ${e.message ?: e.javaClass.simpleName}" }
        SallyLog.add("  result: $result")
        if (result.startsWith("done") && m.subject != null) lastSubject = m.subject
        val text = (Skills.say(result) + " " + suffix(result)).trim()
        val question = skills.takeFollowUp()
        question?.let { ask(it) }
        return finish(text, when { question != null -> Mood.CONFIRM; result.startsWith("done") -> Mood.DONE; else -> Mood.FAILED })
    }

    /**
     * A shortcut tool only counts when the request is about it: "Find the Android version in
     * Settings" once got open_wifi_settings (the brain's only settings tool). If the words don't
     * fit the tool, the request goes to screen navigation instead (operate_phone).
     */
    private val toolNeeds = mapOf(
        "open_wifi_settings" to Regex("\\b(wi-?fi|wireless|network|internet|hotspot)\\b", RegexOption.IGNORE_CASE),
        "turn_on_flashlight" to Regex("\\b(flash ?light|torch|light)\\b", RegexOption.IGNORE_CASE),
        "turn_off_flashlight" to Regex("\\b(flash ?light|torch|light|it)\\b", RegexOption.IGNORE_CASE),
    )

    private fun fits(c: ToolCall, request: String): ToolCall {
        val need = toolNeeds[c.name] ?: return c
        if (need.containsMatchIn(request)) return c
        SallyLog.add("  ${c.name} doesn't fit \"$request\": navigating the screen instead")
        return ToolCall("operate_phone", linkedMapOf<String, Any?>("goal" to request.trim().trimEnd('.', '!', '?')))
    }

    /** "Turn it off" right after "turn on Bluetooth": "it" = Bluetooth. Only for switch-like requests. */
    private fun resolveIt(request: String): String {
        val s = lastSubject ?: return request
        if (!Regex("\\b(turn|switch|put|flip|enable|disable|toggle|on|off)\\b", RegexOption.IGNORE_CASE).containsMatchIn(request)) return request
        return request.replaceFirst(Regex("\\b(it|that|this)\\b", RegexOption.IGNORE_CASE), s)
    }

    /** "Turn it on for 6 seconds (and then off)": do it now, and the opposite later. */
    private fun timed(request: String): String? {
        val t = skills.numbersToDigits(request.lowercase())
        val m = Regex("\\bfor\\s+(\\d+|an?)\\s*(seconds?|secs?|minutes?|mins?|hours?)\\b").find(t) ?: return null
        val n = m.groupValues[1].toIntOrNull() ?: 1
        val secs = n * when (m.groupValues[2][0]) { 'h' -> 3600; 'm' -> 60; else -> 1 }
        val core = resolveIt(t.substring(0, m.range.first).trim().trimEnd(',', ' '))
        val on = Regex("\\b(on|enable)\\b").containsMatchIn(core)
        val off = Regex("\\b(off|disable)\\b").containsMatchIn(core)
        if (core.isEmpty() || on == off) return null      // not a switch: the brain handles it
        val skill = try { skills.match(core) } catch (e: Exception) { null } ?: return null
        val reverse = if (on) core.replace(Regex("\\bon\\b"), "off").replace("enable", "disable")
        else core.replace(Regex("\\boff\\b"), "on").replace("disable", "enable")
        return runSkill(request, skill) { result ->
            if (!result.startsWith("done")) "" else {
                later?.invoke(secs * 1000L, reverse)
                SallyLog.add("  in ${span(secs)}: \"$reverse\"")
                "I'll turn it ${if (on) "off" else "back on"} in ${span(secs)}."
            }
        }
    }

    // Timing words: "after 6 seconds", "in 10 minutes", "in half an hour"; vague: "after some time", "later".
    // A number as digits or spoken words ("6", "six", "twenty five"), so only the TIME part is converted
    // to digits; converting the whole sentence turned "One Direction" into "1 direction".
    private val NUM = "(?:\\d+|an?|half an?|(?:twenty|thirty|forty|fifty|sixty)(?:[ -](?:one|two|three|four|five|six|seven|eight|nine))?|" +
        "zero|one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|thirteen|fourteen|fifteen|sixteen|seventeen|eighteen|nineteen)"
    private val DELAY = Regex("\\b(?:after|in)\\s+($NUM\\s*(?:seconds?|secs?|minutes?|mins?|hours?|hrs?)(?:\\s+and\\s+$NUM\\s*(?:seconds?|secs?|minutes?|mins?))?)\\b")
    private val VAGUE = Regex("\\b(?:after\\s+(?:some ?time|a while|a bit|a moment|a sec(?:ond)?|sometime)|later(?: on)?)\\b")

    /** "After some time" means a sensible time picked by Sally (and said out loud), not a question back. */
    private fun vagueSeconds(t: String): Int = when {
        Regex("\\bafter\\s+(a bit|a moment|a sec(ond)?)\\b").containsMatchIn(t) -> 10
        Regex("\\blater\\b").containsMatchIn(t) -> 300
        else -> 60
    }

    /** "6 seconds" -> 6, "a minute" -> 60, "half an hour" -> 1800. */
    private fun seconds(s: String): Int? {
        val t = s.replace(Regex("half an? hour"), "30 minutes")
        var total = 0
        for (r in Regex("(\\d+|an?)\\s*(hours?|hrs?|minutes?|mins?|seconds?|secs?)").findAll(t)) {
            total += (r.groupValues[1].toIntOrNull() ?: 1) * when (r.groupValues[2][0]) { 'h' -> 3600; 'm' -> 60; else -> 1 }
        }
        return total.takeIf { it > 0 }
    }

    private fun span(secs: Int): String = when {
        secs % 3600 == 0 -> "${secs / 3600} hour${if (secs != 3600) "s" else ""}"
        secs % 60 == 0 -> "${secs / 60} minute${if (secs != 60) "s" else ""}"
        else -> "$secs second${if (secs != 1) "s" else ""}"
    }

    /**
     * Several skills in a row, each now or LATER:
     *   "turn on Wi-Fi and Bluetooth", "turn on the flashlight and turn it off after 6 seconds",
     *   "turn off Bluetooth in 10 minutes", "turn it off after some time" (Sally picks 1 minute and says so).
     * "It" in a later part means the thing an earlier part switched.
     */
    private fun compound(request: String): String? {
        val parts = request.trim().trimEnd('.', '!', '?')
            .split(Regex("\\s*,?\\s+(?:and then|and also|and|then|after that)\\s+", RegexOption.IGNORE_CASE))
            .map { it.trim() }.filter { it.isNotEmpty() }
        if (parts.size > 4) return null
        val timing = parts.any { p -> p.lowercase().let { DELAY.containsMatchIn(it) || VAGUE.containsMatchIn(it) } }
        if (parts.size < 2 && !timing) return null
        var subject = lastSubject
        var inApp: String? = null      // an app an earlier part opened: later parts happen inside it
        fun resolve(p: String): String {
            val s = subject ?: return p
            if (!Regex("\\b(turn|switch|put|flip|enable|disable|toggle|on|off)\\b").containsMatchIn(p)) return p
            return p.replaceFirst(Regex("\\b(it|that|this)\\b"), s)
        }
        fun match(p: String) = try { skills.match(p) } catch (e: Exception) { null }
        val verb = Regex("^(?:please\\s+)?((?:turn|switch)\\s+(?:on|off)|open|launch|start|enable|disable)\\b", RegexOption.IGNORE_CASE)
            .find(parts[0])?.groupValues?.get(1)?.lowercase()

        class Step(val text: String, val skill: Skills.Match, val delay: Int?)   // delay in seconds; null = now
        val steps = mutableListOf<Step>()
        for ((i, raw) in parts.withIndex()) {
            val t = raw.lowercase()
            val d = DELAY.find(t)
            val vague = d == null && VAGUE.containsMatchIn(t)
            val core = resolve((if (d != null) t.removeRange(d.range) else t.replace(VAGUE, "")).replace(Regex("\\s+"), " ").trim().trimEnd(',', ' ', '.', '!', '?'))
            if (core.isEmpty()) return null
            val inside = inApp?.let { skills.inAppStep(core, it) }
            val text = if (inside == null && match(core) == null && i > 0 && verb != null && !core.startsWith(verb)) "$verb $core" else core
            val m = inside ?: match(text) ?: return null      // a part no skill handles: let the brain decide
            m.subject?.let { subject = it }
            m.opens?.let { inApp = it }
            steps.add(Step(text, m, when { d != null -> seconds(skills.numbersToDigits(d.groupValues[1])); vague -> vagueSeconds(t); else -> null }))
        }
        SallyLog.add("  plan: " + steps.joinToString(" → ") { s -> s.text + (s.delay?.let { " (in ${span(it)})" } ?: "") })
        val says = mutableListOf<String>()
        var allDone = true
        for (s in steps) {
            if (cancelled) return finish("Stopped.", Mood.FAILED)
            when (s.delay) {
                null -> {                                   // now
                    overlay.show(Mood.ACTING, s.skill.banner)
                    actions.wake()
                    val r = try { s.skill.act() } catch (e: Exception) { "error: ${e.message ?: e.javaClass.simpleName}" }
                    skills.takeFollowUp()      // questions don't fit in a chain; each part reports for itself
                    SallyLog.add("  result: $r")
                    if (r.startsWith("done") && s.skill.subject != null) lastSubject = s.skill.subject
                    if (!r.startsWith("done")) allDone = false
                    says.add(Skills.say(r))
                }
                else -> {                                   // later, by the clock
                    later?.invoke(s.delay * 1000L, s.text)
                    SallyLog.add("  in ${span(s.delay)}: \"${s.text}\"")
                    says.add("I'll ${s.text} in ${span(s.delay)}.")
                }
            }
        }
        return finish(says.joinToString(" "), if (allDone) Mood.DONE else Mood.FAILED)
    }

    /**
     * No skill for it: TRY before saying no. 1) the trained navigator does it step by step (v6);
     * 2) open the screen or app it's about, or search Settings for it; 3) only then ask for steps.
     * Returns (reply, whether something useful happened).
     */
    private fun noSkillReply(goal: String): Pair<String, Boolean> {
        var tried = ""
        if (navigator.ready) {
            val r = navigator.run(goal, name)
            SallyLog.add("  navigator: $r")
            if (r.startsWith("ask:")) return askToContinue(goal, r.removePrefix("ask:").trim(), emptySet()) to true
            if (r.startsWith("done")) return Skills.say(r) to true
            tried = Skills.say(r) + " "
        }
        skills.tryAnyway(goal)?.let { return (tried + it) to true }
        return (tried + "I don't know the steps for that one yet. Tell me one step at a time, like open Settings, " +
            "then tap Connections. Or say show numbers.") to false
    }

    /** The user's yes/no to a pending question, if that's what this is. */
    private fun dropQuestion() {
        val p = pending ?: return
        pending = null
        if (p.ask.kind == "number" || p.ask.kind == "pointer" || p.ask.kind == "choice") skills.picker.clear()
    }

    private fun answer(request: String): String? {
        val p = pending ?: return null
        if (System.currentTimeMillis() > p.until) { dropQuestion(); return null }
        val a = request.lowercase().trim().replace(Regex("^(hey )?sally\\W*"), "")
        val result = try { p.ask.onAnswer(a) } catch (e: Exception) { "error: ${e.message ?: e.javaClass.simpleName}" }
            ?: return null   // not an answer (the question stays open until a new request replaces it)
        if (pending === p) pending = null
        if (result == Skills.QUIET) {           // a pointer move: no reply, keep listening
            skills.takeFollowUp()?.let { ask(it) }
            return ""
        }
        SallyLog.add("  answer (${p.ask.kind}) -> $result")
        val text = Skills.say(result)
        val next = skills.takeFollowUp()      // e.g. "I don't see number 12. Which number?"
        next?.let { ask(it) }
        return finish(text, when { next != null -> Mood.CONFIRM; result.startsWith("done") -> Mood.DONE; else -> Mood.FAILED })
    }

    /**
     * The navigator wants to tap something the request didn't ask for ("Install"): ask, and on
     * "yes" continue from the same step with that tap approved.
     */
    private fun askToContinue(goal: String, label: String, approvedSoFar: Set<String>): String {
        val approved = approvedSoFar + label
        val prior = navigator.pausedSteps
        ask(skills.yesNo {
            val r = navigator.run(goal, name, approved = approved, prior = prior)
            SallyLog.add("  navigator (continued): $r")
            if (r.startsWith("ask:")) {
                // Another extra step later on: ask again.
                skills.followUp = null
                "done: " + askToContinue(goal, r.removePrefix("ask:").trim(), approved).trimEnd('.', '?') + "?"
            } else r
        })
        return "To do that, I'd need to tap \"$label\". Should I?"
    }

    /** Sally asks something on her OWN (not as a reply), e.g. "There's an ad. Want me to skip it?" */
    fun askNow(question: String, a: Skills.Ask) {
        ask(a)
        finish(question, Mood.CONFIRM)
    }

    private fun ask(question: Skills.Ask) {
        pending = Pending(question, System.currentTimeMillis() + 45_000)
    }

    private fun finish(text: String, mood: Mood): String {
        overlay.show(mood, text)
        SallyLog.add("Sally: $text")
        speak(text)
        while (history.size > 16) history.removeAt(0)
        return text
    }

    /** A helpful, honest reply when the safety check blocked an action. */
    private fun blockedReply(problems: List<String>): String {
        val p = problems.first()
        Regex("belongs to your (\\S+), but you asked about your (\\S+)").find(p)?.let { m ->
            return "That address belongs to your ${m.groupValues[1]}, not your ${m.groupValues[2]}. " +
                "What's your ${m.groupValues[2]}'s email?"
        }
        if ("email" in p) return "I don't have that email address. What is it?"
        if ("number" in p) return "I don't have that phone number. What is it?"
        if ("unknown tool" in p) return "Sorry, I can't do that yet."
        return "I stopped that because something didn't check out."
    }

    /** The banner text while acting. */
    private fun describe(c: ToolCall): String = when (c.name) {
        "show_map" -> "Opening Maps: ${c.str("query")}"
        "send_email" -> "Writing an email to ${c.str("to")}"
        "create_contact" -> "Adding a contact: ${c.str("first_name")} ${c.str("last_name")}"
        "create_calendar_event" -> "Adding an event: ${c.str("title")}"
        "turn_on_flashlight" -> "Turning on the flashlight"
        "turn_off_flashlight" -> "Turning off the flashlight"
        "open_wifi_settings" -> "Opening Wi-Fi settings"
        "remember" -> "Remembering that"
        "recall" -> "Checking my memory"
        "forget" -> "Forgetting that"
        "operate_phone" -> "Working on: ${c.str("goal")}"
        else -> c.name
    }

    /** Honest replies: say what actually happened (drafts are opened, not sent). */
    private fun reply(c: ToolCall): String = when (c.name) {
        "send_email" -> "I've opened an email to ${c.str("to")}. Check it and tap Send."
        "create_contact" -> "I've opened a new contact for ${c.str("first_name")} ${c.str("last_name")}. Check it and tap Save.".replace("  ", " ")
        "create_calendar_event" -> "I've opened a new event \"${c.str("title")}\". Check it and tap Save."
        "turn_on_flashlight" -> "The flashlight is on."
        "turn_off_flashlight" -> "The flashlight is off."
        "open_wifi_settings" -> "I've opened the Wi-Fi settings."
        "show_map" -> "Here's ${c.str("query")} on the map."
        "remember" -> "Got it, I'll remember that."
        "forget" -> "Okay, I've deleted that."
        else -> "Done."
    }
}
