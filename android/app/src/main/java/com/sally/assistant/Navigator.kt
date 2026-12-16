package com.sally.assistant

import android.accessibilityservice.AccessibilityService
import android.content.Context
import android.graphics.Rect
import android.os.Bundle
import android.view.accessibility.AccessibilityNodeInfo
import java.io.File
import java.time.LocalDateTime
import java.time.format.DateTimeFormatter
import java.time.format.TextStyle
import java.util.Locale

/**
 * Sally's trained screen navigator (v6): for tasks no skill covers ("change my wallpaper").
 * One brain call per step: read the screen -> numbered element list -> Sally picks ONE action
 * (tap / type_text / scroll / go_back / open_app / finish / give_up) -> do it, visibly -> repeat.
 *
 * The prompt is built EXACTLY like v6's training (training/nav_format.py): same tool list
 * (assets/nav_tools_text.txt, generated from that file), same element rules, same step texts.
 * Off until v6 is installed (files/models/navigator.ok): v5 was never trained for this.
 */
class Navigator(
    private val ctx: Context,
    private val llm: LlamaServer,
    private val overlay: Overlay,
    private val skills: Skills,
    private val beforeThinking: () -> Unit,
    private val cancelled: () -> Boolean,
) {
    private class Element(val label: String, val kind: String, val state: String, val node: AccessibilityNodeInfo, val box: Rect)

    private val toolsLine = ctx.assets.open("nav_tools_text.txt").bufferedReader().use { it.readText() }.trim()
    private val iso = DateTimeFormatter.ofPattern("yyyy-MM-dd'T'HH:mm:ss")

    val ready: Boolean get() = File(ctx.filesDir, "models/navigator.ok").exists() && SallyAccessibility.instance != null

    private val playGoal = Regex("\\b(play|listen to|watch|put on)\\b", RegexOption.IGNORE_CASE)

    private fun musicPlaying(ms: Long): Boolean {
        val am = ctx.getSystemService(android.media.AudioManager::class.java)
        val end = System.currentTimeMillis() + ms
        while (System.currentTimeMillis() < end) { if (am.isMusicActive) return true; Thread.sleep(250) }
        return false
    }

    /** Try the task step by step. "done: <summary>" or "error: <why>". */
    /** Where a paused run stopped ("ask: <label>"), so a "yes" continues instead of starting over. */
    var pausedSteps: List<String> = emptyList()
        private set

    /**
     * Try the task step by step. "done: <summary>", "error: <why>", or "ask: <label>" when the next
     * tap would commit the user to something the goal didn't ask for (the rule for every app:
     * anything extra, ask first). [approved] = labels the user already said yes to.
     */
    fun run(goal: String, name: String = "Sally", maxSteps: Int = 10,
            approved: Set<String> = emptySet(), prior: List<String> = emptyList()): String {
        val a = SallyAccessibility.instance ?: return Skills.NO_SCREEN_CONTROL
        val steps = prior.toMutableList()
        var lastScreen = ""
        var repeats = 0
        for (n in 1..maxSteps) {
            if (cancelled()) return "error: stopped"
            if (n == 1) Thread.sleep(300) else skills.picker.settle(6000)   // judge only a loaded screen
            val root = a.rootInActiveWindow ?: return "error: I can't read this screen"
            val package_ = root.packageName?.toString() ?: ""
            val elements = elements(root)
            val screen = elements.joinToString("\n") { "${it.kind} ${it.label}${it.state}" }
            if (screen == lastScreen && steps.isNotEmpty()) { steps[steps.size - 1] += " (nothing changed)"; repeats++ } else repeats = 0
            if (repeats >= 2) return "error: I'm stuck on this screen"
            lastScreen = screen
            overlay.show(Mood.THINKING, "Step $n: looking at the screen…")
            beforeThinking()
            val r = llm.complete(prompt(name, goal, steps, package_, elements), nPredict = 60)
            val call = if (LlamaServer.TOOL_CALL_START in r.tokens) ToolCalls.parse(r.content)?.firstOrNull() else null
            SallyLog.add("  nav step $n (${elements.size} elements, ${r.ms.toInt()} ms): ${call?.let { "${it.name}${it.args}" } ?: "no action: ${r.content.take(60)}"}")
            call ?: return "error: I wasn't sure what to do next"
            when (call.name) {
                "finish" -> {
                    // Check the goal, not the claim: "play …" is done only when sound is actually playing.
                    if (playGoal.containsMatchIn(goal) && !musicPlaying(4000)) {
                        SallyLog.add("  said done, but nothing is playing: keep going")
                        steps.add("checked: nothing is playing yet")
                        continue
                    }
                    // A question ("find the Android version", "how much storage…"): read the answer
                    // off the screen, so Sally says it instead of just "found it".
                    answerOnScreen(a, goal)?.let { return "done: $it" }
                    return "done: " + call.str("summary").ifEmpty { "Done" }
                }
                "give_up" -> return "error: " + call.str("reason").ifEmpty { "I couldn't do that from here" }
            }
            if (call.name == "tap") {
                val e = call.str("element").filter { it.isDigit() }.toIntOrNull()?.let { elements.getOrNull(it - 1) }
                if (e != null && e.label !in approved && Picker.commits(e.label, goal)) {
                    pausedSteps = steps.toList()
                    SallyLog.add("  next tap \"${e.label}\" goes beyond the request: asking first")
                    return "ask: ${e.label}"
                }
            }
            val did = act(a, call, elements) ?: return "error: I picked something that isn't on the screen"
            steps.add(did)
        }
        return "error: That took too many steps, so I stopped"
    }

    /**
     * For a question-like goal, the line on screen that matches its key words and the value right
     * after it ("Android version" -> "11"): "Android version is 11". Works in any app's list.
     */
    private fun answerOnScreen(a: SallyAccessibility, goal: String): String? {
        if (!Regex("^(find|what|what's|check|show|tell me|how much|how many|which|see|look up)\\b", RegexOption.IGNORE_CASE)
                .containsMatchIn(goal.trim())) return null
        val stop = setOf("find", "what", "whats", "check", "show", "tell", "how", "much", "many", "which", "see", "look",
            "settings", "setting", "phone", "app", "the", "my", "in", "on", "of", "is", "me")
        val want = Memory.words(goal.lowercase()).filter { it !in stop }.toSet()
        if (want.isEmpty()) return null
        val texts = a.visibleNodes().mapNotNull { it.text?.toString()?.trim() }.filter { it.isNotEmpty() }
        val i = texts.indices.maxByOrNull { (Memory.words(texts[it].lowercase()) intersect want).size } ?: return null
        if ((Memory.words(texts[i].lowercase()) intersect want).isEmpty()) return null
        val value = texts.getOrNull(i + 1)?.takeIf { it.length <= 60 } ?: return null
        return "${texts[i]} is $value"
    }

    private fun prompt(name: String, goal: String, steps: List<String>, package_: String, elements: List<Element>): String {
        val now = LocalDateTime.now().withNano(0)
        val system = "Your name is $name. You are a voice assistant on the user's phone.\n" +
            "You are a model that can do function calling with the following functions\n" +
            toolsLine + "\n" +
            "Current date and time given in YYYY-MM-DDTHH:MM:SS format: " + now.format(iso) + "\n" +
            "Day of week is " + now.dayOfWeek.getDisplayName(TextStyle.FULL, Locale.US)
        val user = "Operate the phone's screen to do this task: $goal\n" +
            "Steps done so far: ${if (steps.isEmpty()) "none" else steps.joinToString("; ")}\n" +
            "App on screen: $package_\nScreen:\n" +
            elements.mapIndexed { i, e -> "[${i + 1}] ${e.kind} \"${e.label}\"${e.state}" }.joinToString("\n") + "\n" +
            "Choose the next single step."
        return "<|im_start|>system\n$system<|im_end|>\n<|im_start|>user\n$user<|im_end|>\n<|im_start|>assistant\n"
    }

    /** One action, visibly. Returns the "steps done" text (nav_format.step_text), or null if impossible. */
    private fun act(a: SallyAccessibility, c: ToolCall, elements: List<Element>): String? {
        fun el(): Element? = c.str("element").filter { it.isDigit() }.toIntOrNull()?.let { elements.getOrNull(it - 1) }
        return when (c.name) {
            "tap" -> {
                val e = el() ?: return null
                overlay.show(Mood.ACTING, "Tapping ${e.label}…")
                if (!a.tap(e.node)) a.tapAt(e.box.exactCenterX(), e.box.exactCenterY())
                "tapped \"${e.label}\""
            }
            "type_text" -> {
                val text = c.str("text")
                el()?.let { e ->
                    a.tap(e.node)
                    val args = Bundle().apply { putCharSequence(AccessibilityNodeInfo.ACTION_ARGUMENT_SET_TEXT_CHARSEQUENCE, text) }
                    if (!e.node.performAction(AccessibilityNodeInfo.ACTION_SET_TEXT, args)) a.typeText(text)
                } ?: a.typeText(text)
                overlay.show(Mood.ACTING, "Typing $text…")
                "typed \"$text\""
            }
            "scroll" -> {
                val up = c.str("direction").lowercase().contains("up")
                overlay.show(Mood.ACTING, "Scrolling ${if (up) "up" else "down"}…")
                a.scroll(!up)
                "scrolled ${if (up) "up" else "down"}"
            }
            "go_back" -> { overlay.show(Mood.ACTING, "Going back…"); a.global(AccessibilityService.GLOBAL_ACTION_BACK); "went back" }
            "open_app" -> {
                val app = c.str("name")
                val (label, intent) = skills.appIn(app) ?: skills.appIn("$app app") ?: return null
                overlay.show(Mood.ACTING, "Opening $label…")
                ctx.startActivity(intent.addFlags(android.content.Intent.FLAG_ACTIVITY_NEW_TASK))
                "opened $app"
            }
            else -> null
        }
    }

    /**
     * The numbered element list from the ACTIVE window, by v6's training rules (nav_format.screen_elements):
     * depth-first in child order over visible nodes; skip < 5 px; own label = text (an empty text field's
     * hint), else description; a tappable node without a label is named after the labels inside it
     * (" / ", 60 chars); keep labelled nodes that are tappable or TextViews; kinds switch / text field /
     * button / text; switches get (on)/(off); labels cut to 60; no repeated (label, kind); first 45.
     */
    private fun elements(root: AccessibilityNodeInfo): List<Element> {
        fun clean(s: CharSequence?) = (s ?: "").toString().split(Regex("\\s+")).filter { it.isNotEmpty() }.joinToString(" ")
        fun own(n: AccessibilityNodeInfo): String {
            // An empty text field reports its hint as its text (like uiautomator, which training used).
            val editable = n.isEditable || (n.className?.toString() ?: "").contains("EditText")
            val text = n.text?.takeIf { it.isNotEmpty() } ?: (if (editable) n.hintText else null)
            return clean(text?.takeIf { it.isNotEmpty() } ?: n.contentDescription)
        }
        fun subtreeLabels(n: AccessibilityNodeInfo): List<String> {
            val out = mutableListOf<String>()
            fun walk(x: AccessibilityNodeInfo) {
                if (!x.isVisibleToUser) return
                own(x).takeIf { it.isNotEmpty() }?.let { out.add(it) }
                for (i in 0 until x.childCount) x.getChild(i)?.let { walk(it) }
            }
            walk(n)
            return out
        }
        val found = mutableListOf<Element>()
        fun visit(n: AccessibilityNodeInfo) {
            if (!n.isVisibleToUser) return
            val r = Rect().also { n.getBoundsInScreen(it) }
            if (r.width() >= 5 && r.height() >= 5) {
                val tappable = n.isClickable || n.isCheckable
                val cls = (n.className?.toString() ?: "").substringAfterLast('.')
                var label = own(n)
                if (tappable && label.isEmpty()) label = subtreeLabels(n).joinToString(" / ").take(60)
                if (label.isNotEmpty() && (tappable || cls == "TextView")) {
                    val kind = when {
                        n.isCheckable -> "switch"
                        n.isEditable || cls.contains("EditText") -> "text field"
                        tappable -> "button"
                        else -> "text"
                    }
                    val state = if (n.isCheckable) (if (n.isChecked) " (on)" else " (off)") else ""
                    found.add(Element(label.take(60), kind, state, n, r))
                }
            }
            for (i in 0 until n.childCount) n.getChild(i)?.let { visit(it) }
        }
        visit(root)
        val seen = mutableSetOf<String>()
        return found.filter { seen.add(it.label + "\u0000" + it.kind) }.take(45)
    }
}
