package com.sally.assistant

import android.content.Context
import android.graphics.Rect
import android.view.accessibility.AccessibilityNodeInfo

/**
 * Finding the thing the user means on screen, with fallbacks, from best to last resort:
 *   1. the Accessibility button list, by name ("tap Connections")
 *   2. several matches -> number just those: "There are 3. Which number?"
 *   3. not in the list -> read a screenshot (ML Kit) and find the words
 *   4. still not found -> NUMBER EVERYTHING tappable; the user says a number
 * With screen control OFF, Sally can still see (screen capture) but not tap: she points instead.
 */
class Picker(
    private val ctx: Context,
    private val overlay: Overlay,
    private val eyes: ScreenEyes,
    private val ask: (Skills.Ask) -> Unit,
    private val digits: (String) -> String,
) {
    /** Testing: behave as if screen control were off (Sally can only see and point). */
    @Volatile var pretendNoScreenControl = false

    fun hands(): SallyAccessibility? = if (pretendNoScreenControl) null else SallyAccessibility.instance

    private class Target(val box: Rect, val node: AccessibilityNodeInfo?, val name: String)
    @Volatile private var numbered: List<Target> = emptyList()

    // ------------------------------------------------------------------ tap by name, with fallbacks

    fun tap(label: String): String {
        val a = hands()
        if (a != null) {
            val all = a.findAll(label)
            if (all.size == 1) return tapTarget(target(a, all[0]))
            if (all.size > 1) return number(all.map { target(a, it) }, "There are ${all.size} of those. Which number?", "tap")
        }
        val shot = eyes.capture() ?: return if (a == null) NO_EYES else "error: I can't see \"$label\" on the screen"
        val seen = eyes.read(shot)
        eyes.find(seen, label)?.let { s -> return tapTarget(Target(s.box, null, s.text), found = "by reading the screen") }
        return showNumbers("I couldn't find \"$label\". Which number is it?", seen)
    }

    /** "Where is X?": a pulsing ring around it. */
    fun point(label: String): String {
        val a = hands()
        a?.find(label)?.let { n -> val t = target(a, n); return showRing(t.box, t.name.ifEmpty { label }) }
        val shot = eyes.capture() ?: return if (a == null) NO_EYES else "error: I can't see \"$label\" on the screen"
        val s = eyes.find(eyes.read(shot), label) ?: return "error: I can't see \"$label\" on the screen"
        return showRing(s.box, s.text)
    }

    /** The ring around [box]; if this screen hides it, say where it is in words instead. */
    fun showRing(box: Rect, name: String, todo: String = ""): String {
        overlay.point(box, name)
        if (marksHidden()) return "done: ${name.replaceFirstChar { it.uppercase() }} is ${whereIs(box)}$todo"
        return "done: It's here$todo"
    }

    /** "near the top, on the left": where a box is, in words. */
    fun whereIs(box: Rect): String {
        val dm = ctx.resources.displayMetrics
        val y = box.exactCenterY() / dm.heightPixels
        val x = box.exactCenterX() / dm.widthPixels
        val v = when { y < 0.33f -> "near the top"; y < 0.66f -> "in the middle"; else -> "near the bottom" }
        val h = when { x < 0.33f -> ", on the left"; x > 0.66f -> ", on the right"; else -> "" }
        return v + h
    }

    /**
     * Did Android hide Sally's marks? Settings and permission screens hide every app's overlay
     * (a security rule against fake buttons), so a ring there would point at nothing.
     */
    fun marksHidden(): Boolean {
        Thread.sleep(400)
        if (!overlay.marksOnScreen()) return true
        val pkg = SallyAccessibility.instance?.rootInActiveWindow?.packageName?.toString()
        return pkg in HIDES_OVERLAYS
    }

    fun longPress(label: String): String {
        val a = hands() ?: return NEED_HANDS
        val all = a.findAll(label)
        if (all.size == 1) {
            overlay.show(Mood.ACTING, "Pressing and holding ${a.describe(all[0])}…")
            return if (a.longPress(all[0])) "done: I pressed and held ${a.describe(all[0]).ifEmpty { label }}" else "error: that didn't respond"
        }
        return if (all.size > 1) number(all.map { target(a, it) }, "There are ${all.size} of those. Which number?", "hold")
        else showNumbers("I couldn't find \"$label\". Which number should I press and hold?", action = "hold")
    }

    /** "Drag Gallery to Camera", "drag 3 to 7". */
    fun drag(from: String, to: String): String {
        val a = hands() ?: return NEED_HANDS
        val f = locate(a, from) ?: return "error: I can't find \"$from\" on the screen"
        val t = locate(a, to) ?: return "error: I can't find \"$to\" on the screen"
        overlay.show(Mood.ACTING, "Dragging $from to $to…")
        numbered = emptyList(); overlay.hideMarks()
        return if (a.drag(f, t)) "done: I dragged $from to $to" else "error: the drag didn't work"
    }

    private fun locate(a: SallyAccessibility, what: String): Rect? {
        digits(what).trim().toIntOrNull()?.let { n -> numbered.getOrNull(n - 1)?.let { return it.box } }
        a.find(what)?.let { return target(a, it).box }
        return eyes.capture()?.let { eyes.find(eyes.read(it), what)?.box }
    }

    // ------------------------------------------------------------------ the numbered labels

    /** Number everything tappable (or, without screen control, every line of text Sally can read). */
    fun showNumbers(question: String = "Which number?", seen: List<ScreenEyes.Seen>? = null, action: String = "tap"): String {
        val a = hands()
        val targets = if (a != null) a.targets().map { target(a, it) }
        else (seen ?: eyes.capture()?.let { eyes.read(it) } ?: return NO_EYES).let { eyes.lines(it) }.take(99)
            .map { Target(it.box, null, it.text) }
        if (targets.isEmpty()) return "error: I can't find anything to tap on this screen"
        return number(targets, question, action)
    }

    private fun number(targetsAtCall: List<Target>, question: String, action: String): String {
        // Number a settled screen: if it was still loading, read it again once it's ready.
        val a0 = hands()
        val targets = if (a0 != null && targetsAtCall.size > 3) { settle(); a0.targets().map { target(a0, it) }.ifEmpty { targetsAtCall } }
            else targetsAtCall
        numbered = targets
        overlay.showNumbers(targets.map { it.box }, "")   // no hint bubble: it covered numbers; Sally asks out loud
        if (marksHidden()) {
            clear()
            return "error: This screen hides my numbers, so tell me the name of what to tap instead"
        }
        ask(Skills.Ask("number", 12_000) { answer -> pick(answer, action) })
        SallyLog.add("  numbered ${targets.size} things on screen")
        if (a0 != null) followScreen(a0)
        return "done: $question"
    }

    @Volatile private var numbering = 0

    /** While numbers are up: if the screen changes (finished loading, scrolled), number it again. */
    private fun followScreen(a: SallyAccessibility) {
        val mine = ++numbering
        Thread({
            var last = screenPrint(a)
            val end = System.currentTimeMillis() + 45_000
            while (System.currentTimeMillis() < end && numbering == mine && numbered.isNotEmpty()) {
                Thread.sleep(1000)
                val now = try { screenPrint(a) } catch (e: Exception) { break }
                if (now == last || numbering != mine || numbered.isEmpty()) continue
                settle(3000)
                val fresh = a.targets().map { target(a, it) }
                if (fresh.isEmpty() || numbering != mine || numbered.isEmpty()) continue
                numbered = fresh
                overlay.showNumbers(fresh.map { it.box }, "")
                last = screenPrint(a)
                SallyLog.add("  the screen changed: numbered it again (${fresh.size})")
            }
        }, "sally-numbers").apply { isDaemon = true }.start()
    }

    /** The answer to "which number?": "7", "seven", "tap number 7", "the 3rd one", "cancel". */
    private fun pick(answer: String, action: String): String? {
        val a = digits(answer.lowercase().trim().trimEnd('.', '!', '?'))
        if (Skills.NO.containsMatchIn(a)) { clear(); return "done: Okay" }
        val n = Regex("^(?:(?:tap|click|press|hold|select|choose|pick|number|the|it'?s|it is|on)\\s+)*(\\d{1,2})(?:st|nd|rd|th)?(?:\\s+one)?$")
            .find(a)?.groupValues?.get(1)?.toInt()
        if (n == null) return null                 // not a number (background sound, or a new request)
        val t = numbered.getOrNull(n - 1)
        if (t == null) {
            ask(Skills.Ask("number", 12_000) { again -> pick(again, action) })
            return "error: I don't see number $n. Which number?"
        }
        clear()
        return if (action == "hold") holdTarget(t) else tapTarget(t)
    }

    fun clear() { numbered = emptyList(); numbering++; overlay.hideMarks() }

    // ------------------------------------------------------------------ search, then pick the best result

    /**
     * In the app on screen (any app): find its search, type [query], submit, then (if [pick]) tap
     * the result whose text best matches the request. Nothing here is app-specific.
     */
    fun searchAndPick(query: String, pick: Boolean, verb: String = "Opening"): String {
        val a = hands() ?: return NEED_HANDS
        settle()                                                // the app may still be starting up
        var field = a.visibleNodes().firstOrNull { it.isEditable }
        // Don't give up after one try: wait, look again, tap again.
        for (attempt in 1..3) {
            if (field != null) break
            val btn = a.visibleNodes().firstOrNull { n ->
                Regex("^search\\b").containsMatchIn(SallyAccessibility.norm(a.label(n))) && (n.isClickable || a.clickableOf(n) != null)
            }
            if (btn == null) { settle(3000); field = a.visibleNodes().firstOrNull { it.isEditable }; continue }
            overlay.show(Mood.ACTING, "Opening search…")
            a.tap(btn)
            field = a.waitFor(4000) { it.isEditable }
        }
        if (field == null) {
            // Still nothing: let the user point at it (numbers), then carry on from there.
            return showNumbers("I can't find the search box. Which number is it?")
        }
        overlay.show(Mood.ACTING, "Typing \"$query\"…")
        val args = android.os.Bundle().apply {
            putCharSequence(AccessibilityNodeInfo.ACTION_ARGUMENT_SET_TEXT_CHARSEQUENCE, query)
        }
        field.performAction(AccessibilityNodeInfo.ACTION_FOCUS)
        if (!field.performAction(AccessibilityNodeInfo.ACTION_SET_TEXT, args)) a.typeText(query)
        Thread.sleep(500)
        // Submit like pressing Enter on the keyboard.
        field.refresh()
        field.performAction(AccessibilityNodeInfo.AccessibilityAction.ACTION_IME_ENTER.id)
        Thread.sleep(1500)
        // Some apps ignore Enter and keep showing suggestions: tapping the closest suggestion searches.
        if (a.visibleNodes().any { it.isEditable && it.isFocused }) {
            val sug = best(a, query, skipTop = false, preferShort = true)
            if (sug != null) {
                overlay.show(Mood.ACTING, "Searching…")
                a.tap(sug.first)
            }
        }
        settle()                                                // results load
        return if (pick) pickBest(query, verb, skipTop = true) else "done: Here are the results for $query"
    }

    private val noise = setOf("the", "a", "an", "song", "songs", "video", "videos", "music", "by", "of", "on", "in", "some", "me", "please")
    private fun words(s: String) = s.lowercase().split(Regex("[^\\p{L}\\p{N}]+")).filter { it.length >= 2 && it !in noise }.toSet()

    /**
     * The tappable item sharing the most words with [query] (ties: shorter text if [preferShort],
     * else nearer the top). [skipTop] ignores the top bar (where the search box sits).
     * Never a button that commits the user to something they didn't ask for (see COMMITTING):
     * it once pressed "Subscribe to One Direction" while looking for a One Direction song.
     */
    private fun best(a: SallyAccessibility, query: String, skipTop: Boolean, preferShort: Boolean,
                     tried: Set<String> = emptySet()): Pair<AccessibilityNodeInfo, String>? {
        val want = words(query)
        if (want.isEmpty()) return null
        val asked = query.lowercase()
        val top = ctx.resources.displayMetrics.heightPixels * 0.12f
        val scored = a.targets().filter { !it.isEditable }.mapNotNull { n ->
            val text = a.label(n).ifEmpty { a.describe(n) }
            val box = a.bounds(n)
            val lower = text.lowercase()
            if (skipTop && box.top < top) return@mapNotNull null
            if (text in tried) return@mapNotNull null
            if (Regex("^(search|clear|voice search|filter|back|navigate up)").containsMatchIn(lower)) return@mapNotNull null
            if (commits(text, asked)) return@mapNotNull null      // buttons that commit you: never automatic
            if (Regex("\\bsponsored\\b|^ad\\b").containsMatchIn(lower)) return@mapNotNull null   // ads
            val score = (words(text) intersect want).size
            if (score == 0) null else Triple(n, text, score)
        }
        val minScore = maxOf(1, (want.size + 1) / 2)
        return scored.filter { it.third >= minScore }.sortedWith(
            compareByDescending<Triple<AccessibilityNodeInfo, String, Int>> { it.third }
                .thenBy { if (preferShort) it.second.length else a.bounds(it.first).top })
            .firstOrNull()?.let { it.first to it.second }
    }

    /** All good matches for [query], best first, with their score (for "which one?"). */
    private fun ranked(a: SallyAccessibility, query: String, skipTop: Boolean): List<Pair<String, Int>> {
        val want = words(query)
        val tried = mutableSetOf<String>()
        val out = mutableListOf<Pair<String, Int>>()
        while (out.size < 8) {
            val b = best(a, query, skipTop, preferShort = false, tried) ?: break
            tried.add(b.second)
            out.add(b.second to (words(b.second) intersect want).size)
        }
        return out
    }

    /**
     * What makes a result different from the request: "One Direction - Night Changes (Official
     * Video) - 4 minutes…" for "one direction song" -> "Night Changes". Works on any result list.
     */
    private fun titleOf(text: String, query: String): String {
        val q = words(query)
        val meta = Regex("\\b(minutes?|seconds?|views?|ago|go to channel|play video|subscribers?|videos|watching|live|playlist|official|lyrics?|audio|hd|4k)\\b", RegexOption.IGNORE_CASE)
        val chunk = text.split(Regex("\\s+[-|•–]\\s+|,\\s+")).map { it.replace(Regex("\\(.*?\\)|\\[.*?]"), "").trim() }
            .firstOrNull { c -> c.isNotEmpty() && !meta.containsMatchIn(c) && (words(c) - q).isNotEmpty() }
        return (chunk ?: text).take(40).trim()
    }

    /**
     * Wait until the screen stops changing (content loaded), up to [maxMs]. Judging a half-loaded
     * screen made Sally number a blank page while YouTube was still fetching results.
     */
    fun settle(maxMs: Long = 8000) {
        val a = hands() ?: return
        val end = System.currentTimeMillis() + maxMs
        var last = screenPrint(a)
        var stableSince = System.currentTimeMillis()
        while (System.currentTimeMillis() < end) {
            Thread.sleep(300)
            val now = screenPrint(a)
            if (now != last) { last = now; stableSince = System.currentTimeMillis() }
            else if (System.currentTimeMillis() - stableSince >= 900 && !loading(a)) return
        }
    }

    /** A spinner on screen = still loading (any app: Android marks spinners as progress bars). */
    private fun loading(a: SallyAccessibility) = a.visibleNodes().any { n ->
        (n.className?.toString() ?: "").contains("ProgressBar") && a.bounds(n).width() < ctx.resources.displayMetrics.widthPixels * 0.9
    }

    /** A fingerprint of what's on screen, to check that a tap did something. */
    private fun screenPrint(a: SallyAccessibility): String =
        a.visibleNodes().joinToString("|") { a.label(it).take(40) + (if (it.isChecked) "+" else "") }

    /**
     * Tap the on-screen item whose text shares the most words with [query] ("one direction song"
     * -> the "One Direction - Night Changes" video). If nothing fits well, number them and ask.
     */
    fun pickBest(query: String, verb: String = "Opening", skipTop: Boolean = false, askIfVague: Boolean = true): String {
        val a = hands() ?: return NEED_HANDS
        if (words(query).isEmpty()) return showNumbers("Which one?")
        val playing = verb == "Playing"
        // A VAGUE request ("a One Direction song": an artist or a genre, 1-2 key words) where several
        // different results fit: ASK, naming the top three. A specific one ("What Makes You
        // Beautiful", "X by Y", 3+ key words) or "any / something / random" just goes ahead.
        val vague = words(query).size <= 2 && !Regex("\\bby\\b").containsMatchIn(query.lowercase())
        if (askIfVague && vague && !Regex("\\b(any|anything|something|random|whatever|you pick|your choice)\\b").containsMatchIn(query.lowercase())) {
            settle()
            val r = ranked(a, query, skipTop)
            val topScore = r.firstOrNull()?.second ?: 0
            val names = r.filter { it.second == topScore }.map { titleOf(it.first, query) }
                .filter { it.isNotEmpty() && words(it).isNotEmpty() }.distinct().take(3)
            if (names.size >= 2) {
                ask(Skills.Ask("choice", 12_000) { answer -> chooseFrom(answer, query, names, verb, skipTop) })
                val list = names.dropLast(1).joinToString(", ") + " and " + names.last()
                return "done: I found $list. Which one?"
            }
        }
        val tried = mutableSetOf<String>()
        var scrolled = false
        // Try, CHECK the goal, and if it isn't reached, try the next option (up to 3).
        repeat(3) {
            if (playing) rightTrack(query)?.let { return "done: ${it.title} is already playing" }
            settle()                                         // look only at a fully loaded screen
            var choice = best(a, query, skipTop, preferShort = false, tried)
            if (choice == null && !scrolled) {      // nothing fits on this screen: look further down once
                scrolled = true
                a.scroll(true); Thread.sleep(1500)
                choice = best(a, query, skipTop, preferShort = false, tried)
            }
            if (choice == null) return@repeat
            tried.add(choice.second)
            val name = choice.second.substringBefore(" - ").substringBefore(",").take(60).trim()
            overlay.show(Mood.ACTING, "$verb $name…")
            val before = screenPrint(a)
            val wasPlaying = musicPlaying()
            val box = a.bounds(choice.first)
            if (!(a.tap(choice.first) || a.tapAt(box.exactCenterX(), box.exactCenterY()))) return@repeat
            if (playing) {
                // The goal is SOUND, not a tap: wait for something to actually play.
                val got = waitForPlay(query, wasPlaying, before, 8000)
                if (got != null) { watchForAds(); return "done: Playing ${got.ifEmpty { name }}" }
                SallyLog.add("  \"$name\" didn't start playing: trying the next one")
                if (screenPrint(a) != before) { a.global(android.accessibilityservice.AccessibilityService.GLOBAL_ACTION_BACK); Thread.sleep(1500) }
            } else {
                Thread.sleep(2000)
                if (screenPrint(a) != before) return "done: $verb $name"
                SallyLog.add("  tapping \"$name\" changed nothing: trying the next one")
            }
        }
        return showNumbers(if (playing) "I couldn't get $query to play. Which one should I play?"
            else "I'm not sure which one you mean. Which number?")
    }

    /** The answer to "which one?": a name from the list (or part of it), "the first one", "any". */
    private fun chooseFrom(answer: String, query: String, names: List<String>, verb: String, skipTop: Boolean): String? {
        val t = digits(answer.lowercase().trim().trimEnd('.', '!', '?'))
        if (Skills.NO.containsMatchIn(t)) return "done: Okay"
        val ordinal = Regex("\\b(first|1st|1|second|2nd|2|third|3rd|3|last)\\b").find(t)?.value
        val pickedName = when (ordinal) {
            "first", "1st", "1" -> names.getOrNull(0)
            "second", "2nd", "2" -> names.getOrNull(1)
            "third", "3rd", "3" -> names.getOrNull(2)
            "last" -> names.lastOrNull()
            else -> names.maxByOrNull { (words(it) intersect words(t)).size }?.takeIf { (words(it) intersect words(t)).isNotEmpty() }
        }
        val anyOne = Regex("\\b(any|anything|whatever|you pick|your choice|doesn'?t matter)\\b").containsMatchIn(t)
        if (pickedName == null && !anyOne) return null       // not an answer to the question
        return pickBest(if (pickedName != null) "$query $pickedName" else query, verb, skipTop, askIfVague = false)
    }

    // ------------------------------------------------------------------ ads

    /**
     * A SKIP-AD button: it must say "ad" (label, description or its view id like "skip_ad_button").
     * A plain "Skip" (setup screens, tips, other apps) is not an ad. In [pkg] only, if given.
     */
    private fun isSkipAd(a: SallyAccessibility, n: AccessibilityNodeInfo, pkg: String? = null): Boolean {
        if (pkg != null && n.packageName?.toString() != pkg) return false
        val text = SallyAccessibility.norm(listOfNotNull(n.text, n.contentDescription).joinToString(" "))
        val id = (n.viewIdResourceName ?: "").lowercase()
        return Regex("\\bskip( the)? ads?\\b|\\bskip ad in\\b").containsMatchIn(text) || (id.contains("skip") && id.contains("ad"))
    }

    /** "Skip the ad": press the app's own Skip button (waits a few seconds if it isn't skippable yet). */
    fun skipAdNow(): String {
        val a = hands() ?: return NEED_HANDS
        val btn = a.waitFor(8000) { isSkipAd(a, it) } ?: return "error: I don't see a Skip ad button"
        return if (a.tap(btn)) "done: Skipped the ad" else "error: the Skip button didn't respond"
    }

    /**
     * Sally asks out loud on her own (set by the service): for things the user didn't ask for.
     * RULE: do what was asked; anything EXTRA, ask first.
     */
    @Volatile var askOnOwn: ((String, Skills.Ask) -> Unit)? = null

    private val prefs = ctx.getSharedPreferences("sally", Context.MODE_PRIVATE)

    /**
     * After Sally starts something playing, watch THAT app for a "Skip ad" button, only while it's
     * on screen and playing (it once asked about an ad after YouTube was closed). Skipping wasn't
     * part of the request, so she ASKS, unless the user once said "yes, always".
     */
    fun watchForAds(ms: Long = 120_000) {
        val a = hands() ?: return
        val pkg = a.rootInActiveWindow?.packageName?.toString() ?: return
        Thread({
            val end = System.currentTimeMillis() + ms
            var asked = false
            var silentSince = 0L
            while (System.currentTimeMillis() < end) {
                Thread.sleep(800)
                // Stop as soon as the user leaves that app, or nothing has played for 10 s.
                val front = try { a.rootInActiveWindow?.packageName?.toString() } catch (e: Exception) { null }
                if (front != pkg) { SallyLog.add("  stopped watching for ads ($pkg closed)"); return@Thread }
                if (musicPlaying()) silentSince = 0L
                else if (silentSince == 0L) silentSince = System.currentTimeMillis()
                else if (System.currentTimeMillis() - silentSince > 10_000) return@Thread
                val btn = try { a.visibleNodes().firstOrNull { isSkipAd(a, it, pkg) } } catch (e: Exception) { null }
                    ?: continue
                if (prefs.getBoolean("auto_skip_ads", false)) {
                    if (a.tap(btn)) SallyLog.add("  skipped an ad (you said always)")
                } else if (!asked) {
                    // Re-check right before asking: still that app, still an ad on screen.
                    Thread.sleep(400)
                    if (a.rootInActiveWindow?.packageName?.toString() != pkg || a.visibleNodes().none { isSkipAd(a, it, pkg) }) continue
                    asked = true                                 // ask once per ad break, never nag
                    askOnOwn?.invoke("There's an ad. Want me to skip it?", Skills.Ask("ad", 8_000) { answer ->
                        val t = answer.lowercase()
                        when {
                            Skills.YES.containsMatchIn(t) || Regex("\\bskip\\b").containsMatchIn(t) -> {
                                if (Regex("\\b(always|every time|from now on|automatically)\\b").containsMatchIn(t)) {
                                    prefs.edit().putBoolean("auto_skip_ads", true).apply()
                                }
                                val again = a.visibleNodes().firstOrNull { isSkipAd(a, it, pkg) }
                                when {
                                    again != null && a.tap(again) -> if (prefs.getBoolean("auto_skip_ads", false))
                                        "done: Skipped. I'll skip ads by myself from now on" else "done: Skipped"
                                    else -> "done: The ad already finished"
                                }
                            }
                            Skills.NO.containsMatchIn(t) -> "done: Okay, I'll leave it"
                            else -> null
                        }
                    })
                }
            }
        }, "sally-ads").apply { isDaemon = true }.start()
    }

    private fun musicPlaying() = ctx.getSystemService(android.media.AudioManager::class.java).isMusicActive

    /** Is what's playing now what was asked for? (the player's own title/artist, if Sally may read it) */
    private fun rightTrack(query: String): NowPlaying.Track? {
        val t = NowPlaying.current(ctx) ?: return null
        return t.takeIf { (words("${t.title} ${t.artist}") intersect words(query)).isNotEmpty() }
    }

    /**
     * Wait for the RIGHT thing to play. With notification access: the playing title/artist must
     * match the request (a muted preview or the wrong song doesn't count). Without it: sound must
     * START after the tap (or, if something was already playing, the screen must change too).
     * Returns "Title by Artist" (or "" when the title can't be read), or null if it didn't work.
     */
    private fun waitForPlay(query: String, wasPlaying: Boolean, before: String, ms: Long): String? {
        val a = hands()
        val end = System.currentTimeMillis() + ms
        while (System.currentTimeMillis() < end) {
            Thread.sleep(300)
            if (NowPlaying.allowed(ctx)) {
                rightTrack(query)?.let { return it.title + if (it.artist.isNotEmpty()) " by ${it.artist}" else "" }
            } else if (musicPlaying() && (!wasPlaying || (a != null && screenPrint(a) != before))) return ""
        }
        NowPlaying.current(ctx)?.let { SallyLog.add("  playing \"${it.title}\", which isn't what was asked") }
        return null
    }

    private fun waitForMusic(ms: Long): Boolean {
        val end = System.currentTimeMillis() + ms
        while (System.currentTimeMillis() < end) { if (musicPlaying()) return true; Thread.sleep(250) }
        return false
    }

    // ------------------------------------------------------------------ the voice pointer

    private var px = 0f
    private var py = 0f
    private var area = Rect()

    private fun screen(): Rect = ctx.getSystemService(android.view.WindowManager::class.java).currentWindowMetrics.bounds

    /** "Show pointer": a crosshair in the middle, inside a 3x3 numbered grid. Then: up/down/left/right, numbers, tap. */
    fun startPointer(): String {
        hands() ?: return NEED_HANDS
        area = screen()
        px = area.exactCenterX(); py = area.exactCenterY()
        overlay.showPointer(px, py, area)
        if (marksHidden()) { clear(); return "error: This screen hides my pointer. Try it on another screen" }
        askPointer()
        return "done: Say up, down, left or right, or a number to jump there. Then say tap"
    }

    private fun askPointer() = ask(Skills.Ask("pointer", 15_000) { pointerStep(it) })

    /** One pointer command. Moves are silent (QUIET): the crosshair itself is the answer. */
    private fun pointerStep(raw: String): String? {
        val t = digits(raw.lowercase().trim().trimEnd('.', '!', '?'))
            .replace(Regex("^(?:(?:move|go|pointer|cursor|the|it)\\s+)+"), "")
        val a = hands() ?: run { clear(); return NEED_HANDS }
        fun again(): String { overlay.showPointer(px, py, area); askPointer(); return Skills.QUIET }
        when {
            Skills.NO.containsMatchIn(t) || Regex("^(done|exit|close|finish|hide( the)? (pointer|cursor|grid)|that'?s it)\\b").containsMatchIn(t) -> {
                clear(); return "done: Okay"
            }
            Regex("^(double tap|double click)").containsMatchIn(t) -> {
                clear(); Thread.sleep(150)
                val ok = a.tapAt(px, py) && a.tapAt(px, py)
                return if (ok) "done: Double tapped" else "error: the tap didn't work"
            }
            Regex("^(long press|press and hold|hold)").containsMatchIn(t) -> {
                clear(); Thread.sleep(150)
                return if (a.longPressAt(Rect(px.toInt(), py.toInt(), px.toInt() + 1, py.toInt() + 1))) "done: Pressed and held" else "error: that didn't work"
            }
            Regex("^(tap|click|press|select|touch)( here| it| there| that)?$").containsMatchIn(t) -> {
                clear(); Thread.sleep(150)   // the crosshair goes away first, then the tap
                return if (a.tapAt(px, py)) "done: Tapped" else "error: the tap didn't work"
            }
            Regex("^(zoom out|full screen|reset|start over|center|centre)$").containsMatchIn(t) -> {
                area = screen(); px = area.exactCenterX(); py = area.exactCenterY(); return again()
            }
        }
        // A number 1-9: jump into that square of the grid, and divide it again.
        Regex("^(?:number\\s+)?(\\d)$").find(t)?.let { r ->
            val n = r.groupValues[1].toInt()
            if (n !in 1..9) return again()
            val w = area.width() / 3; val h = area.height() / 3
            val col = (n - 1) % 3; val row = (n - 1) / 3
            area = Rect(area.left + col * w, area.top + row * h, area.left + (col + 1) * w, area.top + (row + 1) * h)
            px = area.exactCenterX(); py = area.exactCenterY()
            if (area.width() < 60) area = Rect(px.toInt() - 90, py.toInt() - 90, px.toInt() + 90, py.toInt() + 90)
            return again()
        }
        // Moves: "up", "left a little", "down a lot", "right 3", "up and left".
        val dirs = Regex("\\b(up|down|left|right)\\b").findAll(t).map { it.value }.toList()
        if (dirs.isEmpty()) return null                // not a pointer command (background sound, or a new request)
        val d = ctx.resources.displayMetrics.density
        val step = when {
            Regex("\\b(a (little|bit|tiny bit)|slightly|tiny|small)\\b").containsMatchIn(t) -> 12 * d
            Regex("\\b(a lot|far|way|much|big)\\b").containsMatchIn(t) -> 120 * d
            else -> 40 * d
        } * (Regex("\\b(\\d{1,2})\\b").find(t)?.groupValues?.get(1)?.toInt()?.coerceIn(1, 20) ?: 1)
        for (dir in dirs) when (dir) {
            "up" -> py -= step; "down" -> py += step; "left" -> px -= step; "right" -> px += step
        }
        val s = screen()
        px = px.coerceIn(s.left + 4f, s.right - 4f); py = py.coerceIn(s.top + 4f, s.bottom - 4f)
        area = Rect((px - area.width() / 2f).toInt(), (py - area.height() / 2f).toInt(),
            (px + area.width() / 2f).toInt(), (py + area.height() / 2f).toInt())   // the grid follows the pointer
        return again()
    }

    // ------------------------------------------------------------------ doing it

    private fun target(a: SallyAccessibility, n: AccessibilityNodeInfo) = Target(a.bounds(a.clickableOf(n) ?: n), n, a.describe(n))

    private fun tapTarget(t: Target, found: String = ""): String {
        val a = hands()
        val name = t.name.take(40).ifEmpty { "it" }
        if (a == null) {
            overlay.point(t.box, "Tap here")
            if (marksHidden()) return "done: I can't tap without screen control. $name is ${whereIs(t.box)}. Tap it"
            return "done: I can't tap without screen control, so I'm pointing at $name. Tap it"
        }
        overlay.show(Mood.ACTING, "Tapping $name…")
        val ok = (t.node?.let { a.tap(it) } == true) || a.tapAt(t.box.exactCenterX(), t.box.exactCenterY())
        return if (ok) "done: I tapped $name${if (found.isNotEmpty()) " (found it $found)" else ""}" else "error: $name didn't respond"
    }

    private fun holdTarget(t: Target): String {
        val a = hands() ?: return NEED_HANDS
        overlay.show(Mood.ACTING, "Pressing and holding…")
        val ok = t.node?.let { a.longPress(it) } ?: a.longPressAt(t.box)
        return if (ok) "done: I pressed and held ${t.name.take(40).ifEmpty { "it" }}" else "error: that didn't respond"
    }

    companion object {
        /**
         * Buttons that COMMIT the user to something, in any app. Sally never presses one that the
         * user's words didn't ask for without asking first.
         */
        val COMMITTING = Regex("^(subscribe|unsubscribe|install|uninstall|update|buy|purchase|pay|order|place order|checkout|" +
            "sign in|sign up|log ?in|log ?out|sign out|like|dislike|follow|unfollow|join|download|share|report|delete|remove|" +
            "send|post|publish|call|book|reserve|add to cart|save|rate|accept|agree|allow|confirm|grant|enable|turn on|reset|erase|format)\\b")

        /** Would tapping [label] commit the user to something their [request] didn't ask for? */
        fun commits(label: String, request: String): Boolean {
            val verb = COMMITTING.find(label.lowercase().trim())?.value ?: return false
            return !request.lowercase().contains(verb.substringBefore(" "))
        }

        /** Apps that hide other apps' overlays on their screens. */
        private val HIDES_OVERLAYS = setOf("com.android.settings", "com.android.permissioncontroller",
            "com.google.android.permissioncontroller", "com.android.packageinstaller", "com.google.android.packageinstaller")
        const val NO_EYES = "error: screen control is off and I can't see the screen. Turn on screen control in Settings, " +
            "Accessibility, or tap Let Sally see the screen in my app"
        const val NEED_HANDS = "error: I need screen control for that. Turn on Sally in Settings, then Accessibility"
    }
}
