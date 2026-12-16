package com.sally.assistant

import android.Manifest
import android.accessibilityservice.AccessibilityService
import android.app.AlarmManager
import android.app.SearchManager
import android.content.Context
import android.content.Intent
import android.content.pm.PackageManager
import android.hardware.camera2.CameraCharacteristics
import android.hardware.camera2.CameraManager
import android.media.AudioManager
import android.net.Uri
import android.os.BatteryManager
import android.provider.AlarmClock
import android.provider.ContactsContract
import android.provider.MediaStore
import android.provider.Settings
import android.view.KeyEvent
import android.view.accessibility.AccessibilityNodeInfo
import java.time.Instant
import java.time.LocalDate
import java.time.LocalDateTime
import java.time.format.DateTimeFormatter
import java.util.Locale
import java.time.LocalTime
import java.time.ZoneId
import kotlin.math.abs

/**
 * Reliable phone skills in plain code, no AI guessing on the screen. (Sally's v5 brain was never
 * trained to read screens: in tests it tapped "Link to Windows" to turn off Bluetooth. So common
 * tasks are done by code, and AI navigation waits for navigation training, v6.)
 *
 * Every skill is visible: it opens real screens/panels and the banner says each step.
 * Results are "done: <what happened>" or "error: <why>". Success is checked, never assumed.
 */
class Skills(
    private val ctx: Context,
    private val memory: Memory,
    private val overlay: Overlay,
    private val eyes: ScreenEyes,
    private val chats: ConversationLog,
) {

    /** A skill that fits the request; [banner] is shown while it runs. */
    /** [opens] = the app this step opens, so the next step of the same request happens inside it. */
    class Match(val name: String, val banner: String, val subject: String? = null, val opens: String? = null, val act: () -> String)

    /**
     * A question waiting for the user's answer ("Should I send it?", "Which number?").
     * [onAnswer] gets their words and returns a result, or null = "that wasn't an answer".
     * [windowMs] = how long Sally listens for the answer without the wake word.
     */
    class Ask(val kind: String, val windowMs: Long, val onAnswer: (String) -> String?)

    /** Set while a skill runs; the agent takes it and waits for the answer. */
    @Volatile var followUp: Ask? = null
    fun takeFollowUp() = followUp.also { followUp = null }

    /** Do [action] only after a "yes". */
    fun yesNo(action: () -> String) = Ask("yes/no", 6_000) { a ->
        when {
            YES.containsMatchIn(a) -> action()
            NO.containsMatchIn(a) -> "done: Okay, I won't"
            else -> null
        }
    }

    /** Finding things on screen: by name -> screenshot -> numbered labels (Picker.kt). */
    val picker = Picker(ctx, overlay, eyes, { followUp = it }, { numbersToDigits(it) })
    private fun hands() = picker.hands()

    private enum class Want { ON, OFF, TOGGLE, CHECK }

    private class Tile(val label: String, val words: List<String>, val settings: String? = null)

    // Quick Settings tiles, named as One UI 3 shows them (read off the A70: "Airplane,mode,Off.,Button").
    private val tiles = listOf(
        Tile("Wi-Fi", listOf("wifi", "wi-fi", "wi fi", "wireless"), Settings.ACTION_WIFI_SETTINGS),
        Tile("Bluetooth", listOf("bluetooth"), Settings.ACTION_BLUETOOTH_SETTINGS),
        Tile("Airplane mode", listOf("airplane mode", "aeroplane mode", "flight mode", "airplane"), Settings.ACTION_AIRPLANE_MODE_SETTINGS),
        Tile("Location", listOf("location", "gps", "location services"), Settings.ACTION_LOCATION_SOURCE_SETTINGS),
        Tile("Mobile data", listOf("mobile data", "cellular data", "data"), Settings.ACTION_DATA_ROAMING_SETTINGS),
        Tile("Mobile Hotspot", listOf("hotspot", "mobile hotspot", "tethering")),
        Tile("NFC", listOf("nfc", "contactless"), Settings.ACTION_NFC_SETTINGS),
        Tile("Do not disturb", listOf("do not disturb", "dnd")),
        Tile("Auto rotate", listOf("auto rotate", "auto-rotate", "autorotate", "rotation", "screen rotation")),
        Tile("Power saving", listOf("power saving", "power saving mode", "battery saver", "battery saving", "power saver")),
        Tile("Eye comfort shield", listOf("eye comfort", "eye comfort shield", "blue light filter", "blue light", "night light")),
        Tile("Always On Display", listOf("always on display", "always-on display", "aod")),
        Tile("Dolby Atmos", listOf("dolby atmos", "dolby")),
        Tile("Sync", listOf("sync", "auto sync")),
        Tile("Ultra data saving", listOf("ultra data saving", "ultra data")),
        Tile("Nearby Share", listOf("nearby share")),
        Tile("Quick Share", listOf("quick share")),
        Tile("Dark mode", listOf("dark mode", "night mode", "dark theme"), Settings.ACTION_DISPLAY_SETTINGS),
    )

    /** Which skill (if any) clearly handles this request. Null = let Sally's brain decide. */
    fun match(request: String): Match? {
        val g = clean(request)
        if (g.isEmpty()) return null
        screenCommand(g, request)?.let { return it }
        talkRequest(g, request)?.let { return it }
        flashRequest(g)?.let { return it }
        tileRequest(g)?.let { return it }
        alarmOrTimer(g)?.let { return it }
        volumeRequest(g)?.let { return it }
        ringerRequest(g)?.let { return it }
        brightnessRequest(g)?.let { return it }
        if (Regex("\\b(take a |take )?(screenshot|screen shot|screen capture)\\b|\\bcapture (the )?screen\\b").containsMatchIn(g))
            return Match("screenshot", "Taking a screenshot…") { screenshot() }
        if (Regex("\\b(battery|charge) (level|percentage|percent|status|left)\\b|\\bhow much (battery|charge)\\b|" +
                "^(what'?s|what is|check) (my |the )?(battery|charge)\\b|^battery$").containsMatchIn(g))
            return Match("battery", "Checking the battery…") { battery() }
        if (Regex("\\btake a (selfie|photo|picture|pic)\\b|^open (the )?camera( app)?$|\\bselfie\\b").containsMatchIn(g))
            return Match("camera", "Opening the camera…") { camera("selfie" in g, shoot = Regex("\\btake\\b").containsMatchIn(g)) }
        mediaRequest(g)?.let { return it }
        Regex("^(play|search for|search|find|watch|look for|show me)\\s+(.+?)\\s+(?:on|in)\\s+youtube$").find(g)?.let { r ->
            val play = r.groupValues[1] in setOf("play", "watch")
            return Match("youtube", if (play) "Finding it on YouTube…" else "Searching YouTube…") { youtube(r.groupValues[2], play) }
        }
        Regex("^(?:search|google)(?:\\s+the web|\\s+online|\\s+google|\\s+the internet)?(?:\\s+for)?\\s+(.+)$").find(g)
            ?.takeUnless { Regex("\\b(memory|my notes|you remember)\\b").containsMatchIn(g) }?.let { r ->
                return Match("web search", "Searching the web…") { webSearch(r.groupValues[1]) }
            }
        Regex("^play\\s+(?:some\\s+)?(.+)$").find(g)?.takeUnless { Regex("\\b(game|video)\\b").containsMatchIn(g) }?.let { r ->
            return Match("music", "Finding music…") { music(r.groupValues[1]) }
        }
        Regex("^(?:call|dial)\\s+(?!me\\b)(.+)$").find(g)?.let { r ->
            return Match("call", "Getting the number…") { call(r.groupValues[1]) }
        }
        // Matched on the original words, so the message keeps the user's capitals.
        Regex("^(?:text|message|sms|send (?:a )?(?:text|message|sms) to)\\s+(.+?)(?:\\s+(?:saying|that says|that)\\s+|\\s*:\\s*)(.+)$",
            RegexOption.IGNORE_CASE).find(clean(request, keepCase = true))
            ?.let { r -> return Match("text", "Writing the message…") { text(r.groupValues[1].lowercase(), r.groupValues[2]) } }
        Regex("^(?:open|go to|visit)\\s+((?:https?://)?[a-z0-9-]+(?:\\.[a-z0-9-]+)*\\.(?:com|org|net|in|io|dev|co|edu|gov|ai|me|app|info)(?:/\\S*)?)$")
            .find(g)?.let { r -> return Match("website", "Opening ${r.groupValues[1]}…") { website(r.groupValues[1]) } }
        Regex("^(?:navigate|get directions|directions|take me|drive me|guide me|show me the way)\\s+(?:to\\s+)?(.+)$").find(g)
            ?.takeUnless { Regex("^(settings|home|back|the home screen)$").matches(it.groupValues[1]) }?.let { r ->
                return Match("directions", "Getting directions…") { directions(r.groupValues[1]) }
            }
        Regex("^(?:open|launch|start)\\s+(?:the\\s+|my\\s+)?(.+?)(?:\\s+app)?$").find(g)?.let { r ->
            val target = r.groupValues[1]
            settingsScreen(target)?.let { action ->
                return Match("settings", "Opening ${title(target)}…") { open(Intent(action), "I've opened ${title(target)}") }
            }
            findApp(target)?.let { (label, intent) ->
                return Match("open app", "Opening $label…", opens = label) { open(intent, "I've opened $label") }
            }
        }
        return null
    }

    // ------------------------------------------------------------------ understanding requests

    /** Lowercase, no "hey Sally, can you … please". */
    private fun clean(request: String, keepCase: Boolean = false): String {
        var g = (if (keepCase) request else request.lowercase()).replace(Regex("[\"“”]"), "").trim().trimEnd('.', '!', '?', ' ')
        val lead = Regex("^(hey|hi|okay|ok|sally|please|can you|could you|would you|will you|i want you to|i'd like you to|i need you to)\\b[\\s,]*", RegexOption.IGNORE_CASE)
        while (lead.containsMatchIn(g)) g = g.replaceFirst(lead, "")
        // Common speech-to-text slips on the first word ("Oen YouTube" = "Open YouTube").
        g = g.replaceFirst(Regex("^(oen|opin|opan|oppen|o pen|oh pen|upon)\\b", RegexOption.IGNORE_CASE), "open")
        // Trailing fillers and her name ("can you hear me, Sally"), unless the name IS the point ("call me Sally").
        if (Regex("(call me|my name is|my name's)[\\s,]+sally$", RegexOption.IGNORE_CASE).containsMatchIn(g))
            return g.replace(Regex("([\\s,]+(please|for me|now|right now))+$", RegexOption.IGNORE_CASE), "").trim()
        return g.replace(Regex("([\\s,]+(please|for me|now|right now|sally|hey sally))+$", RegexOption.IGNORE_CASE), "").trim()
    }

    private fun title(s: String) = s.replaceFirstChar { it.uppercase() }

    private fun want(g: String): Want? {
        if (Regex("^(is|are|check|what'?s|what is)\\b").containsMatchIn(g)) return Want.CHECK
        if (Regex("^toggle\\b").containsMatchIn(g)) return Want.TOGGLE
        val on = Regex("\\b(turn|switch|put|flip)\\s+(\\S+\\s+){0,4}?on\\b|\\b(enable|activate)\\b|\\son$").containsMatchIn(g)
        val off = Regex("\\b(turn|switch|shut|put|flip)\\s+(\\S+\\s+){0,4}?off\\b|\\b(disable|deactivate)\\b|\\soff$").containsMatchIn(g)
        return when { on && !off -> Want.ON; off && !on -> Want.OFF; else -> null }
    }

    private fun tileRequest(g: String): Match? {
        val w = want(g) ?: return null
        val hits = tiles.flatMap { t -> t.words.filter { Regex("\\b${Regex.escape(it)}\\b").containsMatchIn(g) }.map { t to it } }
            .filterNot { (_, word) -> word == "data" && Regex("\\bdata (saver|saving|usage|roaming|limit|plan)").containsMatchIn(g) }
        val tile = hits.maxByOrNull { it.second.length }?.first ?: return null   // "wifi hotspot" -> Hotspot
        val verb = when (w) { Want.ON -> "Turning on"; Want.OFF -> "Turning off"; Want.TOGGLE -> "Switching"; Want.CHECK -> "Checking" }
        return Match("quick setting", "$verb ${tile.label}…", subject = tile.label) { quickToggle(tile, w) }
    }

    private fun screenCommand(g: String, request: String): Match? {
        fun global(action: Int, banner: String, done: String) = Match("screen", banner) { globalAction(action, done) }
        return when {
            Regex("^(go |press |hit )?back$|^go back\\b|^press (the )?back( button)?$").containsMatchIn(g) ->
                global(AccessibilityService.GLOBAL_ACTION_BACK, "Going back…", "Went back")
            Regex("^(go )?(to )?(the )?home( screen)?$|^go home\\b|^press (the )?home( button)?$").containsMatchIn(g) ->
                global(AccessibilityService.GLOBAL_ACTION_HOME, "Going home…", "You're on the home screen")
            Regex("^(show|open|go to)( me)? (my |the )?(recent apps|recents|app switcher|open apps)$").containsMatchIn(g) ->
                global(AccessibilityService.GLOBAL_ACTION_RECENTS, "Showing recent apps…", "Here are your recent apps")
            Regex("^(show|open|pull down|check)( me)? (my |the )?notifications?( panel| shade)?$").containsMatchIn(g) ->
                global(AccessibilityService.GLOBAL_ACTION_NOTIFICATIONS, "Opening notifications…", "Here are your notifications")
            Regex("^(show|open|pull down)( me)? (the )?quick settings$").containsMatchIn(g) ->
                global(AccessibilityService.GLOBAL_ACTION_QUICK_SETTINGS, "Opening Quick Settings…", "Here are your Quick Settings")
            Regex("^lock (the |my )?(screen|phone|device)$").containsMatchIn(g) ->
                global(AccessibilityService.GLOBAL_ACTION_LOCK_SCREEN, "Locking the screen…", "The screen is locked")
            Regex("^(what'?s|what is) on (my |the |this )?screen$|^read (the |my |this )?screen( to me| out loud| aloud)?$|" +
                "^read (this|it)( to me| out| out loud| aloud)?$").containsMatchIn(g) ->
                Match("screen", "Reading the screen…") { readScreen() }
            Regex("^(show|put|draw|add)( the)? (numbers|labels|number labels|numbered labels)( on( the)? screen)?$|" +
                "^(number|label) (the|everything on the) screen$|^show me the numbers$").containsMatchIn(g) ->
                Match("screen", "Numbering the screen…") { picker.showNumbers() }
            Regex("^(show|open|start|use|turn on)( the| a| my)? (pointer|cursor|mouse|grid|crosshair)( mode)?$|^(pointer|mouse|cursor) mode$|" +
                "^move the (pointer|cursor|mouse)$").containsMatchIn(g) ->
                Match("screen", "Showing the pointer…") { picker.startPointer() }
            Regex("^(skip|close)( the| this)? ad(s|vert|vertisement)?$|^skip (it|this)$").containsMatchIn(g) ->
                Match("screen", "Skipping the ad…") { picker.skipAdNow() }
            Regex("^(pull|drag|swipe) down from( the)? top$|^pull down( the)?( notification| notifications)?( shade| bar| panel)?$").containsMatchIn(g) ->
                Match("screen", "Pulling down from the top…") { pullDown() }
            Regex("^(swipe|drag)( left| right| up| down)?$").containsMatchIn(g) -> {
                val dir = g.removePrefix("swipe").removePrefix("drag").trim().ifEmpty { "left" }
                Match("screen", "Swiping $dir…") { swipe(dir) }
            }
            Regex("^scroll( down| up)?$").containsMatchIn(g) -> {
                val down = "up" !in g
                Match("screen", "Scrolling ${if (down) "down" else "up"}…") { scroll(down) }
            }
            else -> {
                Regex("^(?:where'?s|where is|point (?:at|to)|show me where)\\s+(?:the\\s+)?(.+?)(?:\\s+is)?(?:\\s+(?:button|icon|option|tab))?$").find(g)?.let { r ->
                    return Match("screen", "Looking for \"${r.groupValues[1]}\"…") { picker.point(r.groupValues[1]) }
                }
                Regex("^(?:long press|long-press|press and hold|hold)(?: on)?(?: the)?\\s+(.+?)(?:\\s+(?:button|icon|option|tab))?$").find(g)?.let { r ->
                    return Match("screen", "Looking for \"${r.groupValues[1]}\"…") { picker.longPress(r.groupValues[1]) }
                }
                Regex("^drag\\s+(?:the\\s+)?(.+?)\\s+(?:to|onto|into|over to)\\s+(?:the\\s+)?(.+)$").find(g)?.let { r ->
                    return Match("screen", "Dragging…") { picker.drag(r.groupValues[1], r.groupValues[2]) }
                }
                Regex("^(?:tap|click|press|select|hit|touch)(?: on)?(?: the)?\\s+(.+?)(?:\\s+(?:button|option|tab|icon))?$").find(g)?.let { r ->
                    return Match("screen", "Looking for \"${r.groupValues[1]}\"…") { tapLabel(r.groupValues[1]) }
                }
                if (Regex("^type\\s+.+").containsMatchIn(g)) {
                    // Type the user's own words, capitals kept.
                    val words = Regex("(?i)\\btype\\s+(.+?)[.!?]?$").find(request)?.groupValues?.get(1)
                        ?: g.removePrefix("type").trim()
                    return Match("screen", "Typing…") { typeText(words) }
                }
                null
            }
        }
    }

    private fun alarmOrTimer(g: String): Match? {
        val t = numbersToDigits(g)
        if (Regex("\\btimers?\\b").containsMatchIn(t)) {
            if (Regex("\\b(cancel|stop|delete|remove|show|check)\\b").containsMatchIn(t))
                return Match("timer", "Opening your timers…") { open(Intent(AlarmClock.ACTION_SHOW_TIMERS), "I've opened your timers") }
            parseDuration(t)?.let { secs -> return Match("timer", "Starting a ${say(secs)} timer…") { setTimer(secs) } }
        }
        if (Regex("\\balarms?\\b|\\bwake me\\b").containsMatchIn(t)) {
            if (Regex("\\b(cancel|stop|delete|remove|show|check|turn off|list)\\b").containsMatchIn(t))
                return Match("alarm", "Opening your alarms…") { open(Intent(AlarmClock.ACTION_SHOW_ALARMS), "I've opened your alarms") }
            parseTime(t)?.let { (h, m) -> return Match("alarm", "Setting an alarm for ${clock(h, m)}…") { setAlarm(h, m) } }
        }
        return null
    }

    private fun volumeRequest(g: String): Match? {
        if (!Regex("\\bvolume\\b|\\b(louder|quieter|mute|unmute)\\b").containsMatchIn(g)) return null
        val t = numbersToDigits(g)
        Regex("\\b(?:to|at)\\s+(\\d{1,3})\\s*(%|percent)?").find(t)?.let { r ->
            return Match("volume", "Setting the volume…") { setVolume(r.groupValues[1].toInt(), r.groupValues[2].isNotEmpty()) }
        }
        if (Regex("\\b(max|maximum|full|all the way up)\\b").containsMatchIn(t)) return Match("volume", "Volume to max…") { setVolume(100, true) }
        if (Regex("\\bhalf\\b").containsMatchIn(t)) return Match("volume", "Volume to half…") { setVolume(50, true) }
        val d = when {
            Regex("\\bunmute\\b").containsMatchIn(t) -> AudioManager.ADJUST_UNMUTE
            Regex("\\bmute\\b").containsMatchIn(t) -> AudioManager.ADJUST_MUTE
            Regex("\\b(up|louder|increase|raise)\\b").containsMatchIn(t) -> AudioManager.ADJUST_RAISE
            Regex("\\b(down|quieter|decrease|lower|reduce)\\b").containsMatchIn(t) -> AudioManager.ADJUST_LOWER
            else -> return null
        }
        return Match("volume", "Changing the volume…") { volume(d) }
    }

    private fun mediaRequest(g: String): Match? {
        val key = when {
            Regex("^(pause|stop)( the)?( music| song| video| playback| playing)?$").containsMatchIn(g) -> KeyEvent.KEYCODE_MEDIA_PAUSE
            Regex("^(play )?(the )?(next|skip)( song| track| video)?$|^skip (this|the) (song|track)$").containsMatchIn(g) -> KeyEvent.KEYCODE_MEDIA_NEXT
            Regex("^(play )?(the )?(previous|last)( song| track| video)$").containsMatchIn(g) -> KeyEvent.KEYCODE_MEDIA_PREVIOUS
            Regex("^(resume|continue|unpause)( the)?( music| song| video| playing| playback)?$|^play$").containsMatchIn(g) -> KeyEvent.KEYCODE_MEDIA_PLAY
            else -> return null
        }
        return Match("media", "Controlling playback…") { media(key) }
    }

    /** Speech-to-text writes numbers as words ("six thirty"): turn them into digits ("6 30"). */
    fun numbersToDigits(text: String): String {
        val small = listOf("zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten", "eleven",
            "twelve", "thirteen", "fourteen", "fifteen", "sixteen", "seventeen", "eighteen", "nineteen")
        val tens = mapOf("twenty" to 20, "thirty" to 30, "forty" to 40, "fifty" to 50, "sixty" to 60, "seventy" to 70,
            "eighty" to 80, "ninety" to 90)
        val toks = text.split(Regex("[\\s,;!?-]+|\\.(?!\\d)")).filter { it.isNotEmpty() }   // "four," -> "four"
        val out = mutableListOf<String>()
        var i = 0
        while (i < toks.size) {
            val w = toks[i]
            val next = toks.getOrNull(i + 1)?.let { small.indexOf(it) } ?: -1
            when {
                w in tens -> if (next in 1..9) { out.add((tens.getValue(w) + next).toString()); i += 2 } else { out.add(tens.getValue(w).toString()); i++ }
                w == "oh" && out.lastOrNull()?.all { it.isDigit() } == true && next in 1..9 -> { out.add("0$next"); i += 2 }
                small.indexOf(w) >= 0 -> { out.add(small.indexOf(w).toString()); i++ }
                else -> { out.add(w); i++ }
            }
        }
        return out.joinToString(" ")
    }

    /** "10 minutes", "an hour and 30 minutes", "half an hour" -> seconds. */
    private fun parseDuration(t: String): Int? {
        val s = t.replace(Regex("\\bhalf an? hour\\b"), "30 minutes").replace(Regex("\\ban? hour and a half\\b"), "90 minutes")
        var secs = 0
        for (r in Regex("\\b(\\d+|an?)\\s*(hours?|hrs?|minutes?|mins?|seconds?|secs?)\\b").findAll(s)) {
            val n = r.groupValues[1].toIntOrNull() ?: 1
            secs += n * when (r.groupValues[2][0]) { 'h' -> 3600; 'm' -> 60; else -> 1 }
        }
        return secs.takeIf { it > 0 }
    }

    /** The alarm time: "6:30", "6 30 am", "7 pm", "half past 6", "noon", "in 20 minutes". */
    private fun parseTime(t: String): Pair<Int, Int>? {
        val g = t.replace(Regex("\\bo'? ?clock\\b"), "")
        Regex("\\bin\\s+((?:\\d+|an?)\\s*(?:hours?|hrs?|minutes?|mins?)(?:\\s+and\\s+\\d+\\s*(?:minutes?|mins?))?|half an? hour)").find(g)?.let { r ->
            val secs = parseDuration(r.groupValues[1]) ?: return null
            val at = LocalTime.now().plusSeconds(secs.toLong() + 59).withSecond(0)
            return at.hour to at.minute
        }
        if (Regex("\\b(noon|midday)\\b").containsMatchIn(g)) return 12 to 0
        if (Regex("\\bmidnight\\b").containsMatchIn(g)) return 0 to 0
        val evening = Regex("\\b(evening|tonight|night|afternoon)\\b").containsMatchIn(g)
        fun hour(h: Int, ampm: String): Int = when {
            ampm.startsWith("p") && h < 12 -> h + 12
            ampm.startsWith("a") && h == 12 -> 0
            ampm.isEmpty() && h in 1..11 && evening -> h + 12
            else -> h
        }
        val ap = "((?:a\\.? ?m\\.?|p\\.? ?m\\.?)(?![a-z]))"   // one group, so "$ap?" is valid
        Regex("\\b(half|quarter) past (\\d{1,2})\\s*$ap?").find(g)?.let { r ->
            return hour(r.groupValues[2].toInt(), r.groupValues[3]) to (if (r.groupValues[1] == "half") 30 else 15)
        }
        Regex("\\bquarter to (\\d{1,2})\\s*$ap?").find(g)?.let { r ->
            return (hour(r.groupValues[1].toInt(), r.groupValues[2]) + 23) % 24 to 45
        }
        val after = Regex("\\b(alarms?|wake me( up)?)\\b").find(g)?.let { g.substring(it.range.last + 1) } ?: g
        val r = Regex("\\b(\\d{1,2})(?:[:.]|\\s)?(\\d{2})?\\s*$ap?").find(after) ?: return null
        val h = hour(r.groupValues[1].toInt(), r.groupValues[3].lowercase())
        val m = r.groupValues[2].toIntOrNull() ?: 0
        return if (h in 0..23 && m in 0..59) h to m else null
    }

    private fun clock(h: Int, m: Int) = "%d:%02d %s".format(if (h % 12 == 0) 12 else h % 12, m, if (h < 12) "AM" else "PM")

    private fun say(secs: Int): String = when {
        secs % 3600 == 0 -> "${secs / 3600} hour${if (secs != 3600) "s" else ""}"
        secs % 60 == 0 -> "${secs / 60} minute${if (secs != 60) "s" else ""}"
        else -> "$secs second${if (secs != 1) "s" else ""}"
    }

    // ------------------------------------------------------------------ talking: the clock, past chats, the user's name

    private fun talkRequest(g: String, request: String): Match? {
        if (Regex("^(what'?s|what is|tell me)( the)? time( is it)?( now| right now)?$|^what time is it( now| right now)?$|" +
                "^(the )?time$|^do you know (the|what) time( it is)?$").containsMatchIn(g))
            return Match("time", "Checking the clock…") { LocalTime.now().let { "done: It's ${clock(it.hour, it.minute)}" } }
        if (Regex("^(what'?s|what is|tell me)( the| today'?s)? date( today)?$|^(what|which) day is (it|today)( today)?$|^what'?s today$").containsMatchIn(g))
            return Match("date", "Checking the date…") {
                "done: It's " + LocalDate.now().format(DateTimeFormatter.ofPattern("EEEE, MMMM d", Locale.US))
            }
        if (isRecap(g)) return Match("recap", "Looking back at our chats…") { recap(g) }
        if (Regex("^((can|do) you )?hear me$|^are you (there|listening|awake)$|^you there$").containsMatchIn(g))
            return Match("hello", "Listening…") { "done: Yes, I can hear you. What can I do for you?" }
        if (Regex("^(what'?s|what is) (playing|this song|the song|on)( now| right now)?$|^what song is (this|playing)$|^who sings (this|it)$").containsMatchIn(g))
            return Match("now playing", "Checking what's playing…") {
                when {
                    !NowPlaying.allowed(ctx) -> "error: I need notification access to see that. Open my app and tap Allow notification access"
                    else -> NowPlaying.current(ctx)?.let { "done: It's ${it.title}" + if (it.artist.isNotEmpty()) " by ${it.artist}" else "" }
                        ?: "done: Nothing is playing right now"
                }
            }
        Regex("^(?:my name is|my name's|call me)\\s+([A-Za-z][A-Za-z'-]{1,30}(?:\\s+[A-Za-z][A-Za-z'-]{1,30})?)$", RegexOption.IGNORE_CASE)
            .find(clean(request, keepCase = true))?.let { r ->
                val name = r.groupValues[1].split(" ").joinToString(" ") { w -> w.replaceFirstChar { it.uppercase() } }
                if (Regex("^(not|a|an|the|secret|private|none)\\b", RegexOption.IGNORE_CASE).containsMatchIn(name)) return null
                return Match("name", "Remembering your name…") { rememberName(name) }
            }
        if (Regex("^(what'?s|what is|tell me|do you know|say|remember) my name\\b|^who am i$").containsMatchIn(g))
            return Match("name", "Checking my memory…") { myName() }
        return null
    }

    private fun isRecap(g: String) = Regex("\\bwhat (did|have) (we|i|you) (talk(ed)?|discuss(ed)?|chat(ted)?|say|said|ask(ed)?|do|done)\\b|" +
        "\\bsummar(y|ize|ise)\\b.*\\b(chats?|conversations?|talks?|day|today|yesterday)\\b|\\brecap\\b|" +
        "\\b(our|the) (past|previous|earlier|last) (chat|conversation)s?\\b|\\bwhat (were we|was i) (talking|saying)\\b").containsMatchIn(g)

    /** "What did we talk about (today / yesterday / this morning / in the last hour)?", from the saved chat log. */
    private fun recap(g: String): String {
        val zone = ZoneId.systemDefault()
        val now = LocalDateTime.now()
        val today = now.toLocalDate().atStartOfDay()
        fun ms(t: LocalDateTime) = t.atZone(zone).toInstant().toEpochMilli()
        val (from, to, label) = when {
            "yesterday" in g -> Triple(ms(today.minusDays(1)), ms(today), "yesterday")
            "this morning" in g -> Triple(ms(today.plusHours(4)), ms(today.plusHours(12)), "this morning")
            Regex("\\b(last|past) hour\\b").containsMatchIn(g) -> Triple(ms(now.minusHours(1)), ms(now), "in the last hour")
            "today" in g -> Triple(ms(today), ms(now), "today")
            else -> Triple(0L, ms(now), "")
        }
        val turns = chats.all().filter { it.at in from..to && !it.you.startsWith("(") && !isRecap(clean(it.you)) }
        if (turns.isEmpty()) return "done: " + if (label.isEmpty()) "We haven't talked before" else "We didn't talk $label"
        val shown = turns.takeLast(3)
        val items = shown.joinToString(". ") { t ->
            val at = LocalDateTime.ofInstant(Instant.ofEpochMilli(t.at), zone)
            val day = when (at.toLocalDate()) {
                now.toLocalDate() -> ""
                now.toLocalDate().minusDays(1) -> "yesterday "
                else -> at.format(DateTimeFormatter.ofPattern("MMMM d ", Locale.US))
            }
            "${day}at ${clock(at.hour, at.minute)} you said: ${t.you.trim().trimEnd('.', '?', '!').take(70)}".replaceFirstChar { it.uppercase() }
        }
        val count = if (turns.size == 1) "once" else "${turns.size} times"
        val head = if (label.isEmpty()) "We've talked $count" else "${label.replaceFirstChar { it.uppercase() }} we talked $count"
        return "done: $head. ${if (turns.size > 3) "The last three: " else ""}$items"
    }

    private fun rememberName(name: String): String {
        memory.replace("The user's name is", "The user's name is $name.")
        return "done: Nice to meet you, $name! I'll remember your name"
    }

    private fun myName(): String {
        val fact = memory.all().lastOrNull { it.startsWith("The user's name is") }
            ?: return "done: You haven't told me your name yet. Just say: my name is, and then your name"
        return "done: Your name is ${fact.removePrefix("The user's name is").trim().trimEnd('.')}"
    }

    private fun flashRequest(g: String): Match? {
        if (!Regex("\\b(flash ?light|torch)\\b").containsMatchIn(g)) return null
        val w = want(g) ?: return null
        if (w != Want.ON && w != Want.OFF) return null
        return Match("flashlight", "Turning ${if (w == Want.ON) "on" else "off"} the flashlight…", subject = "the flashlight") { torch(w == Want.ON) }
    }

    private fun torch(on: Boolean): String {
        val cm = ctx.getSystemService(CameraManager::class.java)
        val id = cm.cameraIdList.firstOrNull { cm.getCameraCharacteristics(it).get(CameraCharacteristics.FLASH_INFO_AVAILABLE) == true }
            ?: return "error: this phone has no flashlight"
        cm.setTorchMode(id, on)
        return "done: The flashlight is ${if (on) "on" else "off"}"
    }

    // ------------------------------------------------------------------ trying anyway (no skill for the task)

    /** Screens Android can open directly, by what the task is about. */
    private val shortcuts = listOf(
        Regex("\\b(wall ?paper|background|lock ?screen (picture|image|photo))") to (Intent.ACTION_SET_WALLPAPER to "the wallpaper picker"),
        Regex("\\b(ringtone|ring tone|notification sound|alarm sound)") to (Settings.ACTION_SOUND_SETTINGS to "Sound settings"),
        Regex("\\blanguage") to (Settings.ACTION_LOCALE_SETTINGS to "Language settings"),
        Regex("\\bkeyboard") to (Settings.ACTION_INPUT_METHOD_SETTINGS to "Keyboard settings"),
        Regex("\\b(font|text size|screen timeout|display)") to (Settings.ACTION_DISPLAY_SETTINGS to "Display settings"),
        Regex("\\b(date|time zone|timezone)") to (Settings.ACTION_DATE_SETTINGS to "Date and time settings"),
        Regex("\\b(storage|free up space|space left)") to (Settings.ACTION_INTERNAL_STORAGE_SETTINGS to "Storage settings"),
        Regex("\\b(uninstall|app info|installed apps)") to (Settings.ACTION_APPLICATION_SETTINGS to "the app list"),
        Regex("\\b(default apps?|default browser)") to (Settings.ACTION_MANAGE_DEFAULT_APPS_SETTINGS to "Default apps"),
        Regex("\\b(password|pin|fingerprint|face unlock|screen lock|security)") to (Settings.ACTION_SECURITY_SETTINGS to "Security settings"),
        Regex("\\b(privacy|permissions?)") to (Settings.ACTION_PRIVACY_SETTINGS to "Privacy settings"),
        Regex("\\b(accounts?|google account|sync)") to (Settings.ACTION_SYNC_SETTINGS to "Accounts"),
        Regex("\\b(software update|update the phone|about (the )?phone|android version)") to (Settings.ACTION_DEVICE_INFO_SETTINGS to "About phone"),
        Regex("\\bvpn") to (Settings.ACTION_VPN_SETTINGS to "VPN settings"),
        Regex("\\baccessibility") to (Settings.ACTION_ACCESSIBILITY_SETTINGS to "Accessibility settings"),
    )

    /**
     * No skill does this task. Before saying "I can't", TRY: a screen Android opens directly
     * (wallpaper, ringtones…), else Settings' own search with the task's key words, else the app
     * the task names. Each leaves the user one tap away, with numbers or the pointer to finish.
     */
    fun tryAnyway(goal: String): String? {
        val g = goal.lowercase()
        shortcuts.firstOrNull { it.first.containsMatchIn(g) }?.second?.let { (action, name) ->
            val r = open(Intent(action), "")
            if (!r.startsWith("error")) return "I've opened $name. Tell me what to tap, or say show numbers."
        }
        appIn(goal)?.let { (label, intent) ->
            if (!open(intent, "").startsWith("error")) {
                // Was there more to the task than opening the app?
                val rest = Memory.words(goal.lowercase()) - Memory.words(label.lowercase()) -
                    setOf("open", "launch", "start", "app", "want", "like", "need", "oen", "opin", "opan")
                return if (rest.isEmpty()) "I've opened $label."
                else "I've opened $label. I can't do the rest by myself yet, so tell me what to tap, or say show numbers."
            }
        }
        if (Regex("\\b(change|set|enable|disable|turn|adjust|increase|decrease|switch|setting|settings|mode)\\b").containsMatchIn(g))
            settingsSearch(goal)?.let { return it }
        return null
    }

    /** Open Settings, tap its search, type the task's key words, and read out what it found. */
    private fun settingsSearch(goal: String): String? {
        val a = hands() ?: return null
        val words = goal.lowercase().replace(Regex("[^a-z0-9 ]"), " ").split(" ").filter {
            it.length > 2 && it !in setOf("change", "set", "enable", "disable", "turn", "adjust", "increase", "decrease", "switch",
                "the", "my", "for", "and", "please", "can", "you", "settings", "setting", "phone", "off", "make", "want")
        }.take(3).joinToString(" ")
        if (words.isEmpty()) return null
        overlay.show(Mood.ACTING, "Searching Settings for $words…")
        if (open(Intent(Settings.ACTION_SETTINGS), "").startsWith("error")) return null
        val search = a.waitFor(3000) { n -> SallyAccessibility.norm(a.label(n)).let { it == "search" || it == "search settings" } }
            ?: return null
        a.tap(search)
        a.waitFor(2500) { it.isEditable } ?: return null
        a.typeText(words)
        Thread.sleep(1800)       // let the results come in
        val skip = setOf("search", "settings", "navigate up", "back", "clear", words.lowercase())
        val found = a.visibleNodes().filter { it.packageName?.toString()?.contains("settings") == true && !it.isEditable }
            .mapNotNull { it.text?.toString()?.trim() }.filter { it.length in 3..40 && it.lowercase() !in skip }.distinct().take(4)
        if (found.isEmpty()) return "I searched Settings for $words, but nothing came up. Tell me another word to try."
        return "Settings found ${found.joinToString(", ")}. Which one? Say tap, and its name."
    }

    /** An app named in a sentence ("…in YouTube…"), for when Sally can't do the whole task: at least open it. */
    fun appIn(text: String): Pair<String, Intent>? {
        val pm = ctx.packageManager
        val apps = pm.queryIntentActivities(Intent(Intent.ACTION_MAIN).addCategory(Intent.CATEGORY_LAUNCHER), 0)
            .map { it.loadLabel(pm).toString() to it }
        val words = text.lowercase().split(Regex("[^a-z0-9]+")).filter { it.isNotEmpty() }
        for (n in 3 downTo 1) for (i in 0..words.size - n) {
            val w = words.subList(i, i + n).joinToString(" ")
            if (w.length < 4) continue
            apps.firstOrNull { (label, _) -> label.lowercase() == w || label.lowercase() == "$w app" }?.let { (label, ri) ->
                return label to Intent(Intent.ACTION_MAIN).addCategory(Intent.CATEGORY_LAUNCHER)
                    .setClassName(ri.activityInfo.packageName, ri.activityInfo.name)
            }
        }
        return null
    }

    // ------------------------------------------------------------------ Quick Settings switches

    private fun tilePattern(label: String) =
        Regex("^" + label.split(" ").joinToString("[ ,]+") { Regex.escape(it) } + ",.*Button$", RegexOption.IGNORE_CASE)

    private fun tileState(desc: String): Boolean? =
        Regex(",(On|Off)\\.(,|$)", RegexOption.IGNORE_CASE).find(desc)?.groupValues?.get(1)?.equals("On", ignoreCase = true)

    private fun shadeOpen(a: SallyAccessibility) = a.visibleNodes().any {
        it.viewIdResourceName == QS_PAGER || (it.packageName == "com.android.systemui" && Regex(",(On|Off)\\.,").containsMatchIn(a.label(it)))
    }

    private fun closeShade(a: SallyAccessibility) {
        repeat(2) {
            if (shadeOpen(a)) { a.global(AccessibilityService.GLOBAL_ACTION_BACK); Thread.sleep(450) }
        }
    }

    /** Open Quick Settings, find the switch BY ITS NAME, tap it only if needed, and check it changed. */
    private fun quickToggle(tile: Tile, want: Want): String {
        val a = hands() ?: return guideToggle(tile, want)
        val pattern = tilePattern(tile.label)
        overlay.show(Mood.ACTING, "Opening Quick Settings…")
        a.global(AccessibilityService.GLOBAL_ACTION_QUICK_SETTINGS)
        fun find(): AccessibilityNodeInfo? = a.visibleNodes().firstOrNull { pattern.matches(a.label(it)) }
        var node = a.waitFor(1500) { pattern.matches(a.label(it)) }
        // The switch may be on the other page of Quick Settings.
        for (forward in listOf(true, true, false, false, false)) {
            if (node != null) break
            overlay.show(Mood.ACTING, "Looking for ${tile.label}…")
            if (a.scroll(forward, QS_PAGER)) { Thread.sleep(650); node = find() }
        }
        if (node == null) {
            closeShade(a)
            tile.settings?.let { action ->
                return if (open(Intent(action), "").startsWith("error")) "error: I couldn't find a ${tile.label} switch on this phone"
                else "error: there's no ${tile.label} switch in Quick Settings, so I've opened its settings for you"
            }
            return "error: I couldn't find a ${tile.label} switch on this phone"
        }
        val before = tileState(a.label(node))
        if (want == Want.CHECK || (want == Want.ON && before == true) || (want == Want.OFF && before == false)) {
            Thread.sleep(500)   // let the user see the panel
            closeShade(a)
            val state = when (before) { true -> "on"; false -> "off"; null -> "in an unknown state" }
            return if (want == Want.CHECK) "done: ${tile.label} is $state" else "done: ${tile.label} is already $state"
        }
        overlay.show(Mood.ACTING, "Tapping ${tile.label}…")
        if (!a.tap(node)) { closeShade(a); return "error: the ${tile.label} switch didn't respond" }
        // Some switches ask first (e.g. "Turn off mobile data?").
        a.waitFor(700) { n -> Regex("^(turn off|turn on|ok|allow|enable|disable)$", RegexOption.IGNORE_CASE).matches(a.label(n).trim()) }
            ?.let { overlay.show(Mood.ACTING, "Confirming…"); a.tap(it) }
        val target = when (want) { Want.ON -> true; Want.OFF -> false; else -> before?.not() }
        val end = System.currentTimeMillis() + 3000
        var now = find()?.let { tileState(a.label(it)) }
        while (now != target && System.currentTimeMillis() < end) { Thread.sleep(200); now = find()?.let { tileState(a.label(it)) } }
        closeShade(a)
        return when {
            now == null -> "done: I tapped ${tile.label}"
            target != null && now != target -> "error: I tapped ${tile.label} but it's still ${if (now) "on" else "off"}"
            else -> "done: ${tile.label} is ${if (now) "on" else "off"}"
        }
    }

    /** Without screen control: open that setting's own page and point at its switch. */
    private fun guideToggle(tile: Tile, want: Want): String {
        val action = tile.settings ?: return "error: I need screen control to change ${tile.label}. Turn on Sally in Settings, then Accessibility"
        val opened = open(Intent(action), "")
        if (opened.startsWith("error")) return opened
        val todo = when (want) { Want.ON -> "turn it on"; Want.OFF -> "turn it off"; Want.CHECK -> "check it"; Want.TOGGLE -> "switch it" }
        Thread.sleep(1500)
        val shot = eyes.capture() ?: return "done: I've opened the ${tile.label} settings. Tap the switch to $todo"
        val seen = eyes.read(shot)
        val sw = seen.firstOrNull { SallyAccessibility.norm(it.text) in setOf("on", "off") } ?: eyes.find(seen, tile.label)
            ?: return "done: I've opened the ${tile.label} settings. Tap the switch to $todo"
        overlay.point(sw.box, "Tap here")
        if (picker.marksHidden()) return "done: I've opened the ${tile.label} settings. The switch is ${picker.whereIs(sw.box)}. Tap it to $todo"
        return "done: I've opened the ${tile.label} settings. Tap the switch I'm pointing at to $todo"
    }

    // ------------------------------------------------------------------ direct screen commands

    private fun globalAction(action: Int, done: String): String {
        val a = hands() ?: return NO_SCREEN_CONTROL
        if (action == AccessibilityService.GLOBAL_ACTION_LOCK_SCREEN) { overlay.hide(); Thread.sleep(300) }
        return if (a.global(action)) "done: $done" else "error: the phone didn't let me do that"
    }

    private fun scroll(down: Boolean): String {
        val a = hands() ?: return NO_SCREEN_CONTROL
        return if (a.scroll(down)) "done: Scrolled ${if (down) "down" else "up"}" else "error: there's nothing to scroll here"
    }

    private fun tapLabel(label: String): String = picker.tap(label)

    private fun pullDown(): String {
        val a = hands() ?: return Picker.NEED_HANDS
        return if (a.pullFromTop()) "done: Pulled down from the top" else "error: the swipe didn't work"
    }

    private fun typeText(text: String): String {
        val a = hands() ?: return NO_SCREEN_CONTROL
        return if (a.typeText(text)) "done: I typed it" else "error: I can't find a text box on the screen"
    }

    // ------------------------------------------------------------------ other skills

    /** Ask the Clock app, then CHECK: Android's "next alarm" must now be this time. */
    private fun setAlarm(h: Int, m: Int): String {
        val r = open(Intent(AlarmClock.ACTION_SET_ALARM).putExtra(AlarmClock.EXTRA_HOUR, h).putExtra(AlarmClock.EXTRA_MINUTES, m)
            .putExtra(AlarmClock.EXTRA_SKIP_UI, false), "")
        if (r.startsWith("error")) return r
        val now = LocalDateTime.now()
        var at = now.withHour(h).withMinute(m).withSecond(0).withNano(0)
        if (!at.isAfter(now)) at = at.plusDays(1)
        val want = at.atZone(ZoneId.systemDefault()).toInstant().toEpochMilli()
        val am = ctx.getSystemService(AlarmManager::class.java)
        val end = System.currentTimeMillis() + 3000
        while (System.currentTimeMillis() < end) {
            val next = am.nextAlarmClock?.triggerTime
            if (next != null && abs(next - want) < 60_000) return "done: Alarm set for ${clock(h, m)}"
            Thread.sleep(250)
        }
        return "done: I've asked the Clock app for a ${clock(h, m)} alarm. Check that it's there"
    }

    private fun setTimer(secs: Int): String = open(
        Intent(AlarmClock.ACTION_SET_TIMER).putExtra(AlarmClock.EXTRA_LENGTH, secs).putExtra(AlarmClock.EXTRA_SKIP_UI, false),
        "Timer started for ${say(secs)}")

    private fun volume(direction: Int): String {
        val am = ctx.getSystemService(AudioManager::class.java)
        val steps = if (direction == AudioManager.ADJUST_RAISE || direction == AudioManager.ADJUST_LOWER) 2 else 1
        repeat(steps) { am.adjustStreamVolume(AudioManager.STREAM_MUSIC, direction, AudioManager.FLAG_SHOW_UI) } // shows the volume bar
        return when (direction) {
            AudioManager.ADJUST_MUTE -> "done: Media is muted"
            AudioManager.ADJUST_UNMUTE -> "done: Media sound is back on"
            else -> "done: Volume is at ${volumePct(am)}%"
        }
    }

    private fun setVolume(n: Int, percent: Boolean): String {
        val am = ctx.getSystemService(AudioManager::class.java)
        val max = am.getStreamMaxVolume(AudioManager.STREAM_MUSIC)
        val level = if (percent || n > max) (n.coerceIn(0, 100) * max + 50) / 100 else n
        am.setStreamVolume(AudioManager.STREAM_MUSIC, level.coerceIn(0, max), AudioManager.FLAG_SHOW_UI)
        return "done: Volume is at ${volumePct(am)}%"
    }

    private fun volumePct(am: AudioManager) =
        100 * am.getStreamVolume(AudioManager.STREAM_MUSIC) / am.getStreamMaxVolume(AudioManager.STREAM_MUSIC)

    private fun media(key: Int): String {
        val am = ctx.getSystemService(AudioManager::class.java)
        am.dispatchMediaKeyEvent(KeyEvent(KeyEvent.ACTION_DOWN, key))
        am.dispatchMediaKeyEvent(KeyEvent(KeyEvent.ACTION_UP, key))
        return when (key) {
            KeyEvent.KEYCODE_MEDIA_PAUSE -> "done: Paused"
            KeyEvent.KEYCODE_MEDIA_NEXT -> "done: Skipped to the next one"
            KeyEvent.KEYCODE_MEDIA_PREVIOUS -> "done: Went back to the previous one"
            else -> "done: Playing"
        }
    }

    private fun screenshot(): String {
        val a = hands() ?: return NO_SCREEN_CONTROL
        overlay.hide()            // keep Sally's glow out of the picture
        Thread.sleep(700)
        return if (a.global(AccessibilityService.GLOBAL_ACTION_TAKE_SCREENSHOT)) "done: Screenshot taken" else "error: the screenshot didn't work"
    }

    private fun battery(): String {
        val bm = ctx.getSystemService(BatteryManager::class.java)
        val pct = bm.getIntProperty(BatteryManager.BATTERY_PROPERTY_CAPACITY)
        return "done: Your battery is at $pct%" + if (bm.isCharging) " and charging" else ""
    }

    /** Open the camera; for "take a photo/selfie", also press the on-screen shutter button. */
    private fun camera(selfie: Boolean, shoot: Boolean): String {
        val i = Intent(MediaStore.INTENT_ACTION_STILL_IMAGE_CAMERA)
        if (selfie) i.putExtra("android.intent.extras.CAMERA_FACING", 1).putExtra("android.intent.extras.LENS_FACING_FRONT", 1)
            .putExtra("android.intent.extra.USE_FRONT_CAMERA", true)
        val opened = open(i, "The camera is open")
        val a = hands()
        if (opened.startsWith("error") || !shoot || a == null) return if (opened.startsWith("error") || !shoot) opened else "$opened. Tap the shutter"
        overlay.show(Mood.ACTING, "Finding the shutter button…")
        val shutter = a.waitFor(4000) { n ->
            Regex("^(take (a )?(picture|photo|selfie)|shutter|capture|camera button)\\b").containsMatchIn(SallyAccessibility.norm(a.label(n)))
        } ?: return "$opened. I couldn't find the shutter button, so tap it yourself"
        Thread.sleep(800)   // let the camera focus
        overlay.show(Mood.ACTING, "Taking the photo…")
        return if (a.tap(shutter)) "done: Photo taken" else "$opened. The shutter didn't respond, so tap it yourself"
    }

    private fun readScreen(): String {
        val a = hands()
        val skip = setOf("com.android.systemui", "com.samsung.android.app.cocktailbarservice")   // status bar, Edge panel handle
        var words = a?.visibleNodes()?.filter { it.packageName?.toString() !in skip }
            ?.mapNotNull { n -> (n.text ?: n.contentDescription?.takeIf { !n.isClickable })?.toString()?.trim() }
            ?.filter { it.length > 1 }?.distinct() ?: emptyList()
        if (words.isEmpty()) {   // no button list (or no screen control): read the screenshot instead
            val shot = eyes.capture() ?: return if (a == null) Picker.NO_EYES else "done: I don't see any text on the screen"
            words = eyes.lines(eyes.read(shot)).map { it.text }.filter { it.length > 1 }.distinct()
        }
        if (words.isEmpty()) return "done: I don't see any text on the screen"
        var out = ""
        for (w in words) { if (out.length + w.length > 280) break; out += (if (out.isEmpty()) "" else ". ") + w }
        return "done: ${out.ifEmpty { words.first().take(280) }}"
    }

    private fun swipe(dir: String): String {
        val a = hands() ?: return NO_SCREEN_CONTROL
        return if (a.swipe(dir)) "done: Swiped $dir" else "error: the swipe didn't work"
    }

    private fun ringerRequest(g: String): Match? {
        val mode = when {
            Regex("\\bvibrat(e|ion)( mode)?\\b").containsMatchIn(g) && !Regex("\\b(turn|switch) off\\b").containsMatchIn(g) -> AudioManager.RINGER_MODE_VIBRATE
            Regex("\\b(silent|silence) mode\\b|\\bphone (on|to) silent\\b|^silence (my |the )?phone$").containsMatchIn(g) -> AudioManager.RINGER_MODE_SILENT
            Regex("\\b(sound|ring|ringer|normal) mode\\b|^(turn on|switch to) (the )?(sound|ringer)$|^unsilence\\b").containsMatchIn(g) -> AudioManager.RINGER_MODE_NORMAL
            else -> return null
        }
        return Match("sound mode", "Changing the sound mode…") { ringer(mode) }
    }

    private fun ringer(mode: Int): String = try {
        ctx.getSystemService(AudioManager::class.java).ringerMode = mode
        when (mode) {
            AudioManager.RINGER_MODE_VIBRATE -> "done: The phone is on vibrate"
            AudioManager.RINGER_MODE_SILENT -> "done: The phone is on silent"
            else -> "done: Sound is on"
        }
    } catch (e: SecurityException) {
        "error: I need Do Not Disturb access for that. Open my app and tap Allow Do Not Disturb"
    }

    private fun brightnessRequest(g: String): Match? {
        if (!Regex("\\bbrightness\\b|\\b(brighter|dimmer|darker)\\b").containsMatchIn(g)) return null
        if (Regex("\\b(open|show)\\b.*\\bsettings?\\b").containsMatchIn(g)) return null
        val t = numbersToDigits(g)
        val auto = Regex("\\bauto(matic)?\\b|\\badaptive\\b").containsMatchIn(t)
        val pct = Regex("\\b(?:to|at)\\s+(\\d{1,3})\\s*(%|percent)?").find(t)?.groupValues?.get(1)?.toInt()
        val target: (Int) -> Int = when {
            pct != null -> { _ -> pct.coerceIn(1, 100) * 255 / 100 }
            Regex("\\b(max|maximum|full|highest)\\b").containsMatchIn(t) -> { _ -> 255 }
            Regex("\\b(min|minimum|lowest)\\b").containsMatchIn(t) -> { _ -> 5 }
            Regex("\\b(up|brighter|increase|raise|more)\\b").containsMatchIn(t) -> { cur -> cur + 51 }
            Regex("\\b(down|dimmer|darker|decrease|lower|less|reduce)\\b").containsMatchIn(t) -> { cur -> cur - 51 }
            Regex("\\bhalf\\b").containsMatchIn(t) -> { _ -> 128 }
            else -> if (auto) { cur -> cur } else return null
        }
        return Match("brightness", "Changing the brightness…") { brightness(target, auto && pct == null) }
    }

    private fun brightness(target: (Int) -> Int, auto: Boolean): String {
        if (!Settings.System.canWrite(ctx)) return "error: I need permission to change settings. Open my app and tap Allow changing settings"
        val cr = ctx.contentResolver
        if (auto) {
            Settings.System.putInt(cr, Settings.System.SCREEN_BRIGHTNESS_MODE, Settings.System.SCREEN_BRIGHTNESS_MODE_AUTOMATIC)
            return "done: Auto brightness is on"
        }
        Settings.System.putInt(cr, Settings.System.SCREEN_BRIGHTNESS_MODE, Settings.System.SCREEN_BRIGHTNESS_MODE_MANUAL)
        val level = target(Settings.System.getInt(cr, Settings.System.SCREEN_BRIGHTNESS, 128)).coerceIn(1, 255)
        Settings.System.putInt(cr, Settings.System.SCREEN_BRIGHTNESS, level)
        return "done: Brightness is at ${level * 100 / 255}%"
    }

    private fun website(address: String): String {
        val url = if (address.startsWith("http")) address else "https://$address"
        return open(Intent(Intent.ACTION_VIEW, Uri.parse(url)), "I've opened $address")
    }

    private fun directions(place: String): String =
        open(Intent(Intent.ACTION_VIEW, Uri.parse("google.navigation:q=" + Uri.encode(place))), "Here are directions to $place")
            .takeUnless { it.startsWith("error") }
            ?: open(Intent(Intent.ACTION_VIEW, Uri.parse("geo:0,0?q=" + Uri.encode(place))), "Here's $place on the map")

    /** YouTube search; for "play/watch", also pick the result that best matches and tap it. */
    private fun youtube(query: String, play: Boolean = false): String {
        val r = open(Intent(Intent.ACTION_SEARCH).setPackage("com.google.android.youtube").putExtra("query", query),
            "Here are YouTube results for $query")
        if (r.startsWith("error")) return webSearch("$query youtube")
        if (!play || hands() == null) return r
        Thread.sleep(3000)                                    // results load
        return picker.pickBest(query, "Playing")
    }

    /**
     * A step that happens INSIDE the app the previous step opened: "(open YouTube and) play X",
     * "(open Contacts and) find Mom". The general rule: search in that app, then pick the best match.
     */
    fun inAppStep(part: String, app: String): Match? {
        val r = Regex("^(play|watch|search for|search|find|look for|look up|show me|open)\\s+(.+?)(?:\\s+(?:on|in)\\s+(?:it|there|$app))?$",
            RegexOption.IGNORE_CASE).find(part.trim().trimEnd('.', '!', '?')) ?: return null
        val verb = r.groupValues[1].lowercase()
        val what = r.groupValues[2]
        val pick = verb in setOf("play", "watch", "open", "find")
        return Match("in $app", "Looking for $what in $app…") {
            Thread.sleep(2500)                                // the app opens
            picker.searchAndPick(what, pick, if (verb == "play" || verb == "watch") "Playing" else "Opening")
        }
    }

    private fun webSearch(query: String): String =
        open(Intent(Intent.ACTION_WEB_SEARCH).putExtra(SearchManager.QUERY, query), "Here are web results for $query")

    private fun music(what: String): String {
        val q = if (what in setOf("music", "a song", "songs", "something", "some music")) "" else what
        return open(Intent(MediaStore.INTENT_ACTION_MEDIA_PLAY_FROM_SEARCH).putExtra(SearchManager.QUERY, q),
            "I've asked your music app to play ${q.ifEmpty { "music" }}")
            .takeUnless { it.startsWith("error") } ?: youtube(q.ifEmpty { "music" })
    }

    // ------------------------------------------------------------------ calls and texts

    private val NUMBER = Regex("\\+?\\d[\\d\\s-]{5,}\\d")

    /** A number from the request, the phone's contacts or Sally's memory. Never invented. */
    private fun numberFor(who: String): Pair<String, String>? {
        val name = who.trim().removePrefix("my ").trim()
        NUMBER.find(numbersToDigits(name))?.let { return "that number" to it.value.filter { c -> c.isDigit() || c == '+' } }
        if (ctx.checkSelfPermission(Manifest.permission.READ_CONTACTS) == PackageManager.PERMISSION_GRANTED) {
            val uri = Uri.withAppendedPath(ContactsContract.CommonDataKinds.Phone.CONTENT_FILTER_URI, Uri.encode(name))
            ctx.contentResolver.query(uri, arrayOf(ContactsContract.CommonDataKinds.Phone.DISPLAY_NAME,
                ContactsContract.CommonDataKinds.Phone.NUMBER), null, null, null)?.use { c ->
                if (c.moveToFirst()) return c.getString(0) to c.getString(1)
            }
        }
        for (fact in memory.search(name)) {
            if (!Regex("\\b(number|phone|mobile|cell)\\b", RegexOption.IGNORE_CASE).containsMatchIn(fact)) continue
            NUMBER.find(fact)?.let { return name to it.value.filter { c -> c.isDigit() || c == '+' } }
        }
        return null
    }

    /** A number read back digit by digit ("5 5 5 0 1 3 4"), so a misheard digit can be caught before sending. */
    private fun spell(n: String) = n.filter { it.isDigit() }.toCharArray().joinToString(" ")

    /** Show the number in the dialer, ask, and call only after a "yes". */
    private fun call(who: String): String {
        val (name, n) = numberFor(who) ?: return "error: I don't have a number for ${who.trim()}. What is it?"
        val r = open(Intent(Intent.ACTION_DIAL, Uri.parse("tel:$n")), "")
        if (r.startsWith("error")) return r
        val whom = if (name == "that number") spell(n) else name
        followUp = yesNo { placeCall(n) }
        return "done: The dialer has $whom ready. Should I call?"
    }

    private fun placeCall(n: String): String {
        if (ctx.checkSelfPermission(Manifest.permission.CALL_PHONE) == PackageManager.PERMISSION_GRANTED)
            return open(Intent(Intent.ACTION_CALL, Uri.parse("tel:$n")), "Calling")     // shows the call screen
        val a = hands() ?: return "error: I'm not allowed to call. Tap the call button yourself"
        val btn = a.waitFor(2000) { Regex("^(call|dial|voice call)$").matches(SallyAccessibility.norm(a.label(it))) }
            ?: return "error: I can't find the call button. Tap it yourself"
        return if (a.tap(btn)) "done: Calling" else "error: the call button didn't respond"
    }

    /** Write the text in the Messages app, ask, and send only after a "yes". */
    private fun text(who: String, body: String): String {
        val (name, n) = numberFor(who) ?: return "error: I don't have a number for ${who.trim()}. What is it?"
        val r = open(Intent(Intent.ACTION_SENDTO, Uri.parse("smsto:$n")).putExtra("sms_body", body), "")
        if (r.startsWith("error")) return r
        val whom = if (name == "that number") spell(n) else name
        if (hands() == null) return "done: I've written the message to $whom. Tap send"
        followUp = yesNo { tapSend(body) }
        return "done: I've written the message to $whom. Should I send it?"
    }

    /**
     * Press the Send button of the draft on screen (messages, email), visibly, then check:
     * the button is gone (email closed) or the text box no longer holds the message.
     */
    fun tapSend(body: String?): String {
        val a = hands() ?: return NO_SCREEN_CONTROL
        overlay.show(Mood.ACTING, "Pressing Send…")
        // Samsung Messages labels it "Send, Button"; Gmail "Send".
        val isSend = { n: AccessibilityNodeInfo -> Regex("^send( message| email| sms| mms)?( button)?$").matches(SallyAccessibility.norm(a.label(n))) }
        val btn = a.waitFor(3000, isSend) ?: return "error: I can't find the Send button. Tap it yourself"
        val key = body?.trim()?.take(20)?.lowercase()?.takeIf { it.isNotEmpty() }
        fun draftShown() = key != null && a.visibleNodes().any { it.isEditable && (it.text?.toString()?.lowercase()?.contains(key) == true) }
        val draftBefore = draftShown()
        if (!a.tap(btn)) return "error: the Send button didn't respond. Tap it yourself"
        Thread.sleep(1500)
        return when {
            a.visibleNodes().none(isSend) -> "done: Sent"                    // the email screen closed
            draftBefore && !draftShown() -> "done: Sent"                      // the text box emptied
            else -> "done: I pressed Send. Check that it went"
        }
    }

    // ------------------------------------------------------------------ opening apps and settings

    private fun settingsScreen(target: String): String? {
        if (!Regex("\\bsettings?\\b").containsMatchIn(target)) return null
        return when {
            Regex("bluetooth").containsMatchIn(target) -> Settings.ACTION_BLUETOOTH_SETTINGS
            Regex("wi-?fi|wireless|internet|network").containsMatchIn(target) -> Settings.ACTION_WIFI_SETTINGS
            Regex("display|brightness|screen").containsMatchIn(target) -> Settings.ACTION_DISPLAY_SETTINGS
            Regex("sound|ringtone|volume|vibrat").containsMatchIn(target) -> Settings.ACTION_SOUND_SETTINGS
            Regex("location|gps").containsMatchIn(target) -> Settings.ACTION_LOCATION_SOURCE_SETTINGS
            Regex("battery|power").containsMatchIn(target) -> Intent.ACTION_POWER_USAGE_SUMMARY
            Regex("accessibility").containsMatchIn(target) -> Settings.ACTION_ACCESSIBILITY_SETTINGS
            Regex("date|time").containsMatchIn(target) -> Settings.ACTION_DATE_SETTINGS
            Regex("storage").containsMatchIn(target) -> Settings.ACTION_INTERNAL_STORAGE_SETTINGS
            Regex("airplane").containsMatchIn(target) -> Settings.ACTION_AIRPLANE_MODE_SETTINGS
            Regex("nfc").containsMatchIn(target) -> Settings.ACTION_NFC_SETTINGS
            Regex("language|keyboard").containsMatchIn(target) -> Settings.ACTION_LOCALE_SETTINGS
            Regex("\\bapps?\\b|application").containsMatchIn(target) -> Settings.ACTION_APPLICATION_SETTINGS
            else -> Settings.ACTION_SETTINGS
        }
    }

    /** Find an installed app by its name (best match on the launcher label). */
    private fun findApp(name: String): Pair<String, Intent>? {
        val pm = ctx.packageManager
        val want = name.lowercase().trim()
        val wantWords = Memory.words(want)
        val scored = pm.queryIntentActivities(Intent(Intent.ACTION_MAIN).addCategory(Intent.CATEGORY_LAUNCHER), 0).map { ri ->
            val label = ri.loadLabel(pm).toString()
            val l = label.lowercase()
            val score = when {
                l == want -> 100
                l.startsWith(want) || (want.startsWith(l) && l.length >= 4) -> 60
                Regex("\\b${Regex.escape(want)}\\b").containsMatchIn(l) -> 40
                else -> 10 * (Memory.words(l) intersect wantWords).size
            }
            Triple(label, ri, score)
        }
        val best = scored.filter { it.third > 0 }.maxByOrNull { it.third } ?: return null
        val ai = best.second.activityInfo
        return best.first to Intent(Intent.ACTION_MAIN).addCategory(Intent.CATEGORY_LAUNCHER).setClassName(ai.packageName, ai.name)
    }

    /** Open a screen for the user to see. (startActivity directly: Android 11 hides other apps from lookups.) */
    private fun open(i: Intent, success: String): String = try {
        i.addFlags(Intent.FLAG_ACTIVITY_NEW_TASK)
        ctx.startActivity(i)
        "done: $success"
    } catch (e: android.content.ActivityNotFoundException) {
        "error: no app on this phone can do that"
    } catch (e: Exception) {
        "error: ${e.message}"
    }

    companion object {
        const val NO_SCREEN_CONTROL = "error: screen control is off. Turn on Sally in Settings, then Accessibility"
        private const val QS_PAGER = "com.android.systemui:id/qs_pager"
        val YES = Regex("^(yes|yeah|yep|yup|ya|sure|ok|okay|do it|go ahead|send it|send|call|call them|yes please|please do|confirm|correct|right)\\b")
        val NO = Regex("^(no|nope|nah|don'?t|do not|cancel|stop|never ?mind|wait|not now)\\b|^now\\W*$")  // short "no" is often heard as "now"

        /** What Sally says for a skill result: "done: Bluetooth is off" -> "Bluetooth is off." */
        /** A result with nothing to say (a pointer move: the crosshair moving is the answer). */
        const val QUIET = "done:quiet"

        fun say(result: String): String {
            if (result == QUIET) return ""
            val t = result.substringAfter(":").trim()
                .ifEmpty { if (result.startsWith("done")) "Done" else "Sorry, that didn't work" }
            val s = t.replaceFirstChar { it.uppercase() }
            return if (s.last() in ".!?") s else "$s."
        }
    }
}
