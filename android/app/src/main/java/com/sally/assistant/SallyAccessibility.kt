package com.sally.assistant

import android.accessibilityservice.AccessibilityService
import android.graphics.Rect
import android.os.Bundle
import android.view.accessibility.AccessibilityEvent
import android.view.accessibility.AccessibilityNodeInfo

/**
 * Sally's eyes and fingers on the screen: Android's Accessibility Service, the official way for
 * assistants to read what's on screen and tap/type/scroll in any app. It's a normal permission
 * (Settings > Accessibility > Installed services > Sally), not a developer option.
 *
 * Visible-only rule: everything it does happens on the real screen, in front of the user.
 */
class SallyAccessibility : AccessibilityService() {
    companion object {
        @Volatile var instance: SallyAccessibility? = null
            private set

        /** One UI writes labels with commas ("Airplane,mode,Off.,Button"); compare them as plain words. */
        fun norm(s: CharSequence?): String =
            (s ?: "").toString().replace(',', ' ').replace(Regex("\\s+"), " ").trim().lowercase()
    }

    override fun onServiceConnected() {
        instance = this
        SallyLog.add("Screen control (Accessibility) connected")
    }

    override fun onAccessibilityEvent(event: AccessibilityEvent?) = Unit
    override fun onInterrupt() = Unit

    override fun onUnbind(intent: android.content.Intent?): Boolean {
        instance = null
        return super.onUnbind(intent)
    }

    /** All nodes in all windows on screen (apps, the notification shade, Quick Settings…). */
    fun allNodes(): List<AccessibilityNodeInfo> {
        val roots = windows.mapNotNull { it.root }.ifEmpty { listOfNotNull(rootInActiveWindow) }
        val out = mutableListOf<AccessibilityNodeInfo>()
        fun walk(n: AccessibilityNodeInfo?) {
            if (n == null) return
            out.add(n)
            for (i in 0 until n.childCount) walk(n.getChild(i))
        }
        roots.forEach { walk(it) }
        return out
    }

    /** Nodes of other apps that the user can see (never Sally's own glow/banner). */
    fun visibleNodes(): List<AccessibilityNodeInfo> =
        allNodes().filter { it.isVisibleToUser && it.packageName?.toString() != packageName }

    fun label(n: AccessibilityNodeInfo): String = (n.contentDescription ?: n.text ?: "").toString()

    /** Wait (up to timeoutMs) for a node matching [match] to appear. */
    fun waitFor(timeoutMs: Long = 2500, match: (AccessibilityNodeInfo) -> Boolean): AccessibilityNodeInfo? {
        val end = System.currentTimeMillis() + timeoutMs
        while (true) {
            visibleNodes().firstOrNull(match)?.let { return it }
            if (System.currentTimeMillis() >= end) return null
            Thread.sleep(150)
        }
    }

    /** What to call an element: its own label, else the first text inside it ("Wi-Fi" for a settings row). */
    fun describe(n: AccessibilityNodeInfo): String {
        label(n).trim().takeIf { it.isNotEmpty() }?.let { return norm(it).take(40) }
        fun first(x: AccessibilityNodeInfo?, depth: Int): String? {
            if (x == null || depth > 4) return null
            for (i in 0 until x.childCount) {
                val c = x.getChild(i) ?: continue
                label(c).trim().takeIf { it.isNotEmpty() }?.let { return it }
                first(c, depth + 1)?.let { return it }
            }
            return null
        }
        return first(n, 0)?.let { norm(it).take(40) } ?: ""
    }

    fun longPressAt(r: Rect): Boolean = gesture(android.graphics.Path().apply { moveTo(r.exactCenterX(), r.exactCenterY()) }, 800)

    fun clickableOf(n: AccessibilityNodeInfo): AccessibilityNodeInfo? = clickable(n)

    private fun clickable(n: AccessibilityNodeInfo): AccessibilityNodeInfo? {
        var cur: AccessibilityNodeInfo? = n
        while (cur != null) {
            if (cur.isClickable) return cur
            cur = cur.parent
        }
        return null
    }

    /** Tap a node (or its nearest tappable parent); if nothing says it's tappable, a real finger tap on it. */
    fun tap(n: AccessibilityNodeInfo): Boolean {
        clickable(n)?.let { if (it.performAction(AccessibilityNodeInfo.ACTION_CLICK)) return true }
        val r = Rect()
        n.getBoundsInScreen(r)
        return !r.isEmpty && tapAt(r.exactCenterX(), r.exactCenterY())
    }

    fun tapAt(x: Float, y: Float): Boolean = gesture(android.graphics.Path().apply { moveTo(x, y) }, 60)

    private fun gesture(path: android.graphics.Path, ms: Long): Boolean = run(
        android.accessibilityservice.GestureDescription.Builder()
            .addStroke(android.accessibilityservice.GestureDescription.StrokeDescription(path, 0, ms)).build())

    private fun run(g: android.accessibilityservice.GestureDescription): Boolean {
        val done = java.util.concurrent.CountDownLatch(1)
        var ok = false
        dispatchGesture(g, object : GestureResultCallback() {
            override fun onCompleted(d: android.accessibilityservice.GestureDescription?) { ok = true; done.countDown() }
            override fun onCancelled(d: android.accessibilityservice.GestureDescription?) { done.countDown() }
        }, null)
        done.await(2, java.util.concurrent.TimeUnit.SECONDS)
        return ok
    }

    /**
     * The on-screen element whose text best matches [query]: exact > starts with > whole word.
     * Ties go to tappable elements, then to the one nearest the top of the screen.
     */
    fun find(query: String): AccessibilityNodeInfo? = findAll(query).firstOrNull()

    /**
     * All elements tied for the best match, one per tappable target (so "Settings" shown in three
     * places gives three). More than one = ambiguous: Sally numbers them and asks which.
     */
    fun findAll(query: String): List<AccessibilityNodeInfo> {
        val q = norm(query)
        if (q.isEmpty()) return emptyList()
        val word = Regex("\\b${Regex.escape(q)}\\b")
        val scored = visibleNodes().mapNotNull { n ->
            val best = listOfNotNull(n.text, n.contentDescription).map { norm(it) }.maxOfOrNull { t ->
                when { t == q -> 3; t.startsWith("$q ") -> 2; word.containsMatchIn(t) -> 1; else -> 0 }
            } ?: 0
            if (best == 0) null else n to best * 2 + (if (clickable(n) != null) 1 else 0)
        }
        val top = scored.maxOfOrNull { it.second } ?: return emptyList()
        val seen = mutableSetOf<String>()
        return scored.filter { it.second == top }.map { it.first }.filter { n ->
            val r = Rect()
            (clickable(n) ?: n).getBoundsInScreen(r)
            seen.add(r.flattenToString())
        }
    }

    fun bounds(n: AccessibilityNodeInfo): Rect = Rect().also { n.getBoundsInScreen(it) }

    /** Everything you can tap/type/toggle on screen, top to bottom (for the numbered labels). */
    fun targets(limit: Int = 99): List<AccessibilityNodeInfo> {
        val seen = mutableSetOf<String>()
        val screen = resources.displayMetrics.let { it.widthPixels.toLong() * it.heightPixels }
        val all = visibleNodes().filter { it.isClickable || it.isLongClickable || it.isEditable || it.isCheckable }
            .map { it to bounds(it) }
            .filter { (_, r) ->
                r.width() >= 16 && r.height() >= 16 &&
                    r.width().toLong() * r.height() < screen * 45 / 100 &&    // not "the whole page"
                    seen.add(r.flattenToString())
            }
        // One button inside another (a tab and its label) is ONE target: keep the outer one.
        // Switches and text fields inside a row stay separate (they do something different).
        return all.filter { (n, r) ->
            n.isCheckable || n.isEditable || all.none { (o, outer) ->
                o !== n && outer != r && outer.contains(r) && outer.width().toLong() * outer.height() < screen / 4
            }
        }
            .sortedWith(compareBy({ it.second.top / 40 }, { it.second.left }))
            .take(limit).map { it.first }
    }

    /** Press and hold. */
    fun longPress(n: AccessibilityNodeInfo): Boolean {
        var cur: AccessibilityNodeInfo? = n
        while (cur != null) {
            if (cur.isLongClickable) return cur.performAction(AccessibilityNodeInfo.ACTION_LONG_CLICK)
            cur = cur.parent
        }
        val r = bounds(n)
        return gesture(android.graphics.Path().apply { moveTo(r.exactCenterX(), r.exactCenterY()) }, 800)
    }

    /** Hold on [from] (so icons pick up), then drag to [to] and let go. */
    fun drag(from: Rect, to: Rect): Boolean {
        val hold = android.accessibilityservice.GestureDescription.StrokeDescription(
            android.graphics.Path().apply { moveTo(from.exactCenterX(), from.exactCenterY()); lineTo(from.exactCenterX() + 1, from.exactCenterY() + 1) },
            0, 700, true)
        val move = hold.continueStroke(
            android.graphics.Path().apply { moveTo(from.exactCenterX() + 1, from.exactCenterY() + 1); lineTo(to.exactCenterX(), to.exactCenterY()) },
            0, 900, false)
        return run(android.accessibilityservice.GestureDescription.Builder().addStroke(hold).build()) &&
            run(android.accessibilityservice.GestureDescription.Builder().addStroke(move).build())
    }

    /** A swipe that starts at the very top edge: pulls down the notification shade. */
    fun pullFromTop(): Boolean {
        val w = resources.displayMetrics.widthPixels / 2f
        return gesture(android.graphics.Path().apply { moveTo(w, 2f); lineTo(w, resources.displayMetrics.heightPixels * 0.6f) }, 350)
    }

    /** Type into the focused text field (or the first one on screen). */
    fun typeText(text: String): Boolean {
        val field = rootInActiveWindow?.findFocus(AccessibilityNodeInfo.FOCUS_INPUT)?.takeIf { it.isEditable }
            ?: visibleNodes().firstOrNull { it.isEditable }
            ?: return false
        if (!field.isFocused) {
            field.performAction(AccessibilityNodeInfo.ACTION_CLICK)
            field.performAction(AccessibilityNodeInfo.ACTION_FOCUS)
        }
        val args = Bundle().apply {
            putCharSequence(AccessibilityNodeInfo.ACTION_ARGUMENT_SET_TEXT_CHARSEQUENCE, text)
        }
        return field.performAction(AccessibilityNodeInfo.ACTION_SET_TEXT, args)
    }

    /** Scroll the given panel (by view id), or else the biggest scrollable area on screen. */
    fun scroll(forward: Boolean, preferId: String? = null): Boolean {
        val nodes = visibleNodes().filter { it.isScrollable }
        val r = Rect()
        val n = nodes.firstOrNull { preferId != null && it.viewIdResourceName == preferId }
            ?: nodes.maxByOrNull { it.getBoundsInScreen(r); r.width().toLong() * r.height() }
            ?: return false
        return n.performAction(
            if (forward) AccessibilityNodeInfo.ACTION_SCROLL_FORWARD else AccessibilityNodeInfo.ACTION_SCROLL_BACKWARD
        )
    }

    fun global(action: Int) = performGlobalAction(action)

    /** A finger swipe across the middle of the screen ("left" = the finger moves left). */
    fun swipe(direction: String): Boolean {
        val dm = resources.displayMetrics
        val w = dm.widthPixels.toFloat()
        val h = dm.heightPixels.toFloat()
        val (x1, y1, x2, y2) = when (direction) {
            "right" -> listOf(0.2f * w, 0.5f * h, 0.8f * w, 0.5f * h)
            "up" -> listOf(0.5f * w, 0.75f * h, 0.5f * w, 0.25f * h)
            "down" -> listOf(0.5f * w, 0.3f * h, 0.5f * w, 0.8f * h)
            else -> listOf(0.8f * w, 0.5f * h, 0.2f * w, 0.5f * h)
        }
        return gesture(android.graphics.Path().apply { moveTo(x1, y1); lineTo(x2, y2) }, 300)
    }
}
