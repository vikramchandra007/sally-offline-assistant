package com.sally.assistant

import android.animation.ValueAnimator
import android.content.Context
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.Matrix
import android.graphics.Paint
import android.graphics.PixelFormat
import android.graphics.Rect
import android.graphics.SweepGradient
import android.graphics.drawable.GradientDrawable
import android.os.Handler
import android.os.Looper
import android.provider.Settings
import android.view.Gravity
import android.view.View
import android.view.WindowManager
import android.view.animation.LinearInterpolator
import android.widget.Button
import android.widget.LinearLayout
import android.widget.TextView
import kotlin.math.PI
import kotlin.math.sin

/** What Sally is doing, shown as the color of the glow around the whole screen. */
enum class Mood(val color: Int, val pulse: Boolean) {
    LISTENING(0xFF40C4FF.toInt(), true),   // blue: heard "Hey Sally", listening
    THINKING(0xFFB388FF.toInt(), true),    // purple: deciding
    ACTING(0xFFFF9100.toInt(), false),     // orange: doing things on screen
    CONFIRM(0xFFFFD600.toInt(), true),     // yellow: needs your OK
    DONE(0xFF00E676.toInt(), false),       // green flash
    FAILED(0xFFFF1744.toInt(), false),     // red flash
}

/** The animated glowing border (like Perplexity's computer-use mode). Touches pass through it. */
class GlowView(ctx: Context) : View(ctx) {
    var mood = Mood.THINKING
    private var phase = 0f
    private val paint = Paint(Paint.ANTI_ALIAS_FLAG).apply { style = Paint.Style.STROKE }
    private val matrix = Matrix()
    private val anim = ValueAnimator.ofFloat(0f, 1f).apply {
        duration = 2400
        repeatCount = ValueAnimator.INFINITE
        interpolator = LinearInterpolator()
        addUpdateListener { phase = it.animatedValue as Float; invalidate() }
    }

    override fun onAttachedToWindow() { super.onAttachedToWindow(); anim.start() }
    override fun onDetachedFromWindow() { anim.cancel(); super.onDetachedFromWindow() }

    override fun onDraw(canvas: Canvas) {
        val w = width.toFloat()
        val h = height.toFloat()
        val d = resources.displayMetrics.density
        val c = mood.color
        val faint = (c and 0x00FFFFFF) or 0x33000000
        val pulse = if (mood.pulse) 0.55f + 0.45f * ((sin(phase * 4 * PI).toFloat() + 1f) / 2f) else 1f
        val shader = SweepGradient(w / 2, h / 2, intArrayOf(c, faint, c, faint, c), null)
        matrix.setRotate(phase * 360f, w / 2, h / 2)
        shader.setLocalMatrix(matrix)
        paint.shader = shader
        // Three strokes, wide+faint to thin+bright, look like a soft glow.
        for ((stroke, a) in listOf(22f * d to 0.22f, 12f * d to 0.45f, 4f * d to 1f)) {
            paint.strokeWidth = stroke
            paint.alpha = (255 * a * pulse).toInt()
            canvas.drawRoundRect(stroke / 2, stroke / 2, w - stroke / 2, h - stroke / 2, 34f * d, 34f * d, paint)
        }
    }
}

/**
 * Marks drawn ON TOP of other apps, never blocking touches:
 * - a pulsing "tap here" ring (when Sally can see but not tap: screen control off), or
 * - numbered badges on everything tappable ("say a number"), the last-resort way to pick.
 * Rectangles are in screen pixels; the view converts them to its own position.
 */
class MarksView(ctx: Context) : View(ctx) {
    var boxes: List<Rect> = emptyList()
    var pointer: Rect? = null
    var pointerText = ""
    var hint = ""
    /** The voice pointer: a crosshair, inside a 3x3 numbered grid ([grid] = the area it divides). */
    var cross: android.graphics.PointF? = null
    var grid: Rect? = null
    /** False when Android hides this overlay (Settings screens do that to every app's overlay). */
    @Volatile var onScreen = true

    override fun onWindowVisibilityChanged(visibility: Int) {
        super.onWindowVisibilityChanged(visibility)
        onScreen = visibility == VISIBLE
    }
    private var phase = 0f
    private val d = ctx.resources.displayMetrics.density
    private val fill = Paint(Paint.ANTI_ALIAS_FLAG)
    private val ring = Paint(Paint.ANTI_ALIAS_FLAG).apply { style = Paint.Style.STROKE }
    private val text = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = Color.WHITE; textAlign = Paint.Align.CENTER; isFakeBoldText = true
    }
    private val here = IntArray(2)
    private val anim = ValueAnimator.ofFloat(0f, 1f).apply {
        duration = 1200; repeatCount = ValueAnimator.INFINITE; interpolator = LinearInterpolator()
        addUpdateListener { phase = it.animatedValue as Float; invalidate() }
    }

    override fun onAttachedToWindow() { super.onAttachedToWindow(); anim.start() }
    override fun onDetachedFromWindow() { anim.cancel(); super.onDetachedFromWindow() }

    override fun onDraw(canvas: Canvas) {
        getLocationOnScreen(here)
        val ox = here[0].toFloat()
        val oy = here[1].toFloat()
        // Numbered badges: a small dark circle with a yellow edge at each element's top-left corner.
        // Elements that share a corner would hide each other's badge, so a badge that lands on
        // another one moves right (then down) until it's free.
        text.textSize = 13 * d
        val placed = mutableListOf<Pair<Float, Float>>()
        boxes.forEachIndexed { i, b ->
            val r = 12 * d
            var cx = (b.left - ox + r).coerceIn(r, width - r)
            var cy = (b.top - oy + r).coerceIn(r, height - r)
            var tries = 0
            while (tries < 12 && placed.any { (px, py) -> Math.hypot((px - cx).toDouble(), (py - cy).toDouble()) < 2 * r + 2 * d }) {
                cx += 2 * r + 3 * d
                if (cx > width - r) { cx = (b.left - ox + r).coerceIn(r, width - r); cy += 2 * r + 3 * d }
                tries++
            }
            placed.add(cx to cy)
            fill.color = 0xE6202124.toInt()
            canvas.drawCircle(cx, cy, r, fill)
            ring.color = Mood.CONFIRM.color; ring.strokeWidth = 2 * d; ring.alpha = 255
            canvas.drawCircle(cx, cy, r, ring)
            canvas.drawText("${i + 1}", cx, cy + 4.5f * d, text)
        }
        // The "tap here" ring: pulsing circles around the target + its label.
        pointer?.let { p ->
            val cx = p.exactCenterX() - ox
            val cy = p.exactCenterY() - oy
            val base = maxOf(p.width(), p.height()) / 2f + 10 * d
            ring.color = Mood.CONFIRM.color
            for (k in 0..1) {
                val t = (phase + k * 0.5f) % 1f
                ring.strokeWidth = 4 * d
                ring.alpha = (255 * (1 - t)).toInt()
                canvas.drawCircle(cx, cy, base + t * 28 * d, ring)
            }
            ring.alpha = 255; ring.strokeWidth = 3 * d
            canvas.drawCircle(cx, cy, base, ring)
            if (pointerText.isNotEmpty()) bubble(canvas, pointerText, cx, if (cy > height / 2) cy - base - 30 * d else cy + base + 40 * d)
        }
        // The voice pointer: grid lines + cell numbers, then the crosshair.
        grid?.let { g ->
            val l = g.left - ox; val t = g.top - oy; val w = g.width() / 3f; val h = g.height() / 3f
            ring.color = Mood.CONFIRM.color; ring.alpha = 150; ring.strokeWidth = 1.5f * d
            canvas.drawRect(l, t, l + 3 * w, t + 3 * h, ring)
            for (k in 1..2) {
                canvas.drawLine(l + k * w, t, l + k * w, t + 3 * h, ring)
                canvas.drawLine(l, t + k * h, l + 3 * w, t + k * h, ring)
            }
            text.textSize = (minOf(w, h) / 3).coerceIn(11 * d, 28 * d)
            text.alpha = 170
            for (row in 0..2) for (col in 0..2)
                canvas.drawText("${row * 3 + col + 1}", l + col * w + w / 2, t + row * h + h / 2 + text.textSize / 3, text)
            text.alpha = 255
        }
        cross?.let { c ->
            val x = c.x - ox; val y = c.y - oy
            ring.color = Mood.CONFIRM.color; ring.alpha = 255; ring.strokeWidth = 3 * d
            canvas.drawCircle(x, y, 14 * d, ring)
            canvas.drawLine(x - 26 * d, y, x - 6 * d, y, ring); canvas.drawLine(x + 6 * d, y, x + 26 * d, y, ring)
            canvas.drawLine(x, y - 26 * d, x, y - 6 * d, ring); canvas.drawLine(x, y + 6 * d, x, y + 26 * d, ring)
            fill.color = Mood.CONFIRM.color
            canvas.drawCircle(x, y, 3 * d, fill)
        }
        if (hint.isNotEmpty()) bubble(canvas, hint, width / 2f, height - 90 * d)
    }

    private fun bubble(canvas: Canvas, s: String, cx: Float, cy: Float) {
        text.textSize = 15 * d
        val w = text.measureText(s) / 2 + 14 * d
        fill.color = 0xE6202124.toInt()
        canvas.drawRoundRect(cx - w, cy - 22 * d, cx + w, cy + 12 * d, 16 * d, 16 * d, fill)
        canvas.drawText(s, cx, cy, text)
    }
}

/** The glow + a banner with the current step and a big Stop button. */
class Overlay(private val ctx: Context, private val onStop: () -> Unit) {
    private val wm = ctx.getSystemService(WindowManager::class.java)
    private val main = Handler(Looper.getMainLooper())
    private var glow: GlowView? = null
    private var banner: LinearLayout? = null
    private var label: TextView? = null
    private val hideLater = Runnable { removeAll() }
    private var marks: MarksView? = null
    private val hideMarksLater = Runnable { removeMarks() }

    fun allowed() = Settings.canDrawOverlays(ctx)

    /** Is the last mark really visible? (Android hides overlays on Settings screens.) */
    fun marksOnScreen(): Boolean = marks?.onScreen ?: false

    /** The voice pointer at (x, y) and its 3x3 grid over [grid], for 30 s. */
    fun showPointer(x: Float, y: Float, grid: Rect) = main.post {
        removeAll()   // no banner over the screen while pointing
        val m = ensureMarks() ?: return@post
        m.boxes = emptyList(); m.hint = ""; m.pointer = null
        m.cross = android.graphics.PointF(x, y); m.grid = grid
        m.invalidate()
        main.removeCallbacks(hideMarksLater); main.postDelayed(hideMarksLater, 30_000)
    }

    /** A pulsing ring around [box] with [text] ("Tap here: Send"), for 15 s. Touches go through it. */
    fun point(box: Rect, text: String) = main.post {
        val m = ensureMarks() ?: return@post
        m.boxes = emptyList(); m.hint = ""; m.cross = null; m.grid = null
        m.pointer = box; m.pointerText = text
        m.invalidate()
        main.removeCallbacks(hideMarksLater); main.postDelayed(hideMarksLater, 15_000)
    }

    /** Numbered badges on [boxes] (number = index + 1) and a [hint] at the bottom, for 45 s. */
    fun showNumbers(boxes: List<Rect>, hint: String) = main.post {
        removeAll()   // the banner would cover numbers at the top
        val m = ensureMarks() ?: return@post
        m.pointer = null; m.cross = null; m.grid = null
        m.boxes = boxes; m.hint = hint
        m.invalidate()
        main.removeCallbacks(hideMarksLater); main.postDelayed(hideMarksLater, 45_000)
    }

    fun hideMarks() = main.post { removeMarks() }

    private fun ensureMarks(): MarksView? {
        if (!allowed()) return null
        marks?.let { return it }
        val m = MarksView(ctx)
        wm.addView(m, WindowManager.LayoutParams(
            WindowManager.LayoutParams.MATCH_PARENT, WindowManager.LayoutParams.MATCH_PARENT,
            WindowManager.LayoutParams.TYPE_APPLICATION_OVERLAY,
            WindowManager.LayoutParams.FLAG_NOT_FOCUSABLE or WindowManager.LayoutParams.FLAG_NOT_TOUCHABLE or
                WindowManager.LayoutParams.FLAG_LAYOUT_IN_SCREEN or WindowManager.LayoutParams.FLAG_LAYOUT_NO_LIMITS,
            PixelFormat.TRANSLUCENT))
        marks = m
        return m
    }

    private fun removeMarks() {
        marks?.let { wm.removeView(it) }
        marks = null
    }

    fun show(mood: Mood, text: String) = main.post {
        if (!allowed()) return@post
        ensureViews()
        glow?.mood = mood
        glow?.invalidate()
        label?.text = text
        (banner?.background as? GradientDrawable)?.setStroke((2 * ctx.resources.displayMetrics.density).toInt(), mood.color)
        // While numbers are shown, the banner would cover the top ones: glow only.
        banner?.visibility = if (marks?.boxes?.isNotEmpty() == true || marks?.cross != null) View.GONE else View.VISIBLE
        main.removeCallbacks(hideLater)
        if (mood == Mood.DONE || mood == Mood.FAILED) main.postDelayed(hideLater, 2500)
        if (mood == Mood.CONFIRM) main.postDelayed(hideLater, 45_000)   // the question expires
    }

    fun hide() = main.post { removeAll() }

    private fun ensureViews() {
        if (glow != null) return
        val type = WindowManager.LayoutParams.TYPE_APPLICATION_OVERLAY
        val g = GlowView(ctx)
        wm.addView(g, WindowManager.LayoutParams(
            WindowManager.LayoutParams.MATCH_PARENT, WindowManager.LayoutParams.MATCH_PARENT, type,
            WindowManager.LayoutParams.FLAG_NOT_FOCUSABLE or WindowManager.LayoutParams.FLAG_NOT_TOUCHABLE or
                WindowManager.LayoutParams.FLAG_LAYOUT_IN_SCREEN or WindowManager.LayoutParams.FLAG_LAYOUT_NO_LIMITS,
            PixelFormat.TRANSLUCENT))
        glow = g

        val d = ctx.resources.displayMetrics.density
        val text = TextView(ctx).apply {
            setTextColor(Color.WHITE); textSize = 15f
            layoutParams = LinearLayout.LayoutParams(0, LinearLayout.LayoutParams.WRAP_CONTENT, 1f)
        }
        val stop = Button(ctx).apply { this.text = "Stop"; setOnClickListener { onStop() } }
        val b = LinearLayout(ctx).apply {
            orientation = LinearLayout.HORIZONTAL
            gravity = Gravity.CENTER_VERTICAL
            setPadding((16 * d).toInt(), (10 * d).toInt(), (10 * d).toInt(), (10 * d).toInt())
            background = GradientDrawable().apply { setColor(0xE6202124.toInt()); cornerRadius = 22 * d }
            addView(text)
            addView(stop)
        }
        wm.addView(b, WindowManager.LayoutParams(
            WindowManager.LayoutParams.MATCH_PARENT, WindowManager.LayoutParams.WRAP_CONTENT, type,
            WindowManager.LayoutParams.FLAG_NOT_FOCUSABLE or WindowManager.LayoutParams.FLAG_LAYOUT_IN_SCREEN,
            PixelFormat.TRANSLUCENT).apply {
            gravity = Gravity.TOP
            y = (48 * d).toInt()
            horizontalMargin = 0.03f
        })
        banner = b
        label = text
    }

    private fun removeAll() {
        glow?.let { wm.removeView(it) }
        banner?.let { wm.removeView(it) }
        glow = null; banner = null; label = null
    }
}
