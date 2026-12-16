package com.sally.assistant

import android.accessibilityservice.AccessibilityService
import android.content.Context
import android.content.Intent
import android.graphics.Bitmap
import android.graphics.PixelFormat
import android.graphics.Rect
import android.hardware.display.DisplayManager
import android.hardware.display.VirtualDisplay
import android.media.Image
import android.media.ImageReader
import android.media.projection.MediaProjection
import android.media.projection.MediaProjectionManager
import android.os.Handler
import android.os.HandlerThread
import android.view.Display
import android.view.WindowManager
import com.google.android.gms.tasks.Tasks
import com.google.mlkit.vision.common.InputImage
import com.google.mlkit.vision.text.TextRecognition
import com.google.mlkit.vision.text.latin.TextRecognizerOptions
import java.util.concurrent.CountDownLatch
import java.util.concurrent.TimeUnit

/**
 * Sally's second pair of eyes: SCREENSHOTS + reading the words in them (Google ML Kit, offline).
 * Used when the Accessibility button list doesn't help (games, maps, custom-drawn apps), and
 * when screen control is OFF (then Sally can still see, and points at things for you to tap).
 *
 * Screenshots come from Accessibility when it's on (no pop-up), else from Android's screen
 * capture, which the user allows once ("Let Sally see the screen" in the app).
 */
class ScreenEyes(private val ctx: Context, private val overlay: Overlay) {

    /** A word or line seen in a screenshot, with where it is (screen pixels). */
    data class Seen(val text: String, val box: Rect)

    companion object {
        @Volatile var projecting = false
            private set
    }

    private var projection: MediaProjection? = null
    private var reader: ImageReader? = null
    private var display: VirtualDisplay? = null
    private val frames = HandlerThread("sally-eyes").apply { start() }
    private val lock = Any()
    private var latest: Image? = null
    private val recognizer by lazy { TextRecognition.getClient(TextRecognizerOptions.DEFAULT_OPTIONS) }

    val canSee: Boolean get() = SallyAccessibility.instance != null || projection != null

    /** Start screen capture after the user tapped "Start now" (CaptureActivity). */
    fun startProjection(resultCode: Int, data: Intent) {
        stop()
        val mp = ctx.getSystemService(MediaProjectionManager::class.java).getMediaProjection(resultCode, data) ?: return
        val bounds = ctx.getSystemService(WindowManager::class.java).currentWindowMetrics.bounds
        val w = bounds.width()
        val h = bounds.height()
        val r = ImageReader.newInstance(w, h, PixelFormat.RGBA_8888, 3)
        r.setOnImageAvailableListener({ ir ->
            val img = try { ir.acquireLatestImage() } catch (e: IllegalStateException) { null } ?: return@setOnImageAvailableListener
            synchronized(lock) { latest?.close(); latest = img }        // keep only the newest frame
        }, Handler(frames.looper))
        display = mp.createVirtualDisplay("sally-eyes", w, h, ctx.resources.displayMetrics.densityDpi,
            DisplayManager.VIRTUAL_DISPLAY_FLAG_AUTO_MIRROR, r.surface, null, null)
        mp.registerCallback(object : MediaProjection.Callback() {
            override fun onStop() { SallyLog.add("Screen capture stopped"); release() }
        }, Handler(frames.looper))
        projection = mp
        reader = r
        projecting = true
        SallyLog.add("Screen capture on: Sally can see the screen without screen control ($w x $h)")
    }

    fun stop() { projection?.stop(); release() }

    private fun release() {
        display?.release(); display = null
        reader?.close(); reader = null
        synchronized(lock) { latest?.close(); latest = null }
        projection = null
        projecting = false
    }

    /** A screenshot of what the user sees, without Sally's own glow, banner or marks in it. */
    fun capture(): Bitmap? {
        overlay.hide()
        overlay.hideMarks()
        Thread.sleep(300)
        SallyAccessibility.instance?.let { a -> accessibilityShot(a)?.let { return it } }
        return projectionShot()
    }

    private fun accessibilityShot(a: SallyAccessibility): Bitmap? {
        repeat(2) { attempt ->
            val done = CountDownLatch(1)
            var bmp: Bitmap? = null
            var error = 0
            a.takeScreenshot(Display.DEFAULT_DISPLAY, ctx.mainExecutor, object : AccessibilityService.TakeScreenshotCallback {
                override fun onSuccess(result: AccessibilityService.ScreenshotResult) {
                    val hb = result.hardwareBuffer
                    bmp = Bitmap.wrapHardwareBuffer(hb, result.colorSpace)?.copy(Bitmap.Config.ARGB_8888, false)
                    hb.close()
                    done.countDown()
                }
                override fun onFailure(errorCode: Int) { error = errorCode; done.countDown() }
            })
            done.await(3, TimeUnit.SECONDS)
            if (bmp != null) return bmp
            SallyLog.add("  screenshot failed (code $error)${if (attempt == 0) ", retrying" else ""}")
            Thread.sleep(1100)   // Android allows about one accessibility screenshot per second
        }
        return null
    }

    private fun projectionShot(): Bitmap? {
        if (projection == null) return null
        Thread.sleep(200)   // a fresh frame without Sally's overlay
        synchronized(lock) {
            val img = latest ?: return null
            val plane = img.planes[0]
            val rowPixels = plane.rowStride / plane.pixelStride
            val full = Bitmap.createBitmap(rowPixels, img.height, Bitmap.Config.ARGB_8888)
            full.copyPixelsFromBuffer(plane.buffer.rewind())
            return if (rowPixels == img.width) full else Bitmap.createBitmap(full, 0, 0, img.width, img.height)
        }
    }

    /** Every line and word ML Kit can read in the screenshot. */
    fun read(bmp: Bitmap): List<Seen> {
        val t0 = System.currentTimeMillis()
        val text = Tasks.await(recognizer.process(InputImage.fromBitmap(bmp, 0)), 15, TimeUnit.SECONDS)
        val out = mutableListOf<Seen>()
        // Skip the status bar (clock, battery): never what the user means.
        val bar = ctx.resources.getIdentifier("status_bar_height", "dimen", "android")
            .let { if (it > 0) ctx.resources.getDimensionPixelSize(it) else 0 }
        for (block in text.textBlocks) for (line in block.lines) {
            if ((line.boundingBox?.bottom ?: 0) <= bar + 4) continue
            line.boundingBox?.let { out.add(Seen(line.text, it)) }
            if (line.elements.size > 1) for (e in line.elements) e.boundingBox?.let { out.add(Seen(e.text, it)) }
        }
        SallyLog.add("  read the screenshot: ${out.size} words/lines in ${System.currentTimeMillis() - t0} ms")
        return out
    }

    /** The best match for [query] among what was read: exact > starts with > whole word. */
    fun find(seen: List<Seen>, query: String): Seen? {
        val q = SallyAccessibility.norm(query)
        if (q.isEmpty()) return null
        val word = Regex("\\b${Regex.escape(q)}\\b")
        return seen.map { s ->
            val t = SallyAccessibility.norm(s.text)
            s to when { t == q -> 3; t.startsWith("$q ") -> 2; word.containsMatchIn(t) -> 1; else -> 0 }
        }.filter { it.second > 0 }.maxWithOrNull(compareBy({ it.second }, { -it.first.box.top }))?.first
    }

    /** Lines of text to number on screen (when screen control is off, these are all Sally can see). */
    fun lines(seen: List<Seen>): List<Seen> {
        val lines = seen.filter { s -> seen.none { o -> o !== s && o.box.contains(s.box) && o.text.length > s.text.length } }
        return lines.filter { it.box.width() > 10 && it.box.height() > 10 }.sortedWith(compareBy({ it.box.top / 40 }, { it.box.left }))
    }
}
