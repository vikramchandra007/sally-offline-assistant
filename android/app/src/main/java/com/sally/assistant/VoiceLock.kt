package com.sally.assistant

import android.content.Context
import org.json.JSONArray
import org.json.JSONObject
import java.io.File
import kotlin.math.sqrt

/**
 * Voice lock: Sally obeys ONLY the owner's voice. Voiceprints by ERes2Net (3D-Speaker), which on
 * the PC test let in 0 of 45 other-voice requests (look-alike included) and had a 2.2% error rate
 * on full requests, against 7.5% for the old TitaNet-Small. (android/scripts/compare_voice_*.py)
 *
 * Two voiceprints, so like is always compared with like:
 *   WAKE  the "Hey Sally" part, learned from the first 5 requests (always available)
 *   FULL  whole requests ("Hey Sally, open YouTube"): longer speech, the most reliable check. Learned
 *         at setup if the requests were full ones, else later from confidently recognized requests.
 * Learning happens only while the phone is unlocked with the screen on (the owner is holding it);
 * clips that don't sound like one person (a friend talking during setup) are thrown out. The pass
 * mark is set automatically against built-in reference voices. Near misses are never learned from.
 */
class VoiceLock(ctx: Context) {
    private val file = File(ctx.filesDir, "voice_profile.json")
    private val prefs = ctx.getSharedPreferences("sally", Context.MODE_PRIVATE)

    /** The app's "Voice lock" switch. Off = Sally obeys any voice. */
    val enabled: Boolean get() = prefs.getBoolean("voice_lock", true)

    private val cohortJson = JSONObject(ctx.assets.open("cohort_eres2net.json").bufferedReader().use { it.readText() })
    private fun vecs(a: JSONArray) = List(a.length()) { i -> a.getJSONArray(i).let { v -> FloatArray(v.length()) { v.getDouble(it).toFloat() } } }
    private val cohortWake = vecs(cohortJson.getJSONArray("wake"))
    private val cohortFull = vecs(cohortJson.getJSONArray("full"))

    private class Print(val name: String, val need: Int, val consistent: Float, val cohort: List<FloatArray>) {
        var pending = mutableListOf<FloatArray>()
        var centroid: FloatArray? = null
        var threshold = 0f
    }

    private val wake = Print("wake word", ENROLL, 0.62f, cohortWake)
    private val full = Print("full request", FULL_ENROLL, 0.55f, cohortFull)
    private var thrownOut = 0
    var newModelNote: String? = null; private set     // set when an old voiceprint had to be dropped

    val locked get() = wake.centroid != null
    val threshold: Float get() = wake.threshold
    val status: String
        get() = when {
            !enabled -> "voice lock OFF (any voice is obeyed)"
            locked -> "voice lock ON (wake %.2f%s)".format(wake.threshold,
                full.centroid?.let { ", full requests %.2f".format(full.threshold) } ?: ", learning full requests ${full.pending.size}/$FULL_ENROLL")
            else -> "learning your voice (${wake.pending.size}/$ENROLL)"
        }
    val learned: Int get() = if (locked) ENROLL else wake.pending.size

    init { load() }

    /**
     * One request. [wakeEmb] = the "Hey Sally" part (or a short answer); [fullEmb] = the whole
     * request when it's long enough to judge (null otherwise). Returns (obey, note).
     * learn=false for short answers: too little voice to learn from.
     */
    @Synchronized
    fun hear(wakeEmb: FloatArray, fullEmb: FloatArray?, ownerPresent: Boolean, learn: Boolean = true,
             slack: Float = 0f): Pair<Boolean, String> {
        if (!enabled) return true to "voice lock is off"
        val w = unit(wakeEmb)
        val f = fullEmb?.let { unit(it) }
        val c = wake.centroid
        if (c == null) {
            if (!learn) return true to "still learning the owner's voice"
            if (!ownerPresent) return true to "learning, but the phone is locked: not learned"
            wake.pending.add(w)
            f?.let { full.pending.add(it) }
            tryLock(wake)
            if (locked) tryLock(full)
            save()
            return true to status
        }
        // Judge on the full request when there's a full voiceprint (more speech = more reliable).
        val fc = full.centroid
        val useFull = learn && f != null && fc != null
        val score = if (useFull) dot(f!!, fc!!) else dot(w, c)
        val p = if (useFull) full else wake
        val pass = p.threshold - slack
        if (score < pass) {
            // Strict on purpose (only the owner): a tiny allowance when the phone is unlocked in
            // someone's hand, and NEVER learning from a near miss.
            if (learn && ownerPresent && score >= pass - NEAR_MISS)
                return true to "close ${p.name} match, phone unlocked: accepted, not learned (%.2f vs %.2f)".format(score, pass)
            return false to "not the owner's voice (${p.name} %.2f < %.2f)".format(score, pass)
        }
        // Confident and the owner is holding the phone: learn a little more of their real voice.
        if (learn && ownerPresent && score >= pass + ADAPT_ABOVE) {
            if (dot(w, c) >= wake.threshold + ADAPT_ABOVE) wake.centroid = blend(c, w)
            if (f != null) {
                if (fc == null) { full.pending.add(f); tryLock(full) }
                else if (useFull) full.centroid = blend(fc, f)
            }
            save()
        }
        return true to "owner (${p.name} %.2f)".format(score)
    }

    @Synchronized
    fun reset() {
        for (p in listOf(wake, full)) { p.pending.clear(); p.centroid = null; p.threshold = 0f }
        thrownOut = 0
        newModelNote = null
        save()
    }

    private fun blend(c: FloatArray, e: FloatArray) = unit(FloatArray(c.size) { (1 - ADAPT_RATE) * c[it] + ADAPT_RATE * e[it] })

    private fun tryLock(p: Print) {
        if (p.centroid != null || p.pending.size < p.need) return
        // Each clip vs the average of the OTHER clips; drop the worst until all pass (one person only).
        val group = p.pending.toMutableList()
        while (group.size >= 2) {
            val scores = group.indices.map { i -> dot(group[i], unit(mean(group.filterIndexed { j, _ -> j != i }))) }
            val worst = scores.indices.minByOrNull { scores[it] }!!
            if (scores[worst] >= p.consistent) break
            group.removeAt(worst)
        }
        thrownOut += p.pending.size - group.size
        if (group.size < p.need) { p.pending = group; return }
        val c = unit(mean(group))
        val own = group.indices.map { i -> dot(group[i], unit(mean(group.filterIndexed { j, _ -> j != i }))) }
        val closestOther = p.cohort.maxOf { dot(it, c) }
        // Halfway between the closest other voice and the owner's weakest clip, at least 0.12 above
        // every reference voice, never above 0.6.
        p.threshold = ((closestOther + own.min()) / 2).coerceIn(minOf(closestOther + 0.12f, MAX_THRESHOLD), MAX_THRESHOLD)
        p.centroid = c
        p.pending.clear()
        SallyLog.add("Voice learned (${p.name}): pass mark %.2f (closest reference voice %.2f, your weakest clip %.2f, thrown out %d)"
            .format(p.threshold, closestOther, own.min(), thrownOut))
    }

    private fun save() {
        fun js(p: Print) = JSONObject()
            .put("pending", JSONArray(p.pending.map { JSONArray(it.toList()) }))
            .put("centroid", p.centroid?.let { JSONArray(it.toList()) } ?: JSONObject.NULL)
            .put("threshold", p.threshold.toDouble())
        file.writeText(JSONObject().put("model", MODEL).put("wake", js(wake)).put("full", js(full)).toString())
    }

    private fun load() {
        if (!file.exists()) return
        val o = JSONObject(file.readText())
        if (o.optString("model") != MODEL) {
            // A voiceprint from the old model can't be compared with the new one: learn again.
            newModelNote = "I have a better voice model now, so I need to learn your voice again. Say 5 requests " +
                "starting with Hey Sally, like Hey Sally, open YouTube, with the phone unlocked."
            SallyLog.add("Voice lock: new voice model, the old voiceprint was dropped; learning your voice again")
            save()
            return
        }
        fun vec(a: JSONArray) = FloatArray(a.length()) { a.getDouble(it).toFloat() }
        for ((p, key) in listOf(wake to "wake", full to "full")) {
            val j = o.optJSONObject(key) ?: continue
            p.pending = j.getJSONArray("pending").let { a -> MutableList(a.length()) { vec(a.getJSONArray(it)) } }
            p.centroid = j.optJSONArray("centroid")?.let { vec(it) }
            p.threshold = j.optDouble("threshold", 0.0).toFloat()
        }
    }

    companion object {
        const val MODEL = "eres2net"
        const val MODEL_FILE = "3dspeaker_eres2net_en_voxceleb.onnx"
        const val ENROLL = 5
        const val FULL_ENROLL = 3
        const val ADAPT_ABOVE = 0.08f
        const val ADAPT_RATE = 0.05f
        const val NEAR_MISS = 0.04f
        const val MAX_THRESHOLD = 0.6f
        /** A request this long (seconds of audio) is judged on the whole thing, not just "Hey Sally". */
        const val FULL_SECONDS = 1.8f

        fun dot(a: FloatArray, b: FloatArray): Float { var s = 0f; for (i in a.indices) s += a[i] * b[i]; return s }
        fun unit(v: FloatArray): FloatArray { val n = sqrt(dot(v, v)).coerceAtLeast(1e-9f); return FloatArray(v.size) { v[it] / n } }
        fun mean(vs: List<FloatArray>): FloatArray = FloatArray(vs[0].size) { i -> vs.sumOf { it[i].toDouble() }.toFloat() / vs.size }
    }
}
