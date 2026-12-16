package com.sally.assistant

import android.content.Context
import android.content.Intent
import android.hardware.camera2.CameraCharacteristics
import android.hardware.camera2.CameraManager
import android.net.Uri
import android.os.PowerManager
import android.provider.ContactsContract
import android.provider.Settings
import java.time.LocalDateTime
import java.time.ZoneId

/**
 * Sally's hands. Visible-only rule: every action happens on screen, in the real app.
 * Emails/contacts/events open FILLED IN for the user to tap Send/Save (nothing is sent
 * silently). Ported from sally_agent.py.
 */
class Actions(private val ctx: Context, private val memory: Memory, private val skills: Skills) {
    companion object {
        const val NO_SKILL = "error: no skill for that yet"
    }


    /** Wake the screen before acting (visible-only rule). */
    @Suppress("DEPRECATION")
    fun wake() {
        val pm = ctx.getSystemService(PowerManager::class.java)
        if (!pm.isInteractive) {
            pm.newWakeLock(PowerManager.SCREEN_BRIGHT_WAKE_LOCK or PowerManager.ACQUIRE_CAUSES_WAKEUP, "sally:wake")
                .acquire(5_000)
        }
    }

    fun execute(c: ToolCall): String = try {
        when (c.name) {
            "show_map" -> open(Intent(Intent.ACTION_VIEW, Uri.parse("geo:0,0?q=" + Uri.encode(c.str("query")))))
            "open_wifi_settings" -> open(Intent(Settings.ACTION_WIFI_SETTINGS))
            "turn_on_flashlight" -> torch(true)
            "turn_off_flashlight" -> torch(false)
            "create_calendar_event" -> {
                val begin = millis(c.str("datetime"))
                open(Intent(Intent.ACTION_INSERT).setType("vnd.android.cursor.dir/event")
                    .putExtra("title", c.str("title")).putExtra("beginTime", begin).putExtra("endTime", begin + 3_600_000))
            }
            "create_contact" -> {
                val i = Intent(Intent.ACTION_INSERT).setType(ContactsContract.Contacts.CONTENT_TYPE)
                    .putExtra(ContactsContract.Intents.Insert.NAME, "${c.str("first_name")} ${c.str("last_name")}".trim())
                if (c.str("phone_number").isNotEmpty()) i.putExtra(ContactsContract.Intents.Insert.PHONE, c.str("phone_number"))
                if (c.str("email").isNotEmpty()) i.putExtra(ContactsContract.Intents.Insert.EMAIL, c.str("email"))
                open(i)
            }
            "send_email" -> open(Intent(Intent.ACTION_SENDTO, Uri.parse(
                "mailto:" + c.str("to") + "?subject=" + Uri.encode(c.str("subject")) + "&body=" + Uri.encode(c.str("body")))))
            "remember" -> { memory.remember(c.str("fact")); "done" }
            "recall" -> memory.search(c.str("query")).let { if (it.isEmpty()) "No saved facts found." else it.joinToString("\n") }
            "forget" -> "done (deleted ${memory.forget(c.str("query"))})"
            "operate_phone" -> skills.match(c.str("goal"))?.act?.invoke() ?: NO_SKILL
            else -> "error: unknown action ${c.name}"
        }
    } catch (e: Exception) {
        "error: ${e.message ?: e.javaClass.simpleName}"
    }

    private fun open(i: Intent): String {
        i.addFlags(Intent.FLAG_ACTIVITY_NEW_TASK)
        ctx.startActivity(i)
        return "done"
    }

    private fun torch(on: Boolean): String {
        val cm = ctx.getSystemService(CameraManager::class.java)
        val id = cm.cameraIdList.firstOrNull { cm.getCameraCharacteristics(it).get(CameraCharacteristics.FLASH_INFO_AVAILABLE) == true }
            ?: return "error: no flashlight"
        cm.setTorchMode(id, on)
        return "done"
    }

    private fun millis(iso: String): Long = try {
        LocalDateTime.parse(iso).atZone(ZoneId.systemDefault()).toInstant().toEpochMilli()
    } catch (e: Exception) {
        System.currentTimeMillis()
    }
}
