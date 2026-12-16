package com.sally.assistant

import android.Manifest
import android.app.Activity
import android.content.Intent
import android.graphics.Typeface
import android.net.Uri
import android.os.Bundle
import android.provider.Settings
import android.view.View
import android.widget.Button
import android.widget.EditText
import android.widget.LinearLayout
import android.widget.ScrollView
import android.widget.Switch
import android.widget.TextView

/** Sally's control screen: on/off, permissions, a typed-command box, and the live log. */
class MainActivity : Activity() {
    private lateinit var overlayButton: Button
    private lateinit var screenButton: Button
    private lateinit var settingsButton: Button
    private lateinit var dndButton: Button
    private lateinit var eyesButton: Button
    private lateinit var playingButton: Button

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        val d = resources.displayMetrics.density
        val pad = (16 * d).toInt()

        val title = TextView(this).apply { text = "Sally"; textSize = 30f; setTypeface(typeface, Typeface.BOLD) }
        val toggle = Switch(this).apply {
            text = "Sally is on"
            textSize = 18f
            isChecked = SallyService.running
            setOnCheckedChangeListener { _, on ->
                if (on) startForegroundService(Intent(this@MainActivity, SallyService::class.java))
                else startService(Intent(this@MainActivity, SallyService::class.java).setAction(SallyService.ACTION_STOP))
            }
        }
        overlayButton = Button(this).apply {
            text = "Allow the screen glow"
            setOnClickListener {
                startActivity(Intent(Settings.ACTION_MANAGE_OVERLAY_PERMISSION, Uri.parse("package:$packageName")))
            }
        }
        screenButton = Button(this).apply {
            text = "Allow screen control (Accessibility > Sally)"
            setOnClickListener { startActivity(Intent(Settings.ACTION_ACCESSIBILITY_SETTINGS)) }
        }
        settingsButton = Button(this).apply {
            text = "Allow changing settings (brightness)"
            setOnClickListener {
                startActivity(Intent(Settings.ACTION_MANAGE_WRITE_SETTINGS, Uri.parse("package:$packageName")))
            }
        }
        dndButton = Button(this).apply {
            text = "Allow Do Not Disturb (silent mode)"
            setOnClickListener { startActivity(Intent(Settings.ACTION_NOTIFICATION_POLICY_ACCESS_SETTINGS)) }
        }
        eyesButton = Button(this).apply {
            text = "Let Sally see the screen (for when screen control is off)"
            setOnClickListener { startActivity(Intent(this@MainActivity, CaptureActivity::class.java)) }
        }
        playingButton = Button(this).apply {
            text = "Allow notification access (so Sally can see what's playing)"
            setOnClickListener { startActivity(Intent(Settings.ACTION_NOTIFICATION_LISTENER_SETTINGS)) }
        }
        voiceLabel = TextView(this).apply { textSize = 14f }
        val prefs = getSharedPreferences("sally", MODE_PRIVATE)
        val voiceLock = Switch(this).apply {
            text = "Voice lock (only obey my voice)"
            isChecked = prefs.getBoolean("voice_lock", true)
            setOnCheckedChangeListener { _, on ->
                prefs.edit().putBoolean("voice_lock", on).apply()
                SallyLog.add(if (on) "Voice lock turned ON" else "Voice lock turned OFF: any voice is obeyed")
            }
        }
        val resetVoice = Button(this).apply {
            text = "Reset voice (learn my voice again)"
            setOnClickListener {
                startService(Intent(this@MainActivity, SallyService::class.java).setAction(SallyService.ACTION_RESET_VOICE))
            }
        }
        val input = EditText(this).apply { hint = "Type a request for Sally"; isSingleLine = true }
        val send = Button(this).apply {
            text = "Send"
            setOnClickListener {
                val t = input.text.toString().trim()
                if (t.isNotEmpty()) {
                    startForegroundService(Intent(this@MainActivity, SallyService::class.java)
                        .setAction(SallyService.ACTION_COMMAND).putExtra("text", t))
                    input.setText("")
                    toggle.isChecked = true
                }
            }
        }
        val row = LinearLayout(this).apply {
            orientation = LinearLayout.HORIZONTAL
            addView(input, LinearLayout.LayoutParams(0, LinearLayout.LayoutParams.WRAP_CONTENT, 1f))
            addView(send)
        }
        val log = TextView(this).apply { typeface = Typeface.MONOSPACE; textSize = 11f; text = SallyLog.text() }
        val scroll = ScrollView(this).apply { addView(log) }

        val root = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            setPadding(pad, pad, pad, pad)
            addView(title)
            addView(toggle)
            addView(voiceLabel)
            addView(voiceLock)
            addView(overlayButton)
            addView(screenButton)
            addView(settingsButton)
            addView(dndButton)
            addView(eyesButton)
            addView(playingButton)
            addView(resetVoice)
            addView(row)
            addView(scroll, LinearLayout.LayoutParams(LinearLayout.LayoutParams.MATCH_PARENT, 0, 1f))
        }
        setContentView(root)
        SallyLog.listener = { t ->
            log.text = t
            voiceLabel.text = SallyService.voiceStatus
            scroll.post { scroll.fullScroll(View.FOCUS_DOWN) }
        }
        requestPermissions(arrayOf(Manifest.permission.RECORD_AUDIO, Manifest.permission.READ_CONTACTS,
            Manifest.permission.CALL_PHONE), 1)
        // Start Sally while this screen is visible: Android 11 only lets a service use the
        // microphone in the background if it was started from the foreground.
        if (!SallyService.running) {
            startForegroundService(Intent(this, SallyService::class.java))
            toggle.isChecked = true
        }
    }

    private lateinit var voiceLabel: TextView

    override fun onResume() {
        super.onResume()
        overlayButton.visibility = if (Settings.canDrawOverlays(this)) View.GONE else View.VISIBLE
        screenButton.visibility = if (SallyAccessibility.instance != null) View.GONE else View.VISIBLE
        settingsButton.visibility = if (Settings.System.canWrite(this)) View.GONE else View.VISIBLE
        eyesButton.visibility = if (SallyAccessibility.instance != null || ScreenEyes.projecting) View.GONE else View.VISIBLE
        playingButton.visibility = if (NowPlaying.allowed(this)) View.GONE else View.VISIBLE
        dndButton.visibility = if (getSystemService(android.app.NotificationManager::class.java)
                .isNotificationPolicyAccessGranted) View.GONE else View.VISIBLE
        voiceLabel.text = SallyService.voiceStatus
    }
}
