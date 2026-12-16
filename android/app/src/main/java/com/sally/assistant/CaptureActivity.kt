package com.sally.assistant

import android.app.Activity
import android.content.Intent
import android.media.projection.MediaProjectionManager
import android.os.Bundle

/**
 * Asks Android for screen capture. Android shows its own "Start now" dialog; only the user can
 * allow it. The OK goes to SallyService, so Sally can see the screen with screen control off.
 */
class CaptureActivity : Activity() {
    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        startActivityForResult(getSystemService(MediaProjectionManager::class.java).createScreenCaptureIntent(), 7)
    }

    @Deprecated("Activity result API is fine for a one-off dialog")
    override fun onActivityResult(requestCode: Int, resultCode: Int, data: Intent?) {
        super.onActivityResult(requestCode, resultCode, data)
        if (requestCode == 7 && resultCode == RESULT_OK && data != null) {
            startForegroundService(Intent(this, SallyService::class.java).setAction(SallyService.ACTION_EYES)
                .putExtra("code", resultCode).putExtra("data", data))
        } else {
            SallyLog.add("Screen capture not allowed")
        }
        finish()
    }
}
