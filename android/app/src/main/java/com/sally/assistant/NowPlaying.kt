package com.sally.assistant

import android.content.ComponentName
import android.content.Context
import android.media.MediaMetadata
import android.media.session.MediaSessionManager
import android.media.session.PlaybackState
import android.service.notification.NotificationListenerService

/**
 * "What's playing right now?", from the media info every player app publishes (the same title and
 * artist the lock screen shows). Works for YouTube, Spotify, the Music app… Lets Sally CHECK that
 * the song she was asked for is the one playing, not just that some sound is.
 * Needs notification access (Settings > Notifications > Notification access > Sally), which only
 * the user can switch on.
 */
class SallyNotifications : NotificationListenerService()

object NowPlaying {
    data class Track(val title: String, val artist: String, val app: String)

    fun allowed(ctx: Context): Boolean =
        (android.provider.Settings.Secure.getString(ctx.contentResolver, "enabled_notification_listeners") ?: "")
            .contains(ctx.packageName)

    /** The track that's playing now, or null (nothing playing, or no notification access). */
    fun current(ctx: Context): Track? {
        if (!allowed(ctx)) return null
        return try {
            val msm = ctx.getSystemService(MediaSessionManager::class.java)
            msm.getActiveSessions(ComponentName(ctx, SallyNotifications::class.java))
                .firstOrNull { it.playbackState?.state == PlaybackState.STATE_PLAYING }
                ?.let { c ->
                    val m = c.metadata
                    Track(m?.getString(MediaMetadata.METADATA_KEY_TITLE) ?: "",
                        m?.getString(MediaMetadata.METADATA_KEY_ARTIST) ?: m?.getString(MediaMetadata.METADATA_KEY_ALBUM_ARTIST) ?: "",
                        c.packageName)
                }
        } catch (e: Exception) { null }
    }
}
