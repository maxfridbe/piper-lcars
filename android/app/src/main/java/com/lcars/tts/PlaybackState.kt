package com.lcars.tts

import android.os.Handler
import android.os.Looper
import java.util.concurrent.CopyOnWriteArrayList

/**
 * Lightweight thread-safe observable playback state shared between
 * [LcarsPlaybackService] and the LCARS UI activities.
 */
object PlaybackState {
    data class Snapshot(
        val title: String = "LCARS VOCAL CONSOLE",
        val activeText: String = "",
        val status: String = "READY",
        val isActive: Boolean = false,
        val isPaused: Boolean = false,
        val isFinished: Boolean = false,
        val chunkIndex: Int = 0,
        val chunkTotal: Int = 0,
        val queuedCount: Int = 0,
        val hasAudio: Boolean = false,
    )

    private val mainHandler = Handler(Looper.getMainLooper())
    private val listeners = CopyOnWriteArrayList<(Snapshot) -> Unit>()

    @Volatile
    var current: Snapshot = Snapshot()
        private set

    fun update(transform: (Snapshot) -> Snapshot) {
        val next = transform(current)
        current = next
        mainHandler.post {
            for (listener in listeners) {
                listener(next)
            }
        }
    }

    fun addListener(listener: (Snapshot) -> Unit) {
        listeners.add(listener)
        mainHandler.post { listener(current) }
    }

    fun removeListener(listener: (Snapshot) -> Unit) {
        listeners.remove(listener)
    }
}
