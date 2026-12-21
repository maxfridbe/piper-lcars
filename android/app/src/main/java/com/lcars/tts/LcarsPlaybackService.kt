package com.lcars.tts

import android.app.Notification
import android.app.NotificationChannel
import android.app.NotificationManager
import android.app.PendingIntent
import android.app.Service
import android.content.Intent
import android.content.pm.ServiceInfo
import android.media.AudioAttributes
import android.media.AudioFormat
import android.media.AudioTrack
import android.os.Build
import android.os.Handler
import android.os.IBinder
import android.os.Looper
import android.widget.Toast
import androidx.core.app.NotificationCompat
import androidx.media.app.NotificationCompat.MediaStyle
import java.io.File
import java.util.concurrent.atomic.AtomicBoolean

/**
 * Foreground playback service providing an Android notification dropdown shade
 * with Play/Pause, Save, Share, and Stop controls while streaming LCARS speech.
 */
class LcarsPlaybackService : Service() {
    companion object {
        const val ACTION_START = "com.lcars.tts.action.START"
        const val ACTION_TOGGLE_PAUSE = "com.lcars.tts.action.TOGGLE_PAUSE"
        const val ACTION_REPLAY = "com.lcars.tts.action.REPLAY"
        const val ACTION_SAVE = "com.lcars.tts.action.SAVE"
        const val ACTION_SHARE = "com.lcars.tts.action.SHARE"
        const val ACTION_STOP = "com.lcars.tts.action.STOP"

        const val EXTRA_TITLE = "title"
        const val EXTRA_TEXT = "text"

        private const val CHANNEL_ID = "lcars_playback"
        private const val NOTIFICATION_ID = 47634
        private const val DEFAULT_SPEED = 0.85f
        private const val DEFAULT_VOLUME = 1.2f
    }

    private val mainHandler = Handler(Looper.getMainLooper())
    private val pauseLock = Object()
    private val cancelled = AtomicBoolean(false)
    private val paused = AtomicBoolean(false)
    private val finished = AtomicBoolean(false)

    @Volatile
    private var currentTitle: String = "LCARS Voice"

    @Volatile
    private var currentText: String = ""

    @Volatile
    private var currentTrack: AudioTrack? = null

    @Volatile
    private var workerThread: Thread? = null

    private val wavLock = Object()
    private val activeWavFile: File
        get() = File(cacheDir, "active_lcars_playback.wav")

    override fun onCreate() {
        super.onCreate()
        ensureChannel()
    }

    override fun onBind(intent: Intent?): IBinder? = null

    override fun onStartCommand(intent: Intent?, flags: Int, startId: Int): Int {
        when (intent?.action) {
            ACTION_START -> {
                val title = intent.getStringExtra(EXTRA_TITLE)?.takeIf { it.isNotBlank() } ?: "LCARS Document"
                val text = intent.getStringExtra(EXTRA_TEXT).orEmpty().trim()
                if (text.isNotEmpty()) {
                    startPlayback(title, text)
                }
            }
            ACTION_TOGGLE_PAUSE -> togglePause()
            ACTION_REPLAY -> {
                if (currentText.isNotEmpty()) {
                    startPlayback(currentTitle, currentText)
                }
            }
            ACTION_SAVE -> saveCurrentWav()
            ACTION_SHARE -> shareCurrentWav()
            ACTION_STOP -> {
                stopPlaybackWorker()
                stopForeground(STOP_FOREGROUND_REMOVE)
                stopSelf()
            }
        }
        return START_NOT_STICKY
    }

    override fun onDestroy() {
        stopPlaybackWorker()
        super.onDestroy()
    }

    private fun startPlayback(title: String, text: String) {
        stopPlaybackWorker()
        currentTitle = title
        currentText = text
        cancelled.set(false)
        paused.set(false)
        finished.set(false)

        val notification = buildNotification("Synthesizing LCARS audio...")
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.Q) {
            startForeground(NOTIFICATION_ID, notification, ServiceInfo.FOREGROUND_SERVICE_TYPE_MEDIA_PLAYBACK)
        } else {
            startForeground(NOTIFICATION_ID, notification)
        }

        val thread = Thread {
            runStreamingSynthesis(title, text)
        }.apply {
            name = "lcars-playback"
            start()
        }
        workerThread = thread
    }

    private fun runStreamingSynthesis(title: String, text: String) {
        var track: AudioTrack? = null
        try {
            LcarsEngine.nativeInit()
            val sampleRate = LcarsEngine.nativeSampleRate()
            synchronized(wavLock) {
                WavUtil.createEmptyWav(activeWavFile, sampleRate)
            }

            val minBuf = AudioTrack.getMinBufferSize(
                sampleRate,
                AudioFormat.CHANNEL_OUT_MONO,
                AudioFormat.ENCODING_PCM_16BIT,
            ).coerceAtLeast(8192)

            track = AudioTrack.Builder()
                .setAudioAttributes(
                    AudioAttributes.Builder()
                        .setUsage(AudioAttributes.USAGE_MEDIA)
                        .setContentType(AudioAttributes.CONTENT_TYPE_SPEECH)
                        .build(),
                )
                .setAudioFormat(
                    AudioFormat.Builder()
                        .setEncoding(AudioFormat.ENCODING_PCM_16BIT)
                        .setSampleRate(sampleRate)
                        .setChannelMask(AudioFormat.CHANNEL_OUT_MONO)
                        .build(),
                )
                .setBufferSizeInBytes(minBuf * 2)
                .setTransferMode(AudioTrack.MODE_STREAM)
                .build()
            currentTrack = track
            track.play()

            val chunks = splitIntoChunks(text, maxChars = 320)
            for ((index, chunk) in chunks.withIndex()) {
                if (cancelled.get()) break
                waitWhilePaused()
                if (cancelled.get()) break

                updateNotification("Speaking ${index + 1}/${chunks.size} · $title")
                val pcm = LcarsEngine.nativeSynthesizePcm16(chunk, DEFAULT_SPEED, DEFAULT_VOLUME, true)
                if (cancelled.get()) break
                if (pcm.isEmpty()) continue

                synchronized(wavLock) {
                    WavUtil.appendPcmAndPatchHeader(activeWavFile, pcm, sampleRate)
                }

                // Stream PCM in small slices so Pause responds nearly instantaneously.
                var offset = 0
                val sliceSize = 4096
                while (offset < pcm.size && !cancelled.get()) {
                    waitWhilePaused()
                    if (cancelled.get()) break
                    val len = minOf(sliceSize, pcm.size - offset)
                    val written = track.write(pcm, offset, len)
                    if (written <= 0) break
                    offset += written
                }
            }

            if (!cancelled.get()) {
                finished.set(true)
                updateNotification("Playback complete · Tap Save or Share")
            }
        } catch (err: Throwable) {
            if (!cancelled.get()) {
                updateNotification("Error: ${err.message ?: "synthesis failed"}")
            }
        } finally {
            try {
                track?.stop()
                track?.release()
            } catch (_: Throwable) {
            }
            if (currentTrack === track) {
                currentTrack = null
            }
        }
    }

    private fun waitWhilePaused() {
        synchronized(pauseLock) {
            while (paused.get() && !cancelled.get()) {
                try {
                    pauseLock.wait()
                } catch (_: InterruptedException) {
                    return
                }
            }
        }
    }

    private fun togglePause() {
        if (finished.get()) {
            if (currentText.isNotEmpty()) {
                startPlayback(currentTitle, currentText)
            }
            return
        }
        val nowPaused = !paused.get()
        paused.set(nowPaused)
        try {
            if (nowPaused) {
                currentTrack?.pause()
                updateNotification("Paused · $currentTitle")
            } else {
                currentTrack?.play()
                synchronized(pauseLock) { pauseLock.notifyAll() }
                updateNotification("Playing · $currentTitle")
            }
        } catch (_: Throwable) {
        }
    }

    private fun stopPlaybackWorker() {
        cancelled.set(true)
        paused.set(false)
        synchronized(pauseLock) { pauseLock.notifyAll() }
        try {
            currentTrack?.pause()
            currentTrack?.flush()
            currentTrack?.stop()
        } catch (_: Throwable) {
        }
        workerThread?.interrupt()
        workerThread = null
    }

    private fun saveCurrentWav() {
        Thread {
            try {
                val wav = activeWavFile
                val savedPath = synchronized(wavLock) {
                    if (!wav.exists() || wav.length() <= WavUtil.HEADER_BYTES) {
                        throw IllegalStateException("Audio not ready yet")
                    }
                    WavUtil.saveToMusic(this, wav, currentTitle)
                }
                showToast("Saved to $savedPath")
            } catch (err: Throwable) {
                showToast("Save failed: ${err.message}")
            }
        }.start()
    }

    private fun shareCurrentWav() {
        Thread {
            try {
                val wav = activeWavFile
                val uri = synchronized(wavLock) {
                    if (!wav.exists() || wav.length() <= WavUtil.HEADER_BYTES) {
                        throw IllegalStateException("Audio not ready yet")
                    }
                    WavUtil.prepareShareUri(this, wav, currentTitle)
                }
                val shareIntent = Intent(Intent.ACTION_SEND).apply {
                    type = "audio/wav"
                    putExtra(Intent.EXTRA_STREAM, uri)
                    putExtra(Intent.EXTRA_SUBJECT, currentTitle)
                    addFlags(Intent.FLAG_GRANT_READ_URI_PERMISSION)
                    addFlags(Intent.FLAG_ACTIVITY_NEW_TASK)
                }
                val chooser = Intent.createChooser(shareIntent, "Share LCARS Audio").apply {
                    addFlags(Intent.FLAG_ACTIVITY_NEW_TASK)
                }
                startActivity(chooser)
            } catch (err: Throwable) {
                showToast("Share failed: ${err.message}")
            }
        }.start()
    }

    private fun showToast(message: String) {
        mainHandler.post {
            Toast.makeText(applicationContext, message, Toast.LENGTH_SHORT).show()
        }
    }

    private fun ensureChannel() {
        val manager = getSystemService(NotificationManager::class.java)
        val channel = NotificationChannel(
            CHANNEL_ID,
            "LCARS Audio Playback",
            NotificationManager.IMPORTANCE_LOW,
        ).apply {
            description = "Play, pause, save, and share synthesized LCARS voice playback"
            setShowBadge(false)
        }
        manager.createNotificationChannel(channel)
    }

    private fun updateNotification(statusText: String) {
        val manager = getSystemService(NotificationManager::class.java)
        manager.notify(NOTIFICATION_ID, buildNotification(statusText))
    }

    private fun buildNotification(statusText: String): Notification {
        val openIntent = PendingIntent.getActivity(
            this,
            0,
            Intent(this, LcarsReaderActivity::class.java).apply {
                addFlags(Intent.FLAG_ACTIVITY_SINGLE_TOP)
            },
            PendingIntent.FLAG_IMMUTABLE or PendingIntent.FLAG_UPDATE_CURRENT,
        )

        val playPauseAction = if (finished.get()) {
            NotificationCompat.Action.Builder(
                android.R.drawable.ic_media_play,
                "Replay",
                serviceIntent(ACTION_REPLAY, 1),
            ).build()
        } else if (paused.get()) {
            NotificationCompat.Action.Builder(
                android.R.drawable.ic_media_play,
                "Play",
                serviceIntent(ACTION_TOGGLE_PAUSE, 1),
            ).build()
        } else {
            NotificationCompat.Action.Builder(
                android.R.drawable.ic_media_pause,
                "Pause",
                serviceIntent(ACTION_TOGGLE_PAUSE, 1),
            ).build()
        }

        val saveAction = NotificationCompat.Action.Builder(
            android.R.drawable.ic_menu_save,
            "Save",
            serviceIntent(ACTION_SAVE, 2),
        ).build()

        val shareAction = NotificationCompat.Action.Builder(
            android.R.drawable.ic_menu_share,
            "Share",
            serviceIntent(ACTION_SHARE, 3),
        ).build()

        val stopAction = NotificationCompat.Action.Builder(
            android.R.drawable.ic_menu_close_clear_cancel,
            "Stop",
            serviceIntent(ACTION_STOP, 4),
        ).build()

        return NotificationCompat.Builder(this, CHANNEL_ID)
            .setSmallIcon(android.R.drawable.ic_btn_speak_now)
            .setContentTitle(currentTitle)
            .setContentText(statusText)
            .setContentIntent(openIntent)
            .setOngoing(!finished.get())
            .setOnlyAlertOnce(true)
            .setVisibility(NotificationCompat.VISIBILITY_PUBLIC)
            .addAction(playPauseAction)
            .addAction(saveAction)
            .addAction(shareAction)
            .addAction(stopAction)
            .setStyle(MediaStyle().setShowActionsInCompactView(0, 1, 2))
            .build()
    }

    private fun serviceIntent(action: String, requestCode: Int): PendingIntent {
        val intent = Intent(this, LcarsPlaybackService::class.java).setAction(action)
        return PendingIntent.getService(
            this,
            requestCode,
            intent,
            PendingIntent.FLAG_IMMUTABLE or PendingIntent.FLAG_UPDATE_CURRENT,
        )
    }

    /** Groups lines/sentences into ~320-char chunks so playback starts quickly without mid-sentence cuts. */
    private fun splitIntoChunks(text: String, maxChars: Int): List<String> {
        val rawSentences = text.split(Regex("(?<=[.!?])\\s+|\\n+"))
            .map { it.trim() }
            .filter { it.isNotEmpty() }
        val out = mutableListOf<String>()
        val cur = StringBuilder()
        for (sentence in rawSentences) {
            if (cur.isNotEmpty() && cur.length + 1 + sentence.length > maxChars) {
                out.add(cur.toString())
                cur.setLength(0)
            }
            if (cur.isNotEmpty()) cur.append(' ')
            cur.append(sentence)
        }
        if (cur.isNotEmpty()) {
            out.add(cur.toString())
        }
        return out
    }
}
