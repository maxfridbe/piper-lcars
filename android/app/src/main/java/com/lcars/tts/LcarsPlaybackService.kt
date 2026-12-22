package com.lcars.tts

import android.app.Notification
import android.app.NotificationChannel
import android.app.NotificationManager
import android.app.PendingIntent
import android.app.Service
import android.content.Intent
import android.content.pm.ServiceInfo
import android.media.AudioAttributes
import android.media.AudioFocusRequest
import android.media.AudioFormat
import android.media.AudioManager
import android.media.AudioTrack
import android.os.Build
import android.os.Handler
import android.os.IBinder
import android.os.Looper
import android.widget.Toast
import androidx.core.app.NotificationCompat
import androidx.media.app.NotificationCompat.MediaStyle
import java.io.File
import java.util.concurrent.ArrayBlockingQueue
import java.util.concurrent.TimeUnit
import java.util.concurrent.atomic.AtomicBoolean
import java.util.concurrent.atomic.AtomicLong

/**
 * Foreground media service providing an Android notification dropdown shade
 * with Play/Pause, Save, Share, and Stop controls, fast pipelined synthesis,
 * strict per-session cancellation (zero audio overlap), AudioFocus integration,
 * and automatic FIFO queueing when new messages arrive during playback.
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
        const val EXTRA_SPEED = "speed"
        const val EXTRA_VOLUME = "volume"
        const val EXTRA_PREPROCESS = "preprocess"
        const val EXTRA_ENQUEUE = "enqueue"

        private const val CHANNEL_ID = "lcars_playback"
        private const val NOTIFICATION_ID = 47634
        private const val DEFAULT_SPEED = 0.85f
        private const val DEFAULT_VOLUME = 1.2f
    }

    private data class PlaybackRequest(
        val title: String,
        val text: String,
        val speed: Float,
        val volume: Float,
        val preprocess: Boolean,
    )

    private sealed interface QueueItem {
        data class Audio(val index: Int, val total: Int, val pcm: ByteArray) : QueueItem
        data object EndOfStream : QueueItem
    }

    private class ActiveSession(
        val id: Long,
        val request: PlaybackRequest,
    ) {
        val cancelled = AtomicBoolean(false)

        @Volatile
        var track: AudioTrack? = null

        @Volatile
        var synthThread: Thread? = null

        @Volatile
        var audioThread: Thread? = null

        fun cancel(pauseLock: Object) {
            cancelled.set(true)
            synchronized(pauseLock) { pauseLock.notifyAll() }
            try {
                track?.pause()
                track?.flush()
                track?.stop()
            } catch (_: Throwable) {
            }
            synthThread?.interrupt()
            audioThread?.interrupt()
        }
    }

    private val mainHandler = Handler(Looper.getMainLooper())
    private val sessionLock = Object()
    private val audioDeviceLock = Object()
    private val pauseLock = Object()
    private val wavLock = Object()

    private val sessionGen = AtomicLong(0)
    private val paused = AtomicBoolean(false)
    private val pausedByFocusLoss = AtomicBoolean(false)
    private val finished = AtomicBoolean(false)

    private val pendingQueue = ArrayDeque<PlaybackRequest>()

    @Volatile
    private var activeSession: ActiveSession? = null

    @Volatile
    private var lastRequest: PlaybackRequest? = null

    private var audioManager: AudioManager? = null
    private var audioFocusRequest: AudioFocusRequest? = null

    private val activeWavFile: File
        get() = File(cacheDir, "active_lcars_playback.wav")

    private val audioFocusListener = AudioManager.OnAudioFocusChangeListener { change ->
        when (change) {
            AudioManager.AUDIOFOCUS_LOSS_TRANSIENT,
            AudioManager.AUDIOFOCUS_LOSS_TRANSIENT_CAN_DUCK -> {
                if (activeSession != null && !finished.get() && !paused.get()) {
                    pausedByFocusLoss.set(true)
                    setPausedInternal(true)
                }
            }
            AudioManager.AUDIOFOCUS_GAIN -> {
                if (pausedByFocusLoss.compareAndSet(true, false) && activeSession != null && !finished.get()) {
                    setPausedInternal(false)
                }
            }
            AudioManager.AUDIOFOCUS_LOSS -> {
                pausedByFocusLoss.set(false)
                if (activeSession != null && !finished.get() && !paused.get()) {
                    setPausedInternal(true)
                }
            }
        }
    }

    override fun onCreate() {
        super.onCreate()
        audioManager = getSystemService(AudioManager::class.java)
        ensureChannel()
    }

    override fun onBind(intent: Intent?): IBinder? = null

    override fun onStartCommand(intent: Intent?, flags: Int, startId: Int): Int {
        when (intent?.action) {
            ACTION_START -> {
                val title = intent.getStringExtra(EXTRA_TITLE)?.takeIf { it.isNotBlank() } ?: "LCARS Voice"
                val text = intent.getStringExtra(EXTRA_TEXT).orEmpty().trim()
                val speed = intent.getFloatExtra(EXTRA_SPEED, DEFAULT_SPEED).coerceIn(0.4f, 1.8f)
                val volume = intent.getFloatExtra(EXTRA_VOLUME, DEFAULT_VOLUME).coerceIn(0.1f, 2.5f)
                val preprocess = intent.getBooleanExtra(EXTRA_PREPROCESS, true)
                val enqueue = intent.getBooleanExtra(EXTRA_ENQUEUE, false)
                if (text.isNotEmpty()) {
                    handleStartRequest(
                        PlaybackRequest(title, text, speed, volume, preprocess),
                        enqueue,
                    )
                }
            }
            ACTION_TOGGLE_PAUSE -> togglePause()
            ACTION_REPLAY -> {
                val req = lastRequest
                if (req != null) {
                    handleStartRequest(req, enqueue = false)
                }
            }
            ACTION_SAVE -> saveCurrentWav()
            ACTION_SHARE -> shareCurrentWav()
            ACTION_STOP -> {
                stopAllAndReset()
                stopForeground(STOP_FOREGROUND_REMOVE)
                stopSelf()
            }
        }
        return START_NOT_STICKY
    }

    override fun onDestroy() {
        stopAllAndReset()
        super.onDestroy()
    }

    private fun handleStartRequest(request: PlaybackRequest, enqueue: Boolean) {
        synchronized(sessionLock) {
            val running = activeSession
            if (enqueue && running != null && !running.cancelled.get() && !finished.get()) {
                pendingQueue.addLast(request)
                val qSize = pendingQueue.size
                PlaybackState.update { it.copy(queuedCount = qSize) }
                updateNotification(formatNotificationStatus(PlaybackState.current.status, running.request.title, qSize))
                showToast("Queued (#$qSize): ${request.title}")
                return
            }

            if (!enqueue) {
                pendingQueue.clear()
            }
            running?.cancel(pauseLock)
            launchSessionLocked(request)
        }
    }

    private fun launchSessionLocked(request: PlaybackRequest) {
        val session = ActiveSession(sessionGen.incrementAndGet(), request)
        activeSession = session
        lastRequest = request
        paused.set(false)
        pausedByFocusLoss.set(false)
        finished.set(false)

        val chunks = TextChunker.splitIntoFastChunks(request.text)
        val qSize = pendingQueue.size
        val initStatus = "SYNTHESIZING 1/${chunks.size}..."

        PlaybackState.update {
            PlaybackState.Snapshot(
                title = request.title,
                activeText = request.text,
                status = initStatus,
                isActive = true,
                isPaused = false,
                isFinished = false,
                chunkIndex = 0,
                chunkTotal = chunks.size,
                queuedCount = qSize,
                hasAudio = false,
            )
        }

        val notification = buildNotification(formatNotificationStatus(initStatus, request.title, qSize))
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.Q) {
            startForeground(NOTIFICATION_ID, notification, ServiceInfo.FOREGROUND_SERVICE_TYPE_MEDIA_PLAYBACK)
        } else {
            startForeground(NOTIFICATION_ID, notification)
        }

        // Bounded queue pipelines chunk N+1 synthesis while chunk N is playing,
        // giving ~1s time-to-first-audio and gapless continuous speech with low RAM.
        val queue = ArrayBlockingQueue<QueueItem>(3)

        val producer = Thread {
            try {
                LcarsEngine.nativeInit()
                for ((idx, chunk) in chunks.withIndex()) {
                    if (session.cancelled.get()) break
                    val pcm = LcarsEngine.nativeSynthesizePcm16(
                        chunk,
                        request.speed,
                        request.volume,
                        request.preprocess,
                    )
                    if (session.cancelled.get()) break
                    if (pcm.isEmpty()) continue
                    val item = QueueItem.Audio(idx + 1, chunks.size, pcm)
                    while (!session.cancelled.get()) {
                        if (queue.offer(item, 100, TimeUnit.MILLISECONDS)) break
                    }
                }
            } catch (err: Throwable) {
                if (!session.cancelled.get()) {
                    val msg = "Error: ${err.message ?: "synthesis failed"}"
                    updateNotification(msg)
                    PlaybackState.update {
                        it.copy(status = msg, isActive = false, isPaused = false)
                    }
                }
            } finally {
                while (!queue.offer(QueueItem.EndOfStream)) {
                    queue.poll()
                }
            }
        }.apply {
            name = "lcars-synth-${session.id}"
            start()
        }

        val consumer = Thread {
            runAudioConsumer(session, queue)
        }.apply {
            name = "lcars-audio-${session.id}"
            start()
        }

        session.synthThread = producer
        session.audioThread = consumer
    }

    private fun runAudioConsumer(session: ActiveSession, queue: ArrayBlockingQueue<QueueItem>) {
        // Strictly serialize AudioTrack ownership so two sessions can NEVER play over each other.
        synchronized(audioDeviceLock) {
            if (session.cancelled.get()) return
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

                requestAudioFocus()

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
                session.track = track
                if (!paused.get() && !session.cancelled.get()) {
                    track.play()
                }

                while (!session.cancelled.get()) {
                    val item = try {
                        queue.poll(150, TimeUnit.MILLISECONDS)
                    } catch (_: InterruptedException) {
                        if (session.cancelled.get()) break else continue
                    } ?: continue

                    when (item) {
                        QueueItem.EndOfStream -> break
                        is QueueItem.Audio -> {
                            synchronized(wavLock) {
                                WavUtil.appendPcmAndPatchHeader(activeWavFile, item.pcm, sampleRate)
                            }
                            waitWhilePaused(session)
                            if (session.cancelled.get()) break

                            val qSize = synchronized(sessionLock) { pendingQueue.size }
                            val status = "SPEAKING ${item.index}/${item.total}"
                            updateNotification(formatNotificationStatus(status, session.request.title, qSize))
                            PlaybackState.update {
                                it.copy(
                                    status = status,
                                    chunkIndex = item.index,
                                    chunkTotal = item.total,
                                    queuedCount = qSize,
                                    hasAudio = true,
                                )
                            }

                            var offset = 0
                            val sliceSize = 4096
                            while (offset < item.pcm.size && !session.cancelled.get()) {
                                waitWhilePaused(session)
                                if (session.cancelled.get()) break
                                val len = minOf(sliceSize, item.pcm.size - offset)
                                val written = track.write(item.pcm, offset, len)
                                if (written <= 0) break
                                offset += written
                            }
                        }
                    }
                }
            } catch (err: Throwable) {
                if (!session.cancelled.get()) {
                    val msg = "Audio error: ${err.message ?: "playback failed"}"
                    updateNotification(msg)
                    PlaybackState.update {
                        it.copy(status = msg, isActive = false, isPaused = false)
                    }
                }
            } finally {
                try {
                    track?.stop()
                    track?.release()
                } catch (_: Throwable) {
                }
                if (session.track === track) {
                    session.track = null
                }
            }
        }

        // Advance to next queued message (if any) outside audioDeviceLock so the new
        // consumer can immediately acquire AudioTrack cleanly.
        if (!session.cancelled.get()) {
            onSessionCompleted(session)
        }
    }

    private fun onSessionCompleted(session: ActiveSession) {
        synchronized(sessionLock) {
            if (activeSession !== session || session.cancelled.get()) {
                return
            }
            val next = pendingQueue.removeFirstOrNull()
            if (next != null) {
                launchSessionLocked(next)
            } else {
                activeSession = null
                finished.set(true)
                abandonAudioFocus()
                updateNotification("Complete · Tap Save or Share")
                PlaybackState.update {
                    it.copy(
                        status = "COMPLETE",
                        isActive = false,
                        isPaused = false,
                        isFinished = true,
                        queuedCount = 0,
                        hasAudio = true,
                    )
                }
            }
        }
    }

    private fun waitWhilePaused(session: ActiveSession) {
        synchronized(pauseLock) {
            while (paused.get() && !session.cancelled.get()) {
                try {
                    pauseLock.wait()
                } catch (_: InterruptedException) {
                    if (session.cancelled.get()) return
                }
            }
        }
    }

    private fun togglePause() {
        if (finished.get()) {
            val req = lastRequest
            if (req != null) {
                handleStartRequest(req, enqueue = false)
            }
            return
        }
        pausedByFocusLoss.set(false)
        setPausedInternal(!paused.get())
    }

    private fun setPausedInternal(nowPaused: Boolean) {
        val session = activeSession ?: return
        paused.set(nowPaused)
        val qSize = synchronized(sessionLock) { pendingQueue.size }
        try {
            if (nowPaused) {
                session.track?.pause()
                updateNotification(formatNotificationStatus("Paused", session.request.title, qSize))
                PlaybackState.update { it.copy(status = "PAUSED", isPaused = true, queuedCount = qSize) }
            } else {
                requestAudioFocus()
                session.track?.play()
                synchronized(pauseLock) { pauseLock.notifyAll() }
                updateNotification(formatNotificationStatus("Playing", session.request.title, qSize))
                PlaybackState.update { it.copy(status = "SPEAKING", isPaused = false, queuedCount = qSize) }
            }
        } catch (_: Throwable) {
        }
    }

    private fun stopAllAndReset() {
        synchronized(sessionLock) {
            pendingQueue.clear()
            activeSession?.cancel(pauseLock)
            activeSession = null
        }
        paused.set(false)
        pausedByFocusLoss.set(false)
        finished.set(false)
        synchronized(pauseLock) { pauseLock.notifyAll() }
        abandonAudioFocus()
        PlaybackState.update {
            it.copy(
                status = "READY",
                isActive = false,
                isPaused = false,
                isFinished = false,
                queuedCount = 0,
            )
        }
    }

    private fun requestAudioFocus() {
        val am = audioManager ?: return
        if (audioFocusRequest == null) {
            val attrs = AudioAttributes.Builder()
                .setUsage(AudioAttributes.USAGE_MEDIA)
                .setContentType(AudioAttributes.CONTENT_TYPE_SPEECH)
                .build()
            audioFocusRequest = AudioFocusRequest.Builder(AudioManager.AUDIOFOCUS_GAIN)
                .setAudioAttributes(attrs)
                .setAcceptsDelayedFocusGain(false)
                .setOnAudioFocusChangeListener(audioFocusListener)
                .build()
        }
        audioFocusRequest?.let { am.requestAudioFocus(it) }
    }

    private fun abandonAudioFocus() {
        val am = audioManager ?: return
        audioFocusRequest?.let { am.abandonAudioFocusRequest(it) }
    }

    private fun formatNotificationStatus(status: String, title: String, queuedCount: Int): String {
        val qSuffix = if (queuedCount > 0) " (+$queuedCount queued)" else ""
        return "$status · $title$qSuffix"
    }

    private fun saveCurrentWav() {
        Thread {
            try {
                val wav = activeWavFile
                val title = lastRequest?.title ?: "LCARS Voice"
                val savedPath = synchronized(wavLock) {
                    if (!wav.exists() || wav.length() <= WavUtil.HEADER_BYTES) {
                        throw IllegalStateException("Audio not ready yet")
                    }
                    WavUtil.saveToMusic(this, wav, title)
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
                val title = lastRequest?.title ?: "LCARS Voice"
                val uri = synchronized(wavLock) {
                    if (!wav.exists() || wav.length() <= WavUtil.HEADER_BYTES) {
                        throw IllegalStateException("Audio not ready yet")
                    }
                    WavUtil.prepareShareUri(this, wav, title)
                }
                val shareIntent = Intent(Intent.ACTION_SEND).apply {
                    type = "audio/wav"
                    putExtra(Intent.EXTRA_STREAM, uri)
                    putExtra(Intent.EXTRA_SUBJECT, title)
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
        val title = activeSession?.request?.title ?: lastRequest?.title ?: "LCARS Voice"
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
            .setSmallIcon(R.drawable.ic_stat_lcars)
            .setColor(0xFFEB943A.toInt())
            .setContentTitle(title)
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
}
