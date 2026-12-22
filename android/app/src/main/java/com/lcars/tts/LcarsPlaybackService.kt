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
import java.util.concurrent.ArrayBlockingQueue
import java.util.concurrent.TimeUnit
import java.util.concurrent.atomic.AtomicBoolean

/**
 * Foreground media service providing an Android notification dropdown shade
 * with Play/Pause, Save, Share, and Stop controls plus fast pipelined synthesis
 * so long documents begin speaking within ~1 second.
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

        private const val CHANNEL_ID = "lcars_playback"
        private const val NOTIFICATION_ID = 47634
        private const val DEFAULT_SPEED = 0.85f
        private const val DEFAULT_VOLUME = 1.2f
        private const val FIRST_CHUNK_MAX_CHARS = 100
        private const val NEXT_CHUNK_MAX_CHARS = 240
    }

    private sealed interface QueueItem {
        data class Audio(val index: Int, val total: Int, val pcm: ByteArray) : QueueItem
        data object EndOfStream : QueueItem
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
    private var currentSpeed: Float = DEFAULT_SPEED

    @Volatile
    private var currentVolume: Float = DEFAULT_VOLUME

    @Volatile
    private var currentPreprocess: Boolean = true

    @Volatile
    private var currentTrack: AudioTrack? = null

    @Volatile
    private var synthThread: Thread? = null

    @Volatile
    private var audioThread: Thread? = null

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
                val title = intent.getStringExtra(EXTRA_TITLE)?.takeIf { it.isNotBlank() } ?: "LCARS Voice"
                val text = intent.getStringExtra(EXTRA_TEXT).orEmpty().trim()
                val speed = intent.getFloatExtra(EXTRA_SPEED, DEFAULT_SPEED).coerceIn(0.4f, 1.8f)
                val volume = intent.getFloatExtra(EXTRA_VOLUME, DEFAULT_VOLUME).coerceIn(0.1f, 2.5f)
                val preprocess = intent.getBooleanExtra(EXTRA_PREPROCESS, true)
                if (text.isNotEmpty()) {
                    startPlayback(title, text, speed, volume, preprocess)
                }
            }
            ACTION_TOGGLE_PAUSE -> togglePause()
            ACTION_REPLAY -> {
                if (currentText.isNotEmpty()) {
                    startPlayback(currentTitle, currentText, currentSpeed, currentVolume, currentPreprocess)
                }
            }
            ACTION_SAVE -> saveCurrentWav()
            ACTION_SHARE -> shareCurrentWav()
            ACTION_STOP -> {
                stopPlaybackWorkers()
                PlaybackState.update {
                    it.copy(
                        status = "READY",
                        isActive = false,
                        isPaused = false,
                        isFinished = false,
                    )
                }
                stopForeground(STOP_FOREGROUND_REMOVE)
                stopSelf()
            }
        }
        return START_NOT_STICKY
    }

    override fun onDestroy() {
        stopPlaybackWorkers()
        super.onDestroy()
    }

    private fun startPlayback(
        title: String,
        text: String,
        speed: Float,
        volume: Float,
        preprocess: Boolean,
    ) {
        stopPlaybackWorkers()
        currentTitle = title
        currentText = text
        currentSpeed = speed
        currentVolume = volume
        currentPreprocess = preprocess
        cancelled.set(false)
        paused.set(false)
        finished.set(false)

        val chunks = splitIntoFastChunks(text)
        PlaybackState.update {
            PlaybackState.Snapshot(
                title = title,
                status = "SYNTHESIZING 1/${chunks.size}...",
                isActive = true,
                isPaused = false,
                isFinished = false,
                chunkIndex = 0,
                chunkTotal = chunks.size,
                hasAudio = false,
            )
        }

        val notification = buildNotification("Synthesizing 1/${chunks.size}...")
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
                    if (cancelled.get()) break
                    val pcm = LcarsEngine.nativeSynthesizePcm16(chunk, speed, volume, preprocess)
                    if (cancelled.get()) break
                    if (pcm.isEmpty()) continue
                    val item = QueueItem.Audio(idx + 1, chunks.size, pcm)
                    while (!cancelled.get()) {
                        if (queue.offer(item, 100, TimeUnit.MILLISECONDS)) break
                    }
                }
            } catch (err: Throwable) {
                if (!cancelled.get()) {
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
            name = "lcars-synth"
            start()
        }

        val consumer = Thread {
            runAudioConsumer(title, queue)
        }.apply {
            name = "lcars-audio"
            start()
        }

        synthThread = producer
        audioThread = consumer
    }

    private fun runAudioConsumer(title: String, queue: ArrayBlockingQueue<QueueItem>) {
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
            if (!paused.get()) {
                track.play()
            }

            while (!cancelled.get()) {
                val item = queue.poll(150, TimeUnit.MILLISECONDS) ?: continue
                when (item) {
                    QueueItem.EndOfStream -> break
                    is QueueItem.Audio -> {
                        synchronized(wavLock) {
                            WavUtil.appendPcmAndPatchHeader(activeWavFile, item.pcm, sampleRate)
                        }
                        waitWhilePaused()
                        if (cancelled.get()) break
                        val status = "SPEAKING ${item.index}/${item.total}"
                        updateNotification("$status · $title")
                        PlaybackState.update {
                            it.copy(
                                status = status,
                                chunkIndex = item.index,
                                chunkTotal = item.total,
                                hasAudio = true,
                            )
                        }

                        var offset = 0
                        val sliceSize = 4096
                        while (offset < item.pcm.size && !cancelled.get()) {
                            waitWhilePaused()
                            if (cancelled.get()) break
                            val len = minOf(sliceSize, item.pcm.size - offset)
                            val written = track.write(item.pcm, offset, len)
                            if (written <= 0) break
                            offset += written
                        }
                    }
                }
            }

            if (!cancelled.get()) {
                finished.set(true)
                updateNotification("Complete · Tap Save or Share")
                PlaybackState.update {
                    it.copy(
                        status = "COMPLETE",
                        isActive = false,
                        isPaused = false,
                        isFinished = true,
                        hasAudio = true,
                    )
                }
            }
        } catch (err: Throwable) {
            if (!cancelled.get()) {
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
                startPlayback(currentTitle, currentText, currentSpeed, currentVolume, currentPreprocess)
            }
            return
        }
        val nowPaused = !paused.get()
        paused.set(nowPaused)
        try {
            if (nowPaused) {
                currentTrack?.pause()
                updateNotification("Paused · $currentTitle")
                PlaybackState.update { it.copy(status = "PAUSED", isPaused = true) }
            } else {
                currentTrack?.play()
                synchronized(pauseLock) { pauseLock.notifyAll() }
                updateNotification("Playing · $currentTitle")
                PlaybackState.update { it.copy(status = "SPEAKING", isPaused = false) }
            }
        } catch (_: Throwable) {
        }
    }

    private fun stopPlaybackWorkers() {
        cancelled.set(true)
        paused.set(false)
        synchronized(pauseLock) { pauseLock.notifyAll() }
        try {
            currentTrack?.pause()
            currentTrack?.flush()
            currentTrack?.stop()
        } catch (_: Throwable) {
        }
        synthThread?.interrupt()
        audioThread?.interrupt()
        synthThread = null
        audioThread = null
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
            .setSmallIcon(R.drawable.ic_stat_lcars)
            .setColor(0xFFEB943A.toInt())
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

    /**
     * Splits text into sentence/clause chunks with a short first chunk (<= 100 chars)
     * so audio begins almost immediately even on long PDFs or web articles.
     */
    private fun splitIntoFastChunks(text: String): List<String> {
        val sentences = text
            .split(Regex("(?<=[.!?])\\s+|\\n+"))
            .map { it.trim() }
            .filter { it.isNotEmpty() }
            .flatMap { splitOverlongSentence(it, NEXT_CHUNK_MAX_CHARS) }

        if (sentences.isEmpty()) return emptyList()

        val chunks = mutableListOf<String>()
        // Keep the very first chunk short so time-to-first-audio stays ~1 second.
        val firstParts = splitOverlongSentence(sentences.first(), FIRST_CHUNK_MAX_CHARS)
        chunks.add(firstParts.first())

        val remaining = firstParts.drop(1) + sentences.drop(1)
        val cur = StringBuilder()
        for (part in remaining) {
            if (cur.isNotEmpty() && cur.length + 1 + part.length > NEXT_CHUNK_MAX_CHARS) {
                chunks.add(cur.toString())
                cur.setLength(0)
            }
            if (cur.isNotEmpty()) cur.append(' ')
            cur.append(part)
        }
        if (cur.isNotEmpty()) {
            chunks.add(cur.toString())
        }
        return chunks
    }

    /** Breaks an unusually long sentence at clause punctuation or spaces without chopping words. */
    private fun splitOverlongSentence(sentence: String, limit: Int): List<String> {
        if (sentence.length <= limit) return listOf(sentence)
        val out = mutableListOf<String>()
        var rest = sentence.trim()
        while (rest.length > limit) {
            val window = rest.substring(0, limit)
            val breakAt = listOf(',', ';', ':')
                .map { window.lastIndexOf(it) }
                .maxOrNull()
                ?.takeIf { it >= limit / 3 }
                ?.let { it + 1 }
                ?: window.lastIndexOf(' ').takeIf { it > 0 }
                ?: limit
            out.add(rest.substring(0, breakAt).trim())
            rest = rest.substring(breakAt).trim()
        }
        if (rest.isNotEmpty()) out.add(rest)
        return out
    }
}
