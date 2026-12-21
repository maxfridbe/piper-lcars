package com.lcars.tts

import android.Manifest
import android.app.Activity
import android.content.Intent
import android.content.pm.PackageManager
import android.graphics.Color
import android.net.Uri
import android.os.Build
import android.os.Bundle
import android.widget.Button
import android.widget.LinearLayout
import android.widget.ScrollView
import android.widget.TextView
import androidx.core.app.ActivityCompat
import androidx.core.content.ContextCompat
import kotlin.concurrent.thread

/**
 * Receives `ACTION_VIEW` and `ACTION_SEND` intents for PDF, HTML, Markdown, and plain text,
 * extracts clean speech text, and launches [LcarsPlaybackService] with shade controls.
 */
class LcarsReaderActivity : Activity() {
    private lateinit var titleView: TextView
    private lateinit var statusView: TextView
    private lateinit var previewView: TextView

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        buildUi()
        requestNotificationPermissionIfNeeded()
        handleIncomingIntent(intent)
    }

    override fun onNewIntent(intent: Intent) {
        super.onNewIntent(intent)
        setIntent(intent)
        handleIncomingIntent(intent)
    }

    private fun buildUi() {
        val pad = (16 * resources.displayMetrics.density).toInt()
        val root = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            setBackgroundColor(Color.BLACK)
            setPadding(pad, pad, pad, pad)
        }

        titleView = TextView(this).apply {
            text = "LCARS DOCUMENT READER"
            textSize = 20f
            setTextColor(Color.parseColor("#EB943A"))
        }
        statusView = TextView(this).apply {
            text = "Extracting text..."
            textSize = 14f
            setTextColor(Color.parseColor("#BAA4E5"))
        }

        val controls = LinearLayout(this).apply {
            orientation = LinearLayout.HORIZONTAL
            setPadding(0, pad / 2, 0, pad / 2)
        }
        controls.addView(makeActionButton("Play / Pause", "#EB943A") {
            sendServiceAction(LcarsPlaybackService.ACTION_TOGGLE_PAUSE)
        })
        controls.addView(makeActionButton("Save WAV", "#8899FF") {
            sendServiceAction(LcarsPlaybackService.ACTION_SAVE)
        })
        controls.addView(makeActionButton("Share", "#BAA4E5") {
            sendServiceAction(LcarsPlaybackService.ACTION_SHARE)
        })
        controls.addView(makeActionButton("Stop", "#CF4F4F") {
            sendServiceAction(LcarsPlaybackService.ACTION_STOP)
            finish()
        })

        previewView = TextView(this).apply {
            textSize = 15f
            setTextColor(Color.parseColor("#FCC19F"))
            setPadding(0, pad / 2, 0, 0)
        }
        val scroll = ScrollView(this).apply {
            addView(previewView)
            layoutParams = LinearLayout.LayoutParams(
                LinearLayout.LayoutParams.MATCH_PARENT,
                0,
                1f,
            )
        }

        root.addView(titleView)
        root.addView(statusView)
        root.addView(controls)
        root.addView(scroll)
        setContentView(root)
    }

    private fun makeActionButton(label: String, bgHex: String, onClick: () -> Unit): Button {
        return Button(this).apply {
            text = label
            setBackgroundColor(Color.parseColor(bgHex))
            setTextColor(Color.BLACK)
            layoutParams = LinearLayout.LayoutParams(
                0,
                LinearLayout.LayoutParams.WRAP_CONTENT,
                1f,
            ).apply {
                setMargins(4, 0, 4, 0)
            }
            setOnClickListener { onClick() }
        }
    }

    private fun requestNotificationPermissionIfNeeded() {
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.TIRAMISU) {
            val granted = ContextCompat.checkSelfPermission(
                this,
                Manifest.permission.POST_NOTIFICATIONS,
            ) == PackageManager.PERMISSION_GRANTED
            if (!granted) {
                ActivityCompat.requestPermissions(
                    this,
                    arrayOf(Manifest.permission.POST_NOTIFICATIONS),
                    1001,
                )
            }
        }
    }

    private fun handleIncomingIntent(incoming: Intent?) {
        if (incoming == null) return
        val action = incoming.action
        val mime = incoming.type

        val uri: Uri? = when (action) {
            Intent.ACTION_VIEW -> incoming.data
            Intent.ACTION_SEND -> {
                if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.TIRAMISU) {
                    incoming.getParcelableExtra(Intent.EXTRA_STREAM, Uri::class.java)
                } else {
                    @Suppress("DEPRECATION")
                    incoming.getParcelableExtra(Intent.EXTRA_STREAM)
                }
            }
            else -> null
        }
        val extraText = incoming.getStringExtra(Intent.EXTRA_TEXT)
        val extraSubject = incoming.getStringExtra(Intent.EXTRA_SUBJECT)

        if (uri == null && extraText.isNullOrBlank()) {
            statusView.text = "Playback active in notification shade."
            return
        }

        statusView.text = "Extracting document text..."
        thread {
            try {
                val doc = if (uri != null) {
                    DocumentExtractor.extractFromUri(this, uri, mime)
                } else {
                    DocumentExtractor.extractFromRawText(extraText.orEmpty(), mime, extraSubject)
                }

                if (doc.text.isBlank()) {
                    runOnUiThread {
                        statusView.text = "No readable text found in document."
                    }
                    return@thread
                }

                val startIntent = Intent(this, LcarsPlaybackService::class.java).apply {
                    this.action = LcarsPlaybackService.ACTION_START
                    putExtra(LcarsPlaybackService.EXTRA_TITLE, doc.title)
                    putExtra(LcarsPlaybackService.EXTRA_TEXT, doc.text)
                }
                ContextCompat.startForegroundService(this, startIntent)

                runOnUiThread {
                    titleView.text = doc.title
                    statusView.text = "Playing in notification shade (${doc.text.length} chars) — swipe down to Play/Pause, Save, or Share."
                    previewView.text = doc.text.take(4000)
                }
            } catch (err: Throwable) {
                runOnUiThread {
                    statusView.text = "Failed to read document: ${err.message}"
                }
            }
        }
    }

    private fun sendServiceAction(action: String) {
        val intent = Intent(this, LcarsPlaybackService::class.java).setAction(action)
        startService(intent)
    }
}
