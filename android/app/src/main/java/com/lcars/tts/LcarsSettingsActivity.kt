package com.lcars.tts

import android.app.Activity
import android.content.Intent
import android.graphics.Color
import android.os.Bundle
import android.widget.Button
import android.widget.EditText
import android.widget.LinearLayout
import android.widget.TextView
import androidx.core.content.ContextCompat

/**
 * Launcher and settings activity to preview LCARS speech in the notification shade
 * and open Android's system TTS settings.
 */
class LcarsSettingsActivity : Activity() {
    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)

        val pad = (16 * resources.displayMetrics.density).toInt()
        val layout = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            setBackgroundColor(Color.BLACK)
            setPadding(pad, pad, pad, pad)
        }

        val title = TextView(this).apply {
            text = getString(R.string.app_name)
            textSize = 22f
            setTextColor(Color.parseColor("#EB943A"))
        }
        val input = EditText(this).apply {
            setText(getString(R.string.sample_text))
            setTextColor(Color.parseColor("#FCC19F"))
        }
        val status = TextView(this).apply {
            text = "Ready · Open or Share any PDF, HTML, Markdown, or TXT file to listen via the notification shade."
            setTextColor(Color.parseColor("#BAA4E5"))
        }
        val speakBtn = Button(this).apply {
            text = "Speak in Dropdown Shade"
            setBackgroundColor(Color.parseColor("#EB943A"))
            setTextColor(Color.BLACK)
            setOnClickListener {
                val phrase = input.text.toString().trim()
                if (phrase.isEmpty()) return@setOnClickListener
                val intent = Intent(this@LcarsSettingsActivity, LcarsPlaybackService::class.java).apply {
                    action = LcarsPlaybackService.ACTION_START
                    putExtra(LcarsPlaybackService.EXTRA_TITLE, "LCARS Preview")
                    putExtra(LcarsPlaybackService.EXTRA_TEXT, phrase)
                }
                ContextCompat.startForegroundService(this@LcarsSettingsActivity, intent)
                status.text = "Playing in notification shade — swipe down to Play/Pause, Save, or Share."
            }
        }
        val settingsBtn = Button(this).apply {
            text = "Open Android TTS Settings"
            setBackgroundColor(Color.parseColor("#8899FF"))
            setTextColor(Color.BLACK)
            setOnClickListener {
                startActivity(Intent("com.android.settings.TTS_SETTINGS"))
            }
        }

        layout.addView(title)
        layout.addView(input)
        layout.addView(speakBtn)
        layout.addView(settingsBtn)
        layout.addView(status)
        setContentView(layout)
    }
}
