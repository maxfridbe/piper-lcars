package com.lcars.tts

import android.app.Activity
import android.content.Intent
import android.media.AudioAttributes
import android.media.AudioFormat
import android.media.AudioTrack
import android.os.Bundle
import android.widget.Button
import android.widget.EditText
import android.widget.LinearLayout
import android.widget.TextView
import kotlin.concurrent.thread

/**
 * Minimal launcher and settings activity to preview LCARS speech and open Android TTS settings.
 */
class LcarsSettingsActivity : Activity() {
    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)

        val pad = (16 * resources.displayMetrics.density).toInt()
        val layout = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            setPadding(pad, pad, pad, pad)
        }

        val title = TextView(this).apply {
            text = getString(R.string.app_name)
            textSize = 22f
        }
        val input = EditText(this).apply {
            setText(getString(R.string.sample_text))
        }
        val status = TextView(this).apply {
            text = "Ready (embedded 22.05 kHz LCARS Piper voice)"
        }
        val speakBtn = Button(this).apply {
            text = "Speak"
            setOnClickListener {
                val phrase = input.text.toString().trim()
                if (phrase.isEmpty()) return@setOnClickListener
                status.text = "Synthesizing..."
                isEnabled = false
                thread {
                    try {
                        val sr = LcarsEngine.nativeSampleRate()
                        val pcm = LcarsEngine.nativeSynthesizePcm16(phrase, 0.85f, 1.2f, true)
                        playPcm16(pcm, sr)
                        runOnUiThread {
                            status.text = "Done (${pcm.size / 2} samples @ $sr Hz)"
                            isEnabled = true
                        }
                    } catch (err: Throwable) {
                        runOnUiThread {
                            status.text = "Error: ${err.message}"
                            isEnabled = true
                        }
                    }
                }
            }
        }
        val settingsBtn = Button(this).apply {
            text = "Open Android TTS Settings"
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

    private fun playPcm16(pcm: ByteArray, sampleRate: Int) {
        if (pcm.isEmpty()) return
        val track = AudioTrack.Builder()
            .setAudioAttributes(
                AudioAttributes.Builder()
                    .setUsage(AudioAttributes.USAGE_ASSISTANCE_ACCESSIBILITY)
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
            .setBufferSizeInBytes(pcm.size)
            .setTransferMode(AudioTrack.MODE_STATIC)
            .build()
        track.write(pcm, 0, pcm.size)
        track.play()
        val durationMs = (pcm.size.toLong() * 1000L) / (sampleRate.toLong() * 2L)
        Thread.sleep(durationMs + 150L)
        track.release()
    }
}
