package com.lcars.tts

import android.media.AudioFormat
import android.speech.tts.SynthesisCallback
import android.speech.tts.SynthesisRequest
import android.speech.tts.TextToSpeech
import android.speech.tts.TextToSpeechService
import java.util.concurrent.atomic.AtomicLong

/**
 * Android system-wide Text-to-Speech service backed by the embedded LCARS Piper voice.
 *
 * Uses per-request generation tokens, serialized synthesis, and fast-start chunking so
 * rapid system messages never overlap and long utterances begin speaking in ~1 second.
 */
class LcarsTtsService : TextToSpeechService() {
    private val requestGen = AtomicLong(0)
    private val synthLock = Object()

    override fun onCreate() {
        super.onCreate()
        LcarsEngine.nativeInit()
    }

    override fun onIsLanguageAvailable(lang: String?, country: String?, variant: String?): Int {
        if (!lang.equals("eng", ignoreCase = true) && !lang.equals("en", ignoreCase = true)) {
            return TextToSpeech.LANG_NOT_SUPPORTED
        }
        return if (country.isNullOrEmpty() || country.equals("USA", ignoreCase = true) || country.equals("US", ignoreCase = true)) {
            TextToSpeech.LANG_COUNTRY_AVAILABLE
        } else {
            TextToSpeech.LANG_AVAILABLE
        }
    }

    override fun onGetLanguage(): Array<String> = arrayOf("eng", "USA", "")

    override fun onLoadLanguage(lang: String?, country: String?, variant: String?): Int {
        val status = onIsLanguageAvailable(lang, country, variant)
        if (status >= TextToSpeech.LANG_AVAILABLE) {
            LcarsEngine.nativeInit()
        }
        return status
    }

    override fun onStop() {
        requestGen.incrementAndGet()
    }

    override fun onSynthesizeText(request: SynthesisRequest?, callback: SynthesisCallback?) {
        if (request == null || callback == null) {
            return
        }
        val myGen = requestGen.incrementAndGet()

        synchronized(synthLock) {
            if (requestGen.get() != myGen) {
                return
            }

            val text = request.charSequenceText?.toString()?.trim().orEmpty()
            val sampleRate = LcarsEngine.nativeSampleRate()
            if (callback.start(sampleRate, AudioFormat.ENCODING_PCM_16BIT, 1) != TextToSpeech.SUCCESS) {
                return
            }
            if (text.isEmpty()) {
                callback.done()
                return
            }

            // Map Android's 100-based speech rate onto the 0.85 LCARS baseline speed.
            val ratePct = request.speechRate.coerceIn(25, 300)
            val speed = (ratePct / 100.0f) * 0.85f
            val chunks = TextChunker.splitIntoFastChunks(text)
            val maxChunk = callback.maxBufferSize.coerceAtLeast(1024)

            for (chunk in chunks) {
                if (requestGen.get() != myGen) {
                    return
                }
                val pcm = LcarsEngine.nativeSynthesizePcm16(chunk, speed, 1.2f, true)
                if (requestGen.get() != myGen) {
                    return
                }
                var offset = 0
                while (offset < pcm.size && requestGen.get() == myGen) {
                    val len = minOf(maxChunk, pcm.size - offset)
                    if (callback.audioAvailable(pcm, offset, len) != TextToSpeech.SUCCESS) {
                        return
                    }
                    offset += len
                }
            }

            if (requestGen.get() == myGen) {
                callback.done()
            }
        }
    }
}
