package com.lcars.tts

import android.content.ContentValues
import android.content.Context
import android.net.Uri
import android.os.Build
import android.os.Environment
import android.provider.MediaStore
import androidx.core.content.FileProvider
import java.io.File
import java.io.FileOutputStream
import java.io.RandomAccessFile
import java.nio.ByteBuffer
import java.nio.ByteOrder

/**
 * RIFF/WAV header builder plus MediaStore Save and FileProvider Share helpers.
 */
object WavUtil {
    const val HEADER_BYTES = 44

    fun buildHeader(pcmBytes: Int, sampleRate: Int): ByteArray {
        val buf = ByteBuffer.allocate(HEADER_BYTES).order(ByteOrder.LITTLE_ENDIAN)
        buf.put("RIFF".toByteArray(Charsets.US_ASCII))
        buf.putInt(pcmBytes + 36)
        buf.put("WAVE".toByteArray(Charsets.US_ASCII))
        buf.put("fmt ".toByteArray(Charsets.US_ASCII))
        buf.putInt(16) // PCM fmt chunk size
        buf.putShort(1) // PCM format
        buf.putShort(1) // Mono
        buf.putInt(sampleRate)
        buf.putInt(sampleRate * 2) // Byte rate
        buf.putShort(2) // Block align
        buf.putShort(16) // Bits per sample
        buf.put("data".toByteArray(Charsets.US_ASCII))
        buf.putInt(pcmBytes)
        return buf.array()
    }

    /** Creates an empty WAV file ready for incremental PCM chunk appends. */
    fun createEmptyWav(file: File, sampleRate: Int) {
        file.parentFile?.mkdirs()
        FileOutputStream(file).use { out ->
            out.write(buildHeader(0, sampleRate))
        }
    }

    /** Appends signed 16-bit LE PCM bytes to `file` and updates its RIFF header sizes. */
    fun appendPcmAndPatchHeader(file: File, pcm: ByteArray, sampleRate: Int) {
        RandomAccessFile(file, "rw").use { raf ->
            raf.seek(raf.length())
            raf.write(pcm)
            val totalPcm = (raf.length() - HEADER_BYTES).coerceAtLeast(0L).toInt()
            raf.seek(0)
            raf.write(buildHeader(totalPcm, sampleRate))
        }
    }

    fun sanitizeFileName(title: String): String {
        val base = title
            .replace(Regex("[^A-Za-z0-9._ -]"), "_")
            .trim()
            .take(48)
            .ifBlank { "lcars_audio" }
        return if (base.endsWith(".wav", ignoreCase = true)) base else "$base.wav"
    }

    /** Saves `sourceWav` into the device's `Music/LCARS` collection and returns the saved label. */
    fun saveToMusic(context: Context, sourceWav: File, title: String): String {
        val fileName = sanitizeFileName(title)
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.Q) {
            val values = ContentValues().apply {
                put(MediaStore.Audio.Media.DISPLAY_NAME, fileName)
                put(MediaStore.Audio.Media.MIME_TYPE, "audio/wav")
                put(MediaStore.Audio.Media.RELATIVE_PATH, "${Environment.DIRECTORY_MUSIC}/LCARS")
                put(MediaStore.Audio.Media.IS_PENDING, 1)
            }
            val resolver = context.contentResolver
            val uri = resolver.insert(MediaStore.Audio.Media.EXTERNAL_CONTENT_URI, values)
                ?: throw IllegalStateException("Failed to create MediaStore entry")
            resolver.openOutputStream(uri)?.use { out ->
                sourceWav.inputStream().use { it.copyTo(out) }
            }
            values.clear()
            values.put(MediaStore.Audio.Media.IS_PENDING, 0)
            resolver.update(uri, values, null, null)
            return "Music/LCARS/$fileName"
        } else {
            @Suppress("DEPRECATION")
            val dir = File(
                Environment.getExternalStoragePublicDirectory(Environment.DIRECTORY_MUSIC),
                "LCARS",
            )
            dir.mkdirs()
            val target = File(dir, fileName)
            sourceWav.copyTo(target, overwrite = true)
            return target.absolutePath
        }
    }

    /** Copies `sourceWav` into the `FileProvider` shared cache directory and returns a content URI. */
    fun prepareShareUri(context: Context, sourceWav: File, title: String): Uri {
        val shareDir = File(context.cacheDir, "shared").apply { mkdirs() }
        val fileName = sanitizeFileName(title)
        val outFile = File(shareDir, fileName)
        sourceWav.copyTo(outFile, overwrite = true)
        return FileProvider.getUriForFile(context, "${context.packageName}.fileprovider", outFile)
    }
}
