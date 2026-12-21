package com.lcars.tts

/**
 * Thin JNI wrapper around `libpiper_lcars_jni.so` (pure-Rust embedded LCARS Piper engine).
 */
object LcarsEngine {
    init {
        System.loadLibrary("piper_lcars_jni")
    }

    @JvmStatic
    external fun nativeInit(): Boolean

    @JvmStatic
    external fun nativeSampleRate(): Int

    @JvmStatic
    external fun nativeSynthesizePcm16(
        text: String,
        speed: Float,
        volume: Float,
        preprocess: Boolean,
    ): ByteArray
}
