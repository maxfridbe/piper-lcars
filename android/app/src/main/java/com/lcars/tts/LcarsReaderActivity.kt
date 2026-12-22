package com.lcars.tts

import android.Manifest
import android.app.Activity
import android.content.Intent
import android.content.pm.PackageManager
import android.graphics.Color
import android.graphics.Typeface
import android.graphics.drawable.GradientDrawable
import android.net.Uri
import android.os.Build
import android.os.Bundle
import android.text.InputType
import android.text.TextUtils
import android.util.TypedValue
import android.view.Gravity
import android.view.HapticFeedbackConstants
import android.view.View
import android.view.ViewGroup
import android.widget.Button
import android.widget.EditText
import android.widget.LinearLayout
import android.widget.ScrollView
import android.widget.SeekBar
import android.widget.TextView
import androidx.core.app.ActivityCompat
import androidx.core.content.ContextCompat
import androidx.core.view.ViewCompat
import androidx.core.view.WindowInsetsCompat
import kotlin.concurrent.thread

/**
 * Unified, responsive LCARS vocal console for narrow phones, wide phones, and foldables.
 *
 * Supports direct text typing, editing extracted PDF/HTML/Markdown/TXT intents,
 * live speed/volume tuning, and synced Play/Pause, Save, Share, and Stop controls
 * backed by [LcarsPlaybackService]'s notification dropdown shade.
 */
open class LcarsReaderActivity : Activity() {
    companion object {
        private const val KEY_TITLE = "state_title"
        private const val KEY_TEXT = "state_text"
        private const val KEY_SPEED = "state_speed"
        private const val KEY_VOLUME = "state_volume"
        private const val KEY_PREPROCESS = "state_preprocess"

        // Classic thelcars.com palette
        private val BG_BLACK = Color.parseColor("#000000")
        private val SURFACE_DARK = Color.parseColor("#0D0D14")
        private val INPUT_BG = Color.parseColor("#05050A")
        private val ORANGE = Color.parseColor("#EB943A")
        private val BUTTERSCOTCH = Color.parseColor("#EA9C72")
        private val AFRICAN_VIOLET = Color.parseColor("#BAA4E5")
        private val BLUEY = Color.parseColor("#8899FF")
        private val ALMOND_CREME = Color.parseColor("#FCC19F")
        private val ALMOND = Color.parseColor("#D29B7F")
        private val LILAC = Color.parseColor("#8A72A7")
        private val RED = Color.parseColor("#CF4F4F")
        private val BARLEY = Color.parseColor("#EDB378")
    }

    private lateinit var titleView: TextView
    private lateinit var statusPill: TextView
    private lateinit var textInput: EditText
    private lateinit var speakPauseBtn: Button
    private lateinit var speedLabel: TextView
    private lateinit var volumeLabel: TextView
    private lateinit var preprocessBtn: Button

    private var currentTitle: String = "LCARS VOCAL CONSOLE"
    private var speedValue: Float = 0.85f
    private var volumeValue: Float = 1.20f
    private var preprocessEnabled: Boolean = true
    private var lastStartedText: String = ""
    private var lastSyncedActiveText: String = ""
    private var currentSnapshot: PlaybackState.Snapshot = PlaybackState.current

    private val stateListener: (PlaybackState.Snapshot) -> Unit = { snap ->
        applyPlaybackSnapshot(snap)
    }

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)

        // Warm up the embedded FP16 Piper engine in the background immediately so
        // first synthesis starts in ~1 second.
        thread(name = "lcars-warmup") {
            try {
                LcarsEngine.nativeInit()
            } catch (_: Throwable) {
            }
        }

        if (savedInstanceState != null) {
            currentTitle = savedInstanceState.getString(KEY_TITLE, currentTitle)
            speedValue = savedInstanceState.getFloat(KEY_SPEED, speedValue)
            volumeValue = savedInstanceState.getFloat(KEY_VOLUME, volumeValue)
            preprocessEnabled = savedInstanceState.getBoolean(KEY_PREPROCESS, preprocessEnabled)
        }

        buildResponsiveUi(savedInstanceState?.getString(KEY_TEXT))
        requestNotificationPermissionIfNeeded()

        if (savedInstanceState == null) {
            handleIncomingIntent(intent)
        }
    }

    override fun onStart() {
        super.onStart()
        PlaybackState.addListener(stateListener)
    }

    override fun onStop() {
        PlaybackState.removeListener(stateListener)
        super.onStop()
    }

    override fun onSaveInstanceState(outState: Bundle) {
        super.onSaveInstanceState(outState)
        outState.putString(KEY_TITLE, currentTitle)
        outState.putString(KEY_TEXT, textInput.text.toString())
        outState.putFloat(KEY_SPEED, speedValue)
        outState.putFloat(KEY_VOLUME, volumeValue)
        outState.putBoolean(KEY_PREPROCESS, preprocessEnabled)
    }

    override fun onNewIntent(intent: Intent) {
        super.onNewIntent(intent)
        setIntent(intent)
        handleIncomingIntent(intent)
    }

    private fun dp(value: Int): Int =
        TypedValue.applyDimension(
            TypedValue.COMPLEX_UNIT_DIP,
            value.toFloat(),
            resources.displayMetrics,
        ).toInt()

    private fun roundedBg(fillColor: Int, radiusDp: Int, strokeColor: Int = 0, strokeDp: Int = 0): GradientDrawable {
        return GradientDrawable().apply {
            setColor(fillColor)
            cornerRadius = dp(radiusDp).toFloat()
            if (strokeDp > 0) {
                setStroke(dp(strokeDp), strokeColor)
            }
        }
    }

    private fun buildResponsiveUi(restoredText: String?) {
        val isWide = resources.configuration.screenWidthDp >= 600
        val basePad = dp(14)

        val root = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            setBackgroundColor(BG_BLACK)
            layoutParams = ViewGroup.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT,
                ViewGroup.LayoutParams.MATCH_PARENT,
            )
        }

        // Respect status bar, display cutout (notch/camera), nav bar, and IME keyboard
        // cleanly on Android 15 edge-to-edge, narrow phones, and foldables.
        ViewCompat.setOnApplyWindowInsetsListener(root) { view, insets ->
            val bars = insets.getInsets(
                WindowInsetsCompat.Type.systemBars()
                    or WindowInsetsCompat.Type.displayCutout()
                    or WindowInsetsCompat.Type.ime(),
            )
            view.setPadding(
                bars.left + basePad,
                bars.top + dp(10),
                bars.right + basePad,
                bars.bottom + dp(10),
            )
            insets
        }

        // --- LCARS Header + Segmented Color Bar ---
        root.addView(buildHeader())
        root.addView(buildColorStrip())

        // --- Responsive Body (2-pane on foldables/tablets/landscape, stacked on phones) ---
        val bodyScroll = ScrollView(this).apply {
            isFillViewport = true
            layoutParams = LinearLayout.LayoutParams(
                LinearLayout.LayoutParams.MATCH_PARENT,
                0,
                1f,
            )
        }

        val contentContainer = LinearLayout(this).apply {
            orientation = if (isWide) LinearLayout.HORIZONTAL else LinearLayout.VERTICAL
            setPadding(0, dp(10), 0, dp(4))
        }

        val inputPane = buildInputPane(restoredText, isWide)
        val controlPane = buildControlPane(isWide)

        if (isWide) {
            contentContainer.addView(
                inputPane,
                LinearLayout.LayoutParams(0, LinearLayout.LayoutParams.MATCH_PARENT, 1.15f).apply {
                    marginEnd = dp(12)
                },
            )
            contentContainer.addView(
                controlPane,
                LinearLayout.LayoutParams(0, LinearLayout.LayoutParams.WRAP_CONTENT, 0.95f),
            )
        } else {
            contentContainer.addView(
                inputPane,
                LinearLayout.LayoutParams(
                    LinearLayout.LayoutParams.MATCH_PARENT,
                    LinearLayout.LayoutParams.WRAP_CONTENT,
                ).apply {
                    bottomMargin = dp(10)
                },
            )
            contentContainer.addView(
                controlPane,
                LinearLayout.LayoutParams(
                    LinearLayout.LayoutParams.MATCH_PARENT,
                    LinearLayout.LayoutParams.WRAP_CONTENT,
                ),
            )
        }

        bodyScroll.addView(contentContainer)
        root.addView(bodyScroll)
        setContentView(root)
    }

    private fun buildHeader(): LinearLayout {
        val header = LinearLayout(this).apply {
            orientation = LinearLayout.HORIZONTAL
            gravity = Gravity.CENTER_VERTICAL
            setPadding(0, 0, 0, dp(6))
        }

        titleView = TextView(this).apply {
            text = currentTitle.uppercase()
            setTextColor(ORANGE)
            setTextSize(TypedValue.COMPLEX_UNIT_SP, 20f)
            typeface = Typeface.create("sans-serif-condensed", Typeface.BOLD)
            maxLines = 1
            ellipsize = TextUtils.TruncateAt.END
            layoutParams = LinearLayout.LayoutParams(0, LinearLayout.LayoutParams.WRAP_CONTENT, 1f).apply {
                marginEnd = dp(8)
            }
        }

        statusPill = TextView(this).apply {
            text = "READY"
            setTextColor(BG_BLACK)
            setTextSize(TypedValue.COMPLEX_UNIT_SP, 11f)
            typeface = Typeface.create("sans-serif-condensed", Typeface.BOLD)
            background = roundedBg(BLUEY, 99)
            setPadding(dp(10), dp(4), dp(10), dp(4))
            maxLines = 1
        }

        header.addView(titleView)
        header.addView(statusPill)
        return header
    }

    private fun buildColorStrip(): LinearLayout {
        val strip = LinearLayout(this).apply {
            orientation = LinearLayout.HORIZONTAL
            layoutParams = LinearLayout.LayoutParams(
                LinearLayout.LayoutParams.MATCH_PARENT,
                dp(10),
            )
        }
        val segments = listOf(
            AFRICAN_VIOLET to 1.2f,
            ORANGE to 2.5f,
            BUTTERSCOTCH to 1.4f,
            BLUEY to 1.0f,
            RED to 0.6f,
        )
        for ((idx, pair) in segments.withIndex()) {
            val (color, weight) = pair
            val seg = View(this).apply {
                background = GradientDrawable().apply {
                    setColor(color)
                    val r = dp(5).toFloat()
                    cornerRadii = when (idx) {
                        0 -> floatArrayOf(r, r, 0f, 0f, 0f, 0f, r, r)
                        segments.lastIndex -> floatArrayOf(0f, 0f, r, r, r, r, 0f, 0f)
                        else -> floatArrayOf(0f, 0f, 0f, 0f, 0f, 0f, 0f, 0f)
                    }
                }
                layoutParams = LinearLayout.LayoutParams(0, LinearLayout.LayoutParams.MATCH_PARENT, weight).apply {
                    if (idx < segments.lastIndex) marginEnd = dp(4)
                }
            }
            strip.addView(seg)
        }
        return strip
    }

    private fun buildInputPane(restoredText: String?, isWide: Boolean): LinearLayout {
        val card = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            background = roundedBg(SURFACE_DARK, 16, LILAC, 1)
            setPadding(dp(12), dp(10), dp(12), dp(12))
        }

        val topRow = LinearLayout(this).apply {
            orientation = LinearLayout.HORIZONTAL
            gravity = Gravity.CENTER_VERTICAL
            setPadding(0, 0, 0, dp(8))
        }

        val label = TextView(this).apply {
            text = "TEXT BUFFER"
            setTextColor(BUTTERSCOTCH)
            setTextSize(TypedValue.COMPLEX_UNIT_SP, 12f)
            typeface = Typeface.create("sans-serif-condensed", Typeface.BOLD)
            layoutParams = LinearLayout.LayoutParams(0, LinearLayout.LayoutParams.WRAP_CONTENT, 1f)
        }

        val sampleBtn = makeSmallPill("SAMPLE", BARLEY) {
            currentTitle = "LCARS SAMPLE"
            titleView.text = currentTitle
            textInput.setText(getString(R.string.sample_text))
        }
        val clearBtn = makeSmallPill("CLEAR", ALMOND) {
            textInput.setText("")
            textInput.requestFocus()
        }

        topRow.addView(label)
        topRow.addView(sampleBtn)
        topRow.addView(clearBtn)

        textInput = EditText(this).apply {
            setText(restoredText ?: getString(R.string.sample_text))
            hint = "Type, paste, or share a PDF, HTML, Markdown, or TXT document..."
            setHintTextColor(LILAC)
            setTextColor(ALMOND_CREME)
            setTextSize(TypedValue.COMPLEX_UNIT_SP, 15f)
            background = roundedBg(INPUT_BG, 12, LILAC, 1)
            setPadding(dp(12), dp(10), dp(12), dp(10))
            gravity = Gravity.TOP or Gravity.START
            inputType = InputType.TYPE_CLASS_TEXT or InputType.TYPE_TEXT_FLAG_MULTI_LINE or InputType.TYPE_TEXT_FLAG_CAP_SENTENCES
            minLines = if (isWide) 8 else 5
            maxLines = if (isWide) 18 else 9
            isVerticalScrollBarEnabled = true
            layoutParams = LinearLayout.LayoutParams(
                LinearLayout.LayoutParams.MATCH_PARENT,
                if (isWide) 0 else LinearLayout.LayoutParams.WRAP_CONTENT,
                if (isWide) 1f else 0f,
            )
        }

        card.addView(topRow)
        card.addView(textInput)
        return card
    }

    private fun buildControlPane(isWide: Boolean): LinearLayout {
        val pane = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
        }

        // Unified primary transport pill:
        // Idle/Stopped/Finished -> "SPEAK" (tap to start from beginning -> becomes "PAUSE")
        // Playing/Synthesizing  -> "PAUSE" (tap to pause; long-press to stop & reset to "SPEAK")
        // Paused                -> "RESUME" (tap to resume; long-press to stop & reset to "SPEAK")
        speakPauseBtn = makePillButton("SPEAK", ORANGE, heightDp = 52, textSp = 15f) {
            onSpeakPauseTapped()
        }.apply {
            isLongClickable = true
            setOnLongClickListener { view ->
                onSpeakPauseLongPressed(view)
            }
            layoutParams = LinearLayout.LayoutParams(
                LinearLayout.LayoutParams.MATCH_PARENT,
                dp(52),
            ).apply {
                bottomMargin = dp(4)
            }
        }
        pane.addView(speakPauseBtn)

        val transportHint = TextView(this).apply {
            text = "TAP: SPEAK / PAUSE  ·  HOLD: STOP & RESET TO START"
            setTextColor(ALMOND)
            setTextSize(TypedValue.COMPLEX_UNIT_SP, 10.5f)
            typeface = Typeface.create("sans-serif-condensed", Typeface.BOLD)
            gravity = Gravity.CENTER_HORIZONTAL
            layoutParams = LinearLayout.LayoutParams(
                LinearLayout.LayoutParams.MATCH_PARENT,
                LinearLayout.LayoutParams.WRAP_CONTENT,
            ).apply {
                bottomMargin = dp(10)
            }
        }
        pane.addView(transportHint)

        // Balanced 2-button export row: Save WAV | Share WAV
        val exportRow = LinearLayout(this).apply {
            orientation = LinearLayout.HORIZONTAL
            layoutParams = LinearLayout.LayoutParams(
                LinearLayout.LayoutParams.MATCH_PARENT,
                LinearLayout.LayoutParams.WRAP_CONTENT,
            ).apply { bottomMargin = dp(10) }
        }
        val saveBtn = makePillButton("SAVE WAV", BLUEY) {
            sendServiceAction(LcarsPlaybackService.ACTION_SAVE)
        }
        val shareBtn = makePillButton("SHARE WAV", AFRICAN_VIOLET) {
            sendServiceAction(LcarsPlaybackService.ACTION_SHARE)
        }
        exportRow.addView(saveBtn, equalWeightParams(endMarginDp = 8))
        exportRow.addView(shareBtn, equalWeightParams())
        pane.addView(exportRow)

        // Parameters card (Speed, Volume, Clean-text toggle, System TTS Settings)
        val paramCard = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            background = roundedBg(SURFACE_DARK, 16, LILAC, 1)
            setPadding(dp(12), dp(10), dp(12), dp(12))
        }

        // Speed slider: 0.50x .. 1.40x (progress 0..18, step 0.05)
        speedLabel = TextView(this).apply {
            setTextColor(ALMOND_CREME)
            setTextSize(TypedValue.COMPLEX_UNIT_SP, 12f)
            typeface = Typeface.create("sans-serif-condensed", Typeface.BOLD)
            text = "SPEED: %.2fx".format(speedValue)
        }
        val speedSeek = SeekBar(this).apply {
            max = 18
            progress = ((speedValue - 0.50f) / 0.05f).toInt().coerceIn(0, 18)
            setOnSeekBarChangeListener(object : SeekBar.OnSeekBarChangeListener {
                override fun onProgressChanged(sb: SeekBar?, p: Int, fromUser: Boolean) {
                    speedValue = 0.50f + p * 0.05f
                    speedLabel.text = "SPEED: %.2fx".format(speedValue)
                }
                override fun onStartTrackingTouch(sb: SeekBar?) = Unit
                override fun onStopTrackingTouch(sb: SeekBar?) = Unit
            })
        }

        // Volume slider: 0.40x .. 2.00x (progress 0..16, step 0.10)
        volumeLabel = TextView(this).apply {
            setTextColor(ALMOND_CREME)
            setTextSize(TypedValue.COMPLEX_UNIT_SP, 12f)
            typeface = Typeface.create("sans-serif-condensed", Typeface.BOLD)
            text = "VOLUME: %.2fx".format(volumeValue)
            setPadding(0, dp(6), 0, 0)
        }
        val volumeSeek = SeekBar(this).apply {
            max = 16
            progress = ((volumeValue - 0.40f) / 0.10f).toInt().coerceIn(0, 16)
            setOnSeekBarChangeListener(object : SeekBar.OnSeekBarChangeListener {
                override fun onProgressChanged(sb: SeekBar?, p: Int, fromUser: Boolean) {
                    volumeValue = 0.40f + p * 0.10f
                    volumeLabel.text = "VOLUME: %.2fx".format(volumeValue)
                }
                override fun onStartTrackingTouch(sb: SeekBar?) = Unit
                override fun onStopTrackingTouch(sb: SeekBar?) = Unit
            })
        }

        val utilRow = LinearLayout(this).apply {
            orientation = LinearLayout.HORIZONTAL
            setPadding(0, dp(10), 0, 0)
        }
        preprocessBtn = makePillButton(
            if (preprocessEnabled) "EXPAND+CLEAN: ON" else "EXPAND+CLEAN: OFF",
            if (preprocessEnabled) BARLEY else LILAC,
            heightDp = 42,
            textSp = 12f,
        ) {
            preprocessEnabled = !preprocessEnabled
            preprocessBtn.text = if (preprocessEnabled) "EXPAND+CLEAN: ON" else "EXPAND+CLEAN: OFF"
            preprocessBtn.background = roundedBg(if (preprocessEnabled) BARLEY else LILAC, 99)
        }
        val ttsSettingsBtn = makePillButton(
            "ANDROID TTS",
            ALMOND,
            heightDp = 42,
            textSp = 12f,
        ) {
            startActivity(Intent("com.android.settings.TTS_SETTINGS"))
        }
        utilRow.addView(preprocessBtn, equalWeightParams(endMarginDp = 8, heightDp = 42))
        utilRow.addView(ttsSettingsBtn, equalWeightParams(heightDp = 42))

        paramCard.addView(speedLabel)
        paramCard.addView(speedSeek)
        paramCard.addView(volumeLabel)
        paramCard.addView(volumeSeek)
        paramCard.addView(utilRow)

        val hint = TextView(this).apply {
            text = if (isWide) {
                "Swipe down notification shade for background Play/Pause, Save, and Share."
            } else {
                "Shade controls stay active in the background for Play/Pause, Save, and Share."
            }
            setTextColor(ALMOND)
            setTextSize(TypedValue.COMPLEX_UNIT_SP, 12f)
            setPadding(dp(4), dp(8), dp(4), 0)
        }

        pane.addView(paramCard)
        pane.addView(hint)
        return pane
    }

    private fun equalWeightParams(endMarginDp: Int = 0, heightDp: Int = 46): LinearLayout.LayoutParams {
        return LinearLayout.LayoutParams(0, dp(heightDp), 1f).apply {
            if (endMarginDp > 0) marginEnd = dp(endMarginDp)
        }
    }

    private fun makePillButton(
        label: String,
        bgColor: Int,
        heightDp: Int = 46,
        textSp: Float = 13.5f,
        onClick: () -> Unit,
    ): Button {
        return Button(this).apply {
            text = label
            setTextColor(BG_BLACK)
            setTextSize(TypedValue.COMPLEX_UNIT_SP, textSp)
            typeface = Typeface.create("sans-serif-condensed", Typeface.BOLD)
            isAllCaps = true
            maxLines = 1
            ellipsize = TextUtils.TruncateAt.END
            background = roundedBg(bgColor, 99)
            minHeight = dp(heightDp)
            minimumHeight = dp(heightDp)
            setPadding(dp(12), 0, dp(12), 0)
            setOnClickListener { onClick() }
        }
    }

    private fun makeSmallPill(label: String, bgColor: Int, onClick: () -> Unit): Button {
        return Button(this).apply {
            text = label
            setTextColor(BG_BLACK)
            setTextSize(TypedValue.COMPLEX_UNIT_SP, 11f)
            typeface = Typeface.create("sans-serif-condensed", Typeface.BOLD)
            isAllCaps = true
            maxLines = 1
            background = roundedBg(bgColor, 99)
            minWidth = 0
            minimumWidth = 0
            minHeight = dp(30)
            minimumHeight = dp(30)
            setPadding(dp(12), dp(2), dp(12), dp(2))
            layoutParams = LinearLayout.LayoutParams(
                LinearLayout.LayoutParams.WRAP_CONTENT,
                dp(30),
            ).apply { marginStart = dp(6) }
            setOnClickListener { onClick() }
        }
    }

    private fun onSpeakPauseTapped() {
        val snap = currentSnapshot
        val phrase = textInput.text.toString().trim()

        if (snap.isActive) {
            if (snap.isPaused && phrase.isNotEmpty() && lastStartedText.isNotEmpty() && phrase != lastStartedText) {
                // User edited the text while paused: start speaking the updated text from the beginning.
                startFromBeginning(phrase)
            } else {
                // Active (playing/synthesizing) -> pause; paused -> resume.
                sendServiceAction(LcarsPlaybackService.ACTION_TOGGLE_PAUSE)
            }
            return
        }

        if (phrase.isNotEmpty()) {
            startFromBeginning(phrase)
        }
    }

    private fun onSpeakPauseLongPressed(view: View): Boolean {
        val snap = currentSnapshot
        if (!snap.isActive && !snap.isPaused) {
            return false
        }
        view.performHapticFeedback(HapticFeedbackConstants.LONG_PRESS)
        lastStartedText = ""
        lastSyncedActiveText = ""
        currentSnapshot = currentSnapshot.copy(
            status = "READY",
            isActive = false,
            isPaused = false,
            isFinished = false,
        )
        speakPauseBtn.text = "SPEAK"
        speakPauseBtn.background = roundedBg(ORANGE, 99)
        statusPill.text = "READY"
        statusPill.background = roundedBg(BLUEY, 99)
        sendServiceAction(LcarsPlaybackService.ACTION_STOP)
        return true
    }

    private fun startFromBeginning(phrase: String) {
        lastStartedText = phrase
        currentSnapshot = currentSnapshot.copy(
            status = "STARTING...",
            isActive = true,
            isPaused = false,
            isFinished = false,
        )
        speakPauseBtn.text = "PAUSE"
        speakPauseBtn.background = roundedBg(BUTTERSCOTCH, 99)
        statusPill.text = "STARTING..."
        statusPill.background = roundedBg(ORANGE, 99)
        val title = currentTitle.ifBlank { "LCARS Voice" }
        startPlaybackService(title, phrase)
    }

    private fun applyPlaybackSnapshot(snap: PlaybackState.Snapshot) {
        currentSnapshot = snap
        statusPill.text = if (snap.queuedCount > 0) {
            "${snap.status} (+${snap.queuedCount})"
        } else {
            snap.status
        }
        val pillColor = when {
            snap.status.startsWith("ERROR", ignoreCase = true) -> RED
            snap.isPaused -> BARLEY
            snap.isActive -> ORANGE
            snap.isFinished -> AFRICAN_VIOLET
            else -> BLUEY
        }
        statusPill.background = roundedBg(pillColor, 99)

        // When the service advances to the next queued message, sync the title and text buffer.
        if (snap.isActive && snap.activeText.isNotBlank() && snap.activeText != lastSyncedActiveText) {
            lastSyncedActiveText = snap.activeText
            lastStartedText = snap.activeText
            currentTitle = snap.title
            titleView.text = snap.title.uppercase()
            if (textInput.text.toString() != snap.activeText) {
                textInput.setText(snap.activeText)
            }
        }

        when {
            snap.isActive && snap.isPaused -> {
                speakPauseBtn.text = "RESUME"
                speakPauseBtn.background = roundedBg(BARLEY, 99)
            }
            snap.isActive -> {
                speakPauseBtn.text = "PAUSE"
                speakPauseBtn.background = roundedBg(BUTTERSCOTCH, 99)
            }
            else -> {
                speakPauseBtn.text = "SPEAK"
                speakPauseBtn.background = roundedBg(ORANGE, 99)
            }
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
            return
        }

        if (!PlaybackState.current.isActive) {
            statusPill.text = "EXTRACTING..."
            statusPill.background = roundedBg(BARLEY, 99)
        }

        thread(name = "lcars-extract") {
            try {
                val doc = if (uri != null) {
                    DocumentExtractor.extractFromUri(this, uri, mime)
                } else {
                    DocumentExtractor.extractFromRawText(extraText.orEmpty(), mime, extraSubject)
                }

                if (doc.text.isBlank()) {
                    runOnUiThread {
                        statusPill.text = "EMPTY DOC"
                        statusPill.background = roundedBg(RED, 99)
                    }
                    return@thread
                }

                runOnUiThread {
                    if (PlaybackState.current.isActive) {
                        // Queue behind the currently playing message without interrupting or clobbering it.
                        startPlaybackService(doc.title, doc.text, enqueue = true)
                    } else {
                        currentTitle = doc.title
                        titleView.text = currentTitle.uppercase()
                        textInput.setText(doc.text)
                        lastSyncedActiveText = doc.text
                        startFromBeginning(doc.text)
                    }
                }
            } catch (err: Throwable) {
                runOnUiThread {
                    statusPill.text = "READ ERROR"
                    statusPill.background = roundedBg(RED, 99)
                    textInput.setText("Failed to read document: ${err.message}")
                }
            }
        }
    }

    private fun startPlaybackService(title: String, text: String, enqueue: Boolean = false) {
        val startIntent = Intent(this, LcarsPlaybackService::class.java).apply {
            action = LcarsPlaybackService.ACTION_START
            putExtra(LcarsPlaybackService.EXTRA_TITLE, title)
            putExtra(LcarsPlaybackService.EXTRA_TEXT, text)
            putExtra(LcarsPlaybackService.EXTRA_SPEED, speedValue)
            putExtra(LcarsPlaybackService.EXTRA_VOLUME, volumeValue)
            putExtra(LcarsPlaybackService.EXTRA_PREPROCESS, preprocessEnabled)
            putExtra(LcarsPlaybackService.EXTRA_ENQUEUE, enqueue)
        }
        ContextCompat.startForegroundService(this, startIntent)
    }

    private fun sendServiceAction(action: String) {
        val intent = Intent(this, LcarsPlaybackService::class.java).setAction(action)
        startService(intent)
    }
}
