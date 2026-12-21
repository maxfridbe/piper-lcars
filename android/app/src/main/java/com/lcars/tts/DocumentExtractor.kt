package com.lcars.tts

import android.content.Context
import android.net.Uri
import android.provider.OpenableColumns
import com.tom_roush.pdfbox.android.PDFBoxResourceLoader
import com.tom_roush.pdfbox.pdmodel.PDDocument
import com.tom_roush.pdfbox.text.PDFTextStripper
import org.jsoup.Jsoup
import org.jsoup.nodes.Document
import java.io.InputStream
import java.nio.charset.StandardCharsets
import java.util.concurrent.atomic.AtomicBoolean

data class ExtractedDocument(
    val title: String,
    val text: String,
)

/**
 * Extracts and cleans human-readable speech text from PDF, HTML, Markdown, and plain text.
 */
object DocumentExtractor {
    private val pdfInit = AtomicBoolean(false)

    private fun ensurePdfBox(context: Context) {
        if (pdfInit.compareAndSet(false, true)) {
            PDFBoxResourceLoader.init(context.applicationContext)
        }
    }

    fun extractFromUri(context: Context, uri: Uri, explicitMime: String?): ExtractedDocument {
        val displayName = resolveDisplayName(context, uri)
        val mime = (explicitMime ?: context.contentResolver.getType(uri)).orEmpty().lowercase()
        val ext = displayName.substringAfterLast('.', "").lowercase()

        val stream = context.contentResolver.openInputStream(uri)
            ?: throw IllegalStateException("Unable to open document URI")

        val title = displayName.substringBeforeLast('.').ifBlank { "LCARS Document" }
        val text = stream.use { input ->
            when {
                mime == "application/pdf" || ext == "pdf" -> extractPdf(context, input)
                mime == "text/html" || mime == "application/xhtml+xml" || ext == "html" || ext == "htm" ->
                    cleanHtml(readUtf8(input))
                mime == "text/markdown" || mime == "text/x-markdown" || ext == "md" || ext == "markdown" ->
                    cleanMarkdown(readUtf8(input))
                else -> cleanPlainText(readUtf8(input))
            }
        }
        return ExtractedDocument(title = title, text = text)
    }

    fun extractFromRawText(raw: String, explicitMime: String?, subject: String?): ExtractedDocument {
        val mime = explicitMime.orEmpty().lowercase()
        val text = when {
            mime == "text/html" || raw.trimStart().startsWith("<html", ignoreCase = true) ||
                raw.trimStart().startsWith("<!doctype html", ignoreCase = true) -> cleanHtml(raw)
            mime == "text/markdown" || mime == "text/x-markdown" -> cleanMarkdown(raw)
            else -> cleanPlainText(raw)
        }
        return ExtractedDocument(title = subject?.takeIf { it.isNotBlank() } ?: "Shared Text", text = text)
    }

    private fun extractPdf(context: Context, input: InputStream): String {
        ensurePdfBox(context)
        PDDocument.load(input).use { doc ->
            val stripper = PDFTextStripper().apply {
                sortByPosition = true
            }
            val raw = stripper.getText(doc)
            return cleanPdfText(raw)
        }
    }

    private fun cleanPdfText(raw: String): String {
        // Rejoin hyphenated line wraps and collapse mid-sentence newlines while keeping paragraphs.
        val dehyphenated = raw
            .replace("\r\n", "\n")
            .replace(Regex("-\\s*\\n\\s*"), "")
        val paragraphs = dehyphenated.split(Regex("\\n\\s*\\n+"))
        return paragraphs
            .map { it.replace(Regex("\\s+"), " ").trim() }
            .filter { it.isNotEmpty() }
            .joinToString("\n\n")
    }

    fun cleanHtml(html: String): String {
        val doc: Document = Jsoup.parse(html)
        // Strip non-content chrome before extracting readable prose.
        doc.select("script, style, noscript, nav, header, footer, aside, svg, iframe, form, button, menu")
            .remove()

        val root = doc.selectFirst("article")
            ?: doc.selectFirst("main")
            ?: doc.body()
            ?: return ""

        val blocks = root.select("h1, h2, h3, h4, h5, h6, p, li, blockquote")
        val extracted = if (blocks.isNotEmpty()) {
            blocks.mapNotNull { el ->
                val txt = el.text().trim()
                if (txt.isEmpty()) null else ensureSentenceEnd(txt)
            }.joinToString("\n")
        } else {
            root.text()
        }
        return cleanPlainText(extracted)
    }

    fun cleanMarkdown(md: String): String {
        var text = md.replace("\r\n", "\n")
        // Drop YAML frontmatter.
        if (text.startsWith("---\n")) {
            val end = text.indexOf("\n---", startIndex = 4)
            if (end != -1) {
                text = text.substring(end + 4)
            }
        }
        // Replace fenced code blocks with a brief spoken placeholder.
        text = text.replace(Regex("```[\\s\\S]*?```"), "\nCode block.\n")
        // Convert images and links to their visible labels.
        text = text.replace(Regex("!\\[([^\\]]*)\\]\\([^)]*\\)"), "$1")
        text = text.replace(Regex("\\[([^\\]]+)\\]\\([^)]*\\)"), "$1")
        // Strip inline HTML tags if present in Markdown.
        text = text.replace(Regex("<[^>]+>"), " ")
        // Remove table divider rows (`| --- | --- |`).
        text = text.replace(Regex("(?m)^\\s*\\|?[\\s:-]+\\|[\\s|:-]*$"), "")

        val cleanedLines = text.lines().mapNotNull { rawLine ->
            var line = rawLine.trim()
            if (line.isEmpty() || line.matches(Regex("^[-*_]{3,}$"))) {
                return@mapNotNull null
            }
            // Strip heading hashes, blockquote markers, and list bullets.
            line = line.replace(Regex("^#{1,6}\\s+"), "")
            line = line.replace(Regex("^>+\\s*"), "")
            line = line.replace(Regex("^[-*+]\\s+"), "")
            line = line.replace(Regex("^\\d+\\.\\s+"), "")
            // Strip inline formatting markers (`**`, `*`, `_`, `~~`, `` ` ``, `|`).
            line = line.replace(Regex("[*_~`]+"), "")
            line = line.replace('|', ' ')
            line = line.replace(Regex("\\s+"), " ").trim()
            if (line.isEmpty()) null else ensureSentenceEnd(line)
        }
        return cleanPlainText(cleanedLines.joinToString("\n"))
    }

    private fun cleanPlainText(raw: String): String {
        return raw
            .replace("\r\n", "\n")
            .lines()
            .map { it.replace(Regex("\\s+"), " ").trim() }
            .filter { it.isNotEmpty() }
            .joinToString("\n")
    }

    private fun ensureSentenceEnd(line: String): String {
        val last = line.lastOrNull() ?: return line
        return if (last in charArrayOf('.', '!', '?', ':', ';')) line else "$line."
    }

    private fun readUtf8(input: InputStream): String =
        input.readBytes().toString(StandardCharsets.UTF_8)

    private fun resolveDisplayName(context: Context, uri: Uri): String {
        if (uri.scheme == "content") {
            context.contentResolver.query(uri, arrayOf(OpenableColumns.DISPLAY_NAME), null, null, null)
                ?.use { cursor ->
                    if (cursor.moveToFirst()) {
                        val idx = cursor.getColumnIndex(OpenableColumns.DISPLAY_NAME)
                        if (idx >= 0) {
                            cursor.getString(idx)?.takeIf { it.isNotBlank() }?.let { return it }
                        }
                    }
                }
        }
        return uri.lastPathSegment?.substringAfterLast('/') ?: "document.txt"
    }
}
