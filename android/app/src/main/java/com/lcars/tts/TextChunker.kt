package com.lcars.tts

/**
 * Splits long text into sentence/clause chunks with a short first chunk
 * so playback starts in ~1 second without chopping mid-word.
 */
object TextChunker {
    const val FIRST_CHUNK_MAX_CHARS = 100
    const val NEXT_CHUNK_MAX_CHARS = 240

    fun splitIntoFastChunks(
        text: String,
        firstMaxChars: Int = FIRST_CHUNK_MAX_CHARS,
        nextMaxChars: Int = NEXT_CHUNK_MAX_CHARS,
    ): List<String> {
        val sentences = text
            .split(Regex("(?<=[.!?])\\s+|\\n+"))
            .map { it.trim() }
            .filter { it.isNotEmpty() }
            .flatMap { splitOverlongSentence(it, nextMaxChars) }

        if (sentences.isEmpty()) return emptyList()

        val chunks = mutableListOf<String>()
        val firstParts = splitOverlongSentence(sentences.first(), firstMaxChars)
        chunks.add(firstParts.first())

        val remaining = firstParts.drop(1) + sentences.drop(1)
        val cur = StringBuilder()
        for (part in remaining) {
            if (cur.isNotEmpty() && cur.length + 1 + part.length > nextMaxChars) {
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
