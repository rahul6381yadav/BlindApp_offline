package com.rahul.yolov8tflite

import android.content.Context
import android.util.Log
import org.json.JSONObject
import java.util.regex.Pattern

/**
 * Offline GPT-2 Byte-Pair Encoding (BPE) tokenizer.
 *
 * Loads two small asset files (bundled with the APK, no network needed):
 *   assets/gpt2_vocab.json   — token string → token ID   (~1 MB)
 *   assets/gpt2_merges.txt   — BPE merge rules           (~500 KB)
 *
 * Algorithm mirrors the reference Python HuggingFace tokenizer exactly so
 * that token IDs match the ONNX DistilGPT2 model's embedding table.
 */
class Gpt2Tokenizer(private val context: Context) {

    // token-string → id
    private val encoder  = HashMap<String, Int>(60_000)
    // id → token-string
    private val decoder  = HashMap<Int, String>(60_000)
    // BPE merge pair → rank (lower = higher priority)
    private val bpeRanks = HashMap<Long, Int>(50_000)
    // Cache of already-computed BPE for a word
    private val cache    = HashMap<String, String>(4_000)

    // GPT-2 byte → unicode-char mapping (256 entries)
    private lateinit var byteToUnicode: IntArray   // index = byte value, value = codepoint
    // unicode-char → byte (reverse)
    private lateinit var unicodeToByte: HashMap<Int, Int>

    var isReady = false
        private set

    // ── GPT-2 pre-tokenization regex (covers contractions + words + numbers + punctuation)
    // Simplified Java-compatible version of GPT-2's Python `pat`
    private val tokenPattern: Pattern = Pattern.compile(
        "'s|'t|'re|'ve|'m|'ll|'d" +
        "| ?[\\p{L}]+" +
        "| ?[\\p{N}]+" +
        "| ?[^\\s\\p{L}\\p{N}]+" +
        "|\\s+(?!\\S)|\\s+"
    )

    // ─────────────────────────────────────────────────────────────────────────
    // Initialisation (call once on a background thread)
    // ─────────────────────────────────────────────────────────────────────────
    fun initialize() {
        try {
            buildByteUnicodeTable()
            loadVocab()
            loadMerges()
            isReady = true
            Log.i(TAG, "GPT-2 tokenizer ready: ${encoder.size} tokens, ${bpeRanks.size} merge rules")
        } catch (e: Exception) {
            Log.e(TAG, "Tokenizer init failed: ${e.message}", e)
            isReady = false
        }
    }

    // ─────────────────────────────────────────────────────────────────────────
    // Public API
    // ─────────────────────────────────────────────────────────────────────────

    /** Encode plain text to a list of GPT-2 token IDs. */
    fun encode(text: String): List<Int> {
        if (!isReady) return emptyList()
        val ids = mutableListOf<Int>()
        val m = tokenPattern.matcher(text)
        while (m.find()) {
            val piece = m.group()
            // Convert UTF-8 bytes → GPT-2 unicode characters
            val byteStr = piece.toByteArray(Charsets.UTF_8)
                .joinToString("") { b ->
                    val cp = byteToUnicode[b.toInt() and 0xFF]
                    cp.toChar().toString()
                }
            // Apply BPE then look up each sub-token in vocab
            val bpeResult = bpe(byteStr)
            for (subToken in bpeResult.split(" ")) {
                val id = encoder[subToken]
                if (id != null) ids.add(id)
            }
        }
        return ids
    }

    /** Decode a list of token IDs back to a plain-text string. */
    fun decode(ids: List<Int>): String {
        if (!isReady) return ""
        val unicodeChars = ids.mapNotNull { decoder[it] }.joinToString("")
        // Reverse unicode → bytes
        val bytes = ByteArray(unicodeChars.length)
        var valid = true
        for ((i, ch) in unicodeChars.withIndex()) {
            val b = unicodeToByte[ch.code]
            if (b == null) { valid = false; break }
            bytes[i] = b.toByte()
        }
        return if (valid) bytes.toString(Charsets.UTF_8) else unicodeChars
    }

    // ─────────────────────────────────────────────────────────────────────────
    // Byte ↔ unicode table (exact GPT-2 spec)
    // ─────────────────────────────────────────────────────────────────────────
    private fun buildByteUnicodeTable() {
        // Python ref:
        //   bs = list(range(ord('!'), ord('~')+1)) +
        //        list(range(ord('¡'), ord('¬')+1)) +
        //        list(range(ord('®'), ord('ÿ')+1))
        //   cs = bs[:]
        //   n = 0
        //   for b in range(2**8):
        //       if b not in bs: bs.append(b); cs.append(2**8 + n); n += 1
        val bs = mutableListOf<Int>()
        bs.addAll(0x21..0x7E)    // ! to ~
        bs.addAll(0xA1..0xAC)    // ¡ to ¬
        bs.addAll(0xAE..0xFF)    // ® to ÿ

        val cs = bs.toMutableList()
        var n = 0
        for (b in 0..255) {
            if (!bs.contains(b)) {
                bs.add(b)
                cs.add(256 + n)
                n++
            }
        }

        byteToUnicode = IntArray(256)
        unicodeToByte = HashMap(256)
        for (i in bs.indices) {
            byteToUnicode[bs[i]] = cs[i]
            unicodeToByte[cs[i]] = bs[i]
        }
    }

    // ─────────────────────────────────────────────────────────────────────────
    // Vocabulary loading
    // ─────────────────────────────────────────────────────────────────────────
    private fun loadVocab() {
        val json = context.assets.open("gpt2_vocab.json").bufferedReader().readText()
        val obj = JSONObject(json)
        val keys = obj.keys()
        while (keys.hasNext()) {
            val k = keys.next()
            val v = obj.getInt(k)
            encoder[k] = v
            decoder[v] = k
        }
    }

    // ─────────────────────────────────────────────────────────────────────────
    // Merge-rule loading
    // Pack the (first, second) pair into a single Long key for O(1) lookup.
    // ─────────────────────────────────────────────────────────────────────────
    private fun loadMerges() {
        context.assets.open("gpt2_merges.txt").bufferedReader().useLines { lines ->
            var rank = 0
            for (line in lines) {
                if (line.startsWith("#")) continue   // header comment
                val sp = line.indexOf(' ')
                if (sp < 0) continue
                val a = line.substring(0, sp)
                val b = line.substring(sp + 1)
                bpeRanks[packPair(a, b)] = rank++
            }
        }
    }

    // ─────────────────────────────────────────────────────────────────────────
    // BPE algorithm
    // ─────────────────────────────────────────────────────────────────────────

    /**
     * Applies BPE merges to a single word (already converted to GPT-2 unicode).
     * Returns a space-separated string of sub-tokens.
     */
    private fun bpe(token: String): String {
        cache[token]?.let { return it }
        if (token.length <= 1) {
            cache[token] = token; return token
        }

        // Start: each character is its own symbol
        val word = ArrayList<String>(token.length)
        for (ch in token) word.add(ch.toString())

        while (word.size > 1) {
            // Find the highest-priority (lowest rank) adjacent pair
            var bestRank = Int.MAX_VALUE
            var bestIdx  = -1
            for (i in 0 until word.size - 1) {
                val rank = bpeRanks.getOrDefault(packPair(word[i], word[i + 1]), Int.MAX_VALUE)
                if (rank < bestRank) { bestRank = rank; bestIdx = i }
            }
            if (bestIdx < 0 || bestRank == Int.MAX_VALUE) break

            // Merge the pair at bestIdx
            val merged = word[bestIdx] + word[bestIdx + 1]
            word[bestIdx] = merged
            word.removeAt(bestIdx + 1)
        }

        val result = word.joinToString(" ")
        cache[token] = result
        return result
    }

    // ─────────────────────────────────────────────────────────────────────────
    // Helpers
    // ─────────────────────────────────────────────────────────────────────────

    /**
     * Pack two short strings into a Long key using their hashCodes.
     * Collision-free for the GPT-2 merge table in practice.
     */
    private fun packPair(a: String, b: String): Long =
        (a.hashCode().toLong() and 0xFFFFFFFFL) or
        ((b.hashCode().toLong() and 0xFFFFFFFFL) shl 32)

    companion object {
        private const val TAG = "Gpt2Tokenizer"

        /** Special end-of-text token ID (GPT-2 vocab position 50256). */
        const val EOT_TOKEN = 50256
    }
}
