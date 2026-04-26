package com.rahul.yolov8tflite

import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import android.content.Context
import android.util.Log
import java.io.File
import java.io.FileOutputStream
import java.nio.LongBuffer
import kotlin.math.exp

/**
 * Offline scene narrator that generates natural-language descriptions using
 * a DistilGPT2 model quantised to INT8 ONNX format.
 *
 * Everything runs on-device with no network connection required.
 *
 * ── How to prepare the model (run once on your PC) ──────────────────────────
 *   See scripts/convert_distilgpt2.py in the project root.
 *   Copy the generated file to:   app/src/main/assets/distilgpt2_int8.onnx
 *   Copy vocab/merges from HuggingFace to:
 *       app/src/main/assets/gpt2_vocab.json
 *       app/src/main/assets/gpt2_merges.txt
 * ────────────────────────────────────────────────────────────────────────────
 *
 * Input  : list of detected object labels + list of OCR-read text snippets
 * Output : a 1–2 sentence natural-language scene description (spoken by TTS)
 *
 * Fallback: if the ONNX model is missing from assets, a fast template-based
 * description is returned so the app still works without the model file.
 */
class SceneNarrator(private val context: Context) {

    private var ortEnv:     OrtEnvironment? = null
    private var ortSession: OrtSession?     = null
    private var tokenizer:  Gpt2Tokenizer?  = null

    var isReady    = false
        private set
    var modelFound = false
        private set

    // ── Generation hyper-parameters ──────────────────────────────────────────
    private val maxNewTokens  = 45     // max tokens to generate per call
    private val topK          = 40     // top-k nucleus sampling
    private val temperature   = 0.72f  // controls randomness (lower = more focused)
    private val repetitionPen = 1.3f   // penalise recently used tokens

    // ─────────────────────────────────────────────────────────────────────────
    // Initialisation — call on a background thread
    // ─────────────────────────────────────────────────────────────────────────

    /**
     * Loads the ONNX model (if present) and the tokenizer.
     * Safe to call from any thread.
     */
    fun initialize() {
        // Step 1 — tokenizer (always available)
        val tok = Gpt2Tokenizer(context)
        tok.initialize()
        tokenizer = tok

        // Step 2 — ONNX model (optional: app degrades gracefully if absent)
        if (!assetExists(MODEL_ASSET)) {
            Log.w(TAG, "Model asset '$MODEL_ASSET' not found — using template fallback.")
            modelFound = false
            isReady = true   // tokenizer is still useful
            return
        }

        try {
            ortEnv = OrtEnvironment.getEnvironment()

            // Extract asset to internal storage so ONNX Runtime can mmap it
            val modelFile = extractAssetToFile(MODEL_ASSET)

            val opts = OrtSession.SessionOptions().apply {
                setOptimizationLevel(OrtSession.SessionOptions.OptLevel.ALL_OPT)
                setIntraOpNumThreads(2)
                setInterOpNumThreads(2)
                // Enable NNAPI (hardware accelerator) when available
                try { addNnapi() } catch (_: Exception) { /* not supported on this device */ }
            }

            ortSession = ortEnv!!.createSession(modelFile.absolutePath, opts)
            modelFound = true
            isReady    = true
            Log.i(TAG, "DistilGPT2 ONNX session ready (${modelFile.length() / 1_000_000} MB)")

        } catch (e: Exception) {
            Log.e(TAG, "ONNX session creation failed: ${e.message}", e)
            modelFound = false
            isReady    = true  // still usable via fallback
        }
    }

    // ─────────────────────────────────────────────────────────────────────────
    // Public generation API
    // ─────────────────────────────────────────────────────────────────────────

    /**
     * Generate a natural-language scene description.
     *
     * @param objects  Detected object label strings  e.g. ["person", "car", "chair"]
     * @param ocrTexts OCR-read text snippets         e.g. ["EXIT", "Room 101"]
     * @return A 1–2 sentence description ready to be spoken by TTS
     */
    fun generateDescription(objects: List<String>, ocrTexts: List<String>): String {
        val session = ortSession
        val tok     = tokenizer

        return if (session != null && tok != null && tok.isReady && modelFound) {
            generateWithOnnx(session, tok, objects, ocrTexts)
        } else {
            buildFallbackDescription(objects, ocrTexts)
        }
    }

    // ─────────────────────────────────────────────────────────────────────────
    // ONNX autoregressive generation
    // ─────────────────────────────────────────────────────────────────────────

    private fun generateWithOnnx(
        session: OrtSession,
        tok: Gpt2Tokenizer,
        objects: List<String>,
        ocrTexts: List<String>
    ): String {
        val prompt    = buildPrompt(objects, ocrTexts)
        val promptIds = tok.encode(prompt)
        val generated = promptIds.toMutableList()
        val promptLen = promptIds.size

        // Track recently generated tokens for repetition penalty
        val recentTokens = HashSet<Int>()

        for (step in 0 until maxNewTokens) {
            val nextId = predictNextToken(session, tok, generated, recentTokens) ?: break
            if (nextId == Gpt2Tokenizer.EOT_TOKEN) break

            generated.add(nextId)
            recentTokens.add(nextId)

            // Stop at sentence boundary
            val piece = tok.decode(listOf(nextId))
            if (piece.contains('.') || piece.contains('!') || piece.contains('?')) break

            // Hard cap on sequence length to keep latency low
            if (generated.size > promptLen + maxNewTokens) break
        }

        val newIds = generated.drop(promptLen)
        if (newIds.isEmpty()) return buildFallbackDescription(objects, ocrTexts)

        val text = tok.decode(newIds).trim()
        return if (text.length < 8) buildFallbackDescription(objects, ocrTexts) else text
    }

    private fun predictNextToken(
        session: OrtSession,
        tok: Gpt2Tokenizer,
        inputIds: List<Int>,
        recentTokens: Set<Int>
    ): Int? {
        val env = ortEnv ?: return null
        return try {
            val seqLen = inputIds.size
            val data   = LongArray(seqLen) { inputIds[it].toLong() }

            // Shape: [batch=1, seq_len]
            val tensor = OnnxTensor.createTensor(
                env,
                LongBuffer.wrap(data),
                longArrayOf(1L, seqLen.toLong())
            )

            val output = session.run(mapOf("input_ids" to tensor))
            tensor.close()

            // logits shape: [1, seq_len, vocab_size=50257]
            @Suppress("UNCHECKED_CAST")
            val logits = output[0].value as Array<Array<FloatArray>>
            output.close()

            val lastLogits = logits[0][seqLen - 1]  // shape [50257]

            // Apply repetition penalty
            for (id in recentTokens) {
                if (id < lastLogits.size) {
                    lastLogits[id] /= repetitionPen
                }
            }

            // Top-k temperature sampling
            topKSample(lastLogits, topK, temperature)

        } catch (e: Exception) {
            Log.e(TAG, "Inference error: ${e.message}")
            null
        }
    }

    // ─────────────────────────────────────────────────────────────────────────
    // Sampling
    // ─────────────────────────────────────────────────────────────────────────

    private fun topKSample(logits: FloatArray, k: Int, temp: Float): Int {
        // Apply temperature scaling
        val scaled = FloatArray(logits.size) { logits[it] / temp }

        // Stable softmax
        val maxV = scaled.max()!!
        val exps = FloatArray(logits.size) { exp((scaled[it] - maxV).toDouble()).toFloat() }
        val sumE = exps.sum()
        val probs = FloatArray(logits.size) { exps[it] / sumE }

        // Top-k selection
        val topKIdx = probs.indices
            .sortedByDescending { probs[it] }
            .take(k.coerceAtMost(probs.size))

        val topKProbs = topKIdx.map { probs[it] }
        val topKSum   = topKProbs.sum()
        val norm      = topKProbs.map { it / topKSum }

        // Multinomial sample
        val r = Math.random().toFloat()
        var cum = 0f
        for ((i, idx) in topKIdx.withIndex()) {
            cum += norm[i]
            if (r <= cum) return idx
        }
        return topKIdx.last()
    }

    // ─────────────────────────────────────────────────────────────────────────
    // Prompt engineering
    // ─────────────────────────────────────────────────────────────────────────

    /**
     * Builds the prefix that is fed to DistilGPT2.
     * The model then continues the sentence naturally.
     *
     * Example output:
     *   "Scene analysis: The area contains a person, a chair, and a car.
     *    Visible signs read: EXIT, Room 101. Overall, this scene"
     */
    private fun buildPrompt(objects: List<String>, ocrTexts: List<String>): String {
        val sb = StringBuilder("Scene analysis: ")

        if (objects.isEmpty() && ocrTexts.isEmpty()) {
            sb.append("The area appears to be clear. This scene")
            return sb.toString()
        }

        if (objects.isNotEmpty()) {
            val grouped = objects.groupBy { it.lowercase() }
                .map { (cls, list) ->
                    when (list.size) {
                        1    -> "a $cls"
                        2    -> "two ${cls}s"
                        else -> "${list.size} ${cls}s"
                    }
                }

            sb.append("The area contains ")
            when (grouped.size) {
                1    -> sb.append(grouped[0])
                2    -> sb.append("${grouped[0]} and ${grouped[1]}")
                else -> sb.append("${grouped.dropLast(1).joinToString(", ")}, and ${grouped.last()}")
            }
            sb.append(". ")
        }

        if (ocrTexts.isNotEmpty()) {
            val signs = ocrTexts.filter { it.isNotBlank() }.take(4)
            if (signs.isNotEmpty()) {
                sb.append("Visible text reads: ${signs.joinToString(", ")}. ")
            }
        }

        sb.append("This scene")
        return sb.toString()
    }

    // ─────────────────────────────────────────────────────────────────────────
    // Template fallback (no model needed — fast, always available)
    // ─────────────────────────────────────────────────────────────────────────

    fun buildFallbackDescription(objects: List<String>, ocrTexts: List<String>): String {
        if (objects.isEmpty() && ocrTexts.isEmpty()) return "The scene appears to be clear."

        val sb = StringBuilder()

        if (objects.isNotEmpty()) {
            val grouped = objects.groupBy { it.lowercase() }
                .map { (cls, list) ->
                    when (list.size) {
                        1    -> "a $cls"
                        2    -> "two ${cls}s"
                        else -> "${list.size} ${cls}s"
                    }
                }
            sb.append("I can see ")
            when (grouped.size) {
                1    -> sb.append(grouped[0])
                2    -> sb.append("${grouped[0]} and ${grouped[1]}")
                else -> sb.append("${grouped.dropLast(1).joinToString(", ")}, and ${grouped.last()}")
            }
            sb.append(".")
        }

        if (ocrTexts.isNotEmpty()) {
            val readable = ocrTexts.filter { it.isNotBlank() }.take(3)
            if (readable.isNotEmpty()) {
                sb.append(" Visible text: ${readable.joinToString(", ")}.")
            }
        }

        return sb.toString()
    }

    // ─────────────────────────────────────────────────────────────────────────
    // Asset helpers
    // ─────────────────────────────────────────────────────────────────────────

    private fun assetExists(name: String): Boolean = try {
        context.assets.open(name).close(); true
    } catch (_: Exception) { false }

    /**
     * Copies an asset to app-internal storage so ONNX Runtime can open it
     * by file path (required for memory-mapping large models).
     * Skips copy if the file already exists with the same size.
     */
    private fun extractAssetToFile(assetName: String): File {
        val outFile = File(context.filesDir, assetName)
        val assetSize = context.assets.openFd(assetName).length

        if (outFile.exists() && outFile.length() == assetSize) {
            Log.d(TAG, "Model already extracted: ${outFile.absolutePath}")
            return outFile
        }

        Log.i(TAG, "Extracting model asset to internal storage…")
        context.assets.open(assetName).use { input ->
            FileOutputStream(outFile).use { output ->
                input.copyTo(output, bufferSize = 65_536)
            }
        }
        Log.i(TAG, "Model extracted: ${outFile.length() / 1_000_000} MB")
        return outFile
    }

    // ─────────────────────────────────────────────────────────────────────────
    // Lifecycle
    // ─────────────────────────────────────────────────────────────────────────

    fun close() {
        try { ortSession?.close() } catch (_: Exception) {}
        try { ortEnv?.close()     } catch (_: Exception) {}
        ortSession = null
        ortEnv     = null
        isReady    = false
    }

    companion object {
        private const val TAG          = "SceneNarrator"
        const val MODEL_ASSET          = "distilgpt2_int8.onnx"
    }
}
