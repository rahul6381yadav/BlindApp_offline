package com.rahul.yolov8tflite

import android.content.Context
import android.graphics.Bitmap
import android.util.Log
import org.tensorflow.lite.Interpreter
import org.tensorflow.lite.support.common.FileUtil
import java.nio.ByteBuffer
import java.nio.ByteOrder

/**
 * On-device gender estimator using the shubham0204/Age-Gender_Estimation_TF-Android models.
 *
 * The repo provides separate gender TFLite files.
 * This class tries each variant in order of preference (lite+quantized first,
 * falling back to larger/unquantized versions):
 *
 *   Gender models (tried in order):
 *     model_lite_gender_q.tflite
 *     model_lite_gender_nonq.tflite
 *     model_gender_q.tflite
 *     model_gender_nonq.tflite
 *
 * Model I/O (introspected at runtime so it works for all variants):
 *   Input  : [1, H, W, 3]  — RGB float32, values normalised 0 → 1
 *   Gender : [1, 2]         — [female_prob, male_prob]
 */
class GenderAgeDetector(private val context: Context) {

    companion object {
        private const val TAG = "GenderAgeDetector"

        // Preference order: lite-quantized → lite-float → full-quantized → full-float
        private val GENDER_MODEL_CANDIDATES = listOf(
            "model_lite_gender_q.tflite",
            "model_lite_gender_nonq.tflite",
            "model_gender_q.tflite",
            "model_gender_nonq.tflite"
        )

        private val GENDER_LABELS = arrayOf("Female", "Male")
    }

    data class Result(
        val gender:     String,
        val genderConf: Float
    )

    private var genderInterpreter: Interpreter? = null

    // Input dimensions — set from model introspection
    private var genderInputW = 96
    private var genderInputH = 96

    val isReady: Boolean
        get() = genderInterpreter != null

    init {
        val assetList = context.assets.list("") ?: emptyArray()
        val options   = Interpreter.Options().apply { setNumThreads(2) }

        // ── Gender model ──────────────────────────────────────────────────────
        for (candidate in GENDER_MODEL_CANDIDATES) {
            if (candidate in assetList) {
                try {
                    val interp = Interpreter(FileUtil.loadMappedFile(context, candidate), options)
                    genderInterpreter = interp

                    val inShape  = interp.getInputTensor(0).shape()
                    genderInputH = inShape[1]
                    genderInputW = inShape[2]

                    Log.d(TAG, "Gender model: $candidate  in=${genderInputW}×${genderInputH}")
                    break
                } catch (e: Exception) {
                    Log.e(TAG, "Failed to load gender model $candidate: ${e.message}")
                }
            }
        }

        if (!isReady) {
            Log.i(TAG,
                "No gender model found in assets. Add one of: ${GENDER_MODEL_CANDIDATES.first()} to enable gender detection.")
        }
    }

    /**
     * Estimates gender from [faceBitmap].
     * Returns null if model is not loaded or inference fails.
     */
    fun analyze(faceBitmap: Bitmap): Result? {
        if (!isReady) return null
        return try {
            val gender = predictGender(faceBitmap) ?: return null
            Result(gender.first, gender.second)
        } catch (e: Exception) {
            Log.e(TAG, "analyze error: ${e.message}")
            null
        }
    }

    // ── Gender prediction ─────────────────────────────────────────────────────

    /**
     * Returns (genderLabel, confidence) or null.
     * Handles both [1,2] softmax output and [1,1] sigmoid output.
     */
    private fun predictGender(face: Bitmap): Pair<String, Float>? {
        val interp = genderInterpreter ?: return null
        val resized = Bitmap.createScaledBitmap(face, genderInputW, genderInputH, true)
        val buf     = bitmapToBuffer(resized, genderInputW, genderInputH)

        val outShape  = interp.getOutputTensor(0).shape()
        val outLength = if (outShape.size >= 2) outShape[outShape.size - 1] else 1

        return if (outLength >= 2) {
            // shubham0204 model outputs [male_prob, female_prob] — index 0 = Male
            val out = Array(1) { FloatArray(outLength) }
            interp.run(buf, out)
            val probs     = out[0]
            val maleIdx   = 0; val femaleIdx = 1
            if (probs[maleIdx] > probs[femaleIdx]) Pair("Male",   probs[maleIdx])
            else                                    Pair("Female", probs[femaleIdx])
        } else {
            // [1, 1] — sigmoid; >0.5 = female (shubham0204 convention)
            val out = Array(1) { FloatArray(1) }
            interp.run(buf, out)
            val v = out[0][0]
            // shubham0204 sigmoid: high value → female
            if (v > 0.5f) Pair("Female", v) else Pair("Male", 1f - v)
        }
    }

    // ── Shared preprocessing ──────────────────────────────────────────────────

    /**
     * Converts a bitmap to a float32 ByteBuffer, RGB channels, normalised to [0, 1].
     */
    private fun bitmapToBuffer(bitmap: Bitmap, w: Int, h: Int): ByteBuffer {
        val buf    = ByteBuffer.allocateDirect(4 * w * h * 3)
        buf.order(ByteOrder.nativeOrder())
        val pixels = IntArray(w * h)
        bitmap.getPixels(pixels, 0, w, 0, 0, w, h)
        for (pixel in pixels) {
            buf.putFloat(((pixel shr 16) and 0xFF) / 255f)   // R
            buf.putFloat(((pixel shr  8) and 0xFF) / 255f)   // G
            buf.putFloat(( pixel         and 0xFF) / 255f)   // B
        }
        buf.rewind()
        return buf
    }

    fun close() {
        genderInterpreter?.close(); genderInterpreter = null
    }
}
