package com.rahul.yolov8tflite

import android.content.Context
import android.graphics.Bitmap
import android.util.Log
import org.tensorflow.lite.Interpreter
import org.tensorflow.lite.support.common.FileUtil
import java.io.BufferedReader
import java.io.InputStreamReader
import java.nio.ByteBuffer
import java.nio.ByteOrder

/**
 * On-device emotion classifier using TFLite.
 *
 * Expected asset:  emotion_model.tflite
 * Expected labels: emotion_labels.txt  (one label per line; optional numeric prefix stripped)
 *
 * The model input is introspected at runtime so it works with any square input
 * size (48×48, 64×64, 224×224, …) and either 1-channel (greyscale) or
 * 3-channel (RGB) inputs.
 *
 * Output: float array of length == number of emotion classes.
 */
class EmotionDetector(private val context: Context) {

    companion object {
        private const val TAG          = "EmotionDetector"
        private const val MODEL_FILE   = "emotion_model.tflite"
        private const val LABELS_FILE  = "emotion_labels.txt"
    }

    private var interpreter: Interpreter? = null
    private val labels = mutableListOf<String>()

    // Input tensor dimensions — populated from the model at init time
    private var inputWidth    = 48
    private var inputHeight   = 48
    private var inputChannels = 1

    val isReady: Boolean get() = interpreter != null && labels.isNotEmpty()

    init {
        try {
            val options = Interpreter.Options().apply { setNumThreads(2) }
            val model   = FileUtil.loadMappedFile(context, MODEL_FILE)
            val interp  = Interpreter(model, options)
            interpreter = interp

            // Introspect input shape — can be [1,H,W,C] or [1,C,H,W]
            val shape = interp.getInputTensor(0).shape()
            when {
                shape.size >= 4 && shape[3] <= 3 -> {
                    // NHWC (most common)
                    inputHeight   = shape[1]
                    inputWidth    = shape[2]
                    inputChannels = shape[3]
                }
                shape.size >= 4 -> {
                    // NCHW
                    inputChannels = shape[1]
                    inputHeight   = shape[2]
                    inputWidth    = shape[3]
                }
                shape.size == 3 -> {
                    // HWC without batch
                    inputHeight   = shape[0]
                    inputWidth    = shape[1]
                    inputChannels = shape[2]
                }
            }

            // Load labels — strips leading "N " prefix if present (e.g. "0 Happy" → "Happy")
            context.assets.open(LABELS_FILE).bufferedReader().useLines { seq ->
                seq.map { it.trim() }.filter { it.isNotEmpty() }.forEach { line ->
                    val parts = line.split(" ", limit = 2)
                    labels.add(
                        if (parts.size == 2 && parts[0].all { it.isDigit() }) parts[1]
                        else line
                    )
                }
            }

            Log.d(TAG, "Ready: input=${inputWidth}×${inputHeight}×${inputChannels}, classes=${labels.size}")
        } catch (e: Exception) {
            Log.e(TAG, "Emotion model load failed: ${e.message}")
        }
    }

    /**
     * Classifies the dominant emotion in [faceBitmap].
     * Returns a (label, confidence) pair, or null if the detector is not ready.
     */
    fun classify(faceBitmap: Bitmap): Pair<String, Float>? {
        val interp = interpreter ?: return null
        if (labels.isEmpty()) return null

        return try {
            val resized = Bitmap.createScaledBitmap(faceBitmap, inputWidth, inputHeight, true)
            val buf     = bitmapToByteBuffer(resized)

            val output  = Array(1) { FloatArray(labels.size) }
            interp.run(buf, output)

            val probs  = output[0]
            val maxIdx = probs.indices.maxByOrNull { probs[it] } ?: 0
            val label  = labels.getOrElse(maxIdx) { "Unknown" }
            Pair(label, probs[maxIdx])
        } catch (e: Exception) {
            Log.e(TAG, "classify error: ${e.message}")
            null
        }
    }

    // ─── internal ────────────────────────────────────────────────────────────

    private fun bitmapToByteBuffer(bitmap: Bitmap): ByteBuffer {
        val pixelCount = inputWidth * inputHeight
        val buf        = ByteBuffer.allocateDirect(4 * pixelCount * inputChannels)
        buf.order(ByteOrder.nativeOrder())

        val pixels = IntArray(pixelCount)
        bitmap.getPixels(pixels, 0, inputWidth, 0, 0, inputWidth, inputHeight)

        for (pixel in pixels) {
            val r = ((pixel shr 16) and 0xFF) / 255f
            val g = ((pixel shr  8) and 0xFF) / 255f
            val b = ( pixel         and 0xFF) / 255f

            if (inputChannels == 1) {
                // Standard luminance formula
                buf.putFloat(0.299f * r + 0.587f * g + 0.114f * b)
            } else {
                buf.putFloat(r); buf.putFloat(g); buf.putFloat(b)
            }
        }

        buf.rewind()
        return buf
    }

    fun close() {
        interpreter?.close()
        interpreter = null
    }
}
