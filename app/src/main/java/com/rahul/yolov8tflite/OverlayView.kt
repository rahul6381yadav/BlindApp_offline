package com.rahul.yolov8tflite

import android.content.Context
import android.graphics.*
import android.util.AttributeSet
import android.view.View

/**
 * Overlay view that draws bounding boxes over detected objects AND
 * face-analysis results (emotion + optional gender/age).
 *
 * Features:
 *  - Colour-coded boxes per object class (cycling a vivid palette)
 *  - Rounded-corner rectangles for a modern look
 *  - Label pill with class name + confidence percentage
 *  - Semi-transparent fill inside each box (subtle depth cue)
 *  - Corner "targeting" tick marks for a HUD aesthetic
 *  - Confidence-based stroke thickness
 *  - Face mode: teal boxes with emotion + gender/age pills
 */
class OverlayView(context: Context?, attrs: AttributeSet?) : View(context, attrs) {

    // ── Object detection results ─────────────────────────────────────────────
    private var results = listOf<BoundingBox>()

    // ── Face analysis results ────────────────────────────────────────────────
    private var faceResults = listOf<FaceAnalysisResult>()

    // ── Vivid palette (object detection) ─────────────────────────────────────
    private val palette = intArrayOf(
        0xFF4A90E2.toInt(),
        0xFF3DDC84.toInt(),
        0xFFFF9800.toInt(),
        0xFFE91E63.toInt(),
        0xFF9C27B0.toInt(),
        0xFF00BCD4.toInt(),
        0xFFF44336.toInt(),
        0xFFFFEB3B.toInt(),
        0xFF8BC34A.toInt(),
        0xFFFF5722.toInt(),
        0xFF03A9F4.toInt(),
        0xFFCDDC39.toInt(),
    )

    private val classColorMap  = HashMap<String, Int>()
    private var colorCounter   = 0

    private fun colorForClass(cls: String): Int {
        val idx = classColorMap.getOrPut(cls) { colorCounter++ % palette.size }
        return palette[idx % palette.size]
    }

    // Face analysis colours
    private val faceBoxColor     = 0xFF00E5FF.toInt()   // vivid cyan
    private val faceEmotionColor = 0xFF1B5E20.toInt()   // dark green pill
    private val faceGenderColor  = 0xFF4A148C.toInt()   // deep purple pill

    // ── Paints ───────────────────────────────────────────────────────────────
    private val boxStrokePaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        style      = Paint.Style.STROKE
        strokeJoin = Paint.Join.ROUND
        strokeCap  = Paint.Cap.ROUND
    }
    private val boxFillPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        style = Paint.Style.FILL
    }
    private val labelBgPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        style = Paint.Style.FILL
    }
    private val labelTextPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color    = Color.WHITE
        style    = Paint.Style.FILL
        typeface = Typeface.create(Typeface.DEFAULT_BOLD, Typeface.BOLD)
        textSize = 34f
    }
    private val faceLabelTextPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color    = Color.WHITE
        style    = Paint.Style.FILL
        typeface = Typeface.create(Typeface.DEFAULT_BOLD, Typeface.BOLD)
        textSize = 30f
    }
    private val tickPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        style       = Paint.Style.STROKE
        strokeWidth = 5f
        strokeCap   = Paint.Cap.ROUND
    }

    private val cornerRadius = 14f
    private val labelRadius  = 10f
    private val labelPadH    = 12f
    private val labelPadV    = 7f
    private val tickLen      = 20f

    // ── Public API ───────────────────────────────────────────────────────────

    fun clear() {
        results     = listOf()
        faceResults = listOf()
        invalidate()
    }

    fun setResults(boxes: List<BoundingBox>) {
        results     = boxes
        faceResults = listOf()
        invalidate()
    }

    fun setFaceResults(faces: List<FaceAnalysisResult>) {
        faceResults = faces
        results     = listOf()
        invalidate()
    }

    // ── Drawing ──────────────────────────────────────────────────────────────

    override fun onDraw(canvas: Canvas) {
        super.onDraw(canvas)
        drawObjectBoxes(canvas)
        drawFaceBoxes(canvas)
    }

    // ── Object detection boxes ────────────────────────────────────────────────

    private fun drawObjectBoxes(canvas: Canvas) {
        for (box in results) {
            val left   = box.x1 * width
            val top    = box.y1 * height
            val right  = box.x2 * width
            val bottom = box.y2 * height
            val rect   = RectF(left, top, right, bottom)
            val color  = colorForClass(box.clsName)

            // Fill
            boxFillPaint.color = color
            boxFillPaint.alpha = 28
            canvas.drawRoundRect(rect, cornerRadius, cornerRadius, boxFillPaint)

            // Stroke
            boxStrokePaint.color       = color
            boxStrokePaint.alpha       = (180 + box.cnf * 75).toInt().coerceIn(180, 255)
            boxStrokePaint.strokeWidth = 3.5f + box.cnf * 4f
            canvas.drawRoundRect(rect, cornerRadius, cornerRadius, boxStrokePaint)

            // Corner ticks
            tickPaint.color = color
            tickPaint.alpha = 220
            drawCornerTicks(canvas, rect)

            // Label pill
            val label = "${box.clsName}  ${(box.cnf * 100).toInt()}%"
            drawPill(canvas, label, left, top, color, labelTextPaint)
        }
    }

    // ── Face analysis boxes ───────────────────────────────────────────────────

    private fun drawFaceBoxes(canvas: Canvas) {
        for (face in faceResults) {
            val left   = face.x1 * width
            val top    = face.y1 * height
            val right  = face.x2 * width
            val bottom = face.y2 * height
            val rect   = RectF(left, top, right, bottom)

            // Subtle fill
            boxFillPaint.color = faceBoxColor
            boxFillPaint.alpha = 35
            canvas.drawRoundRect(rect, cornerRadius, cornerRadius, boxFillPaint)

            // Stroke
            boxStrokePaint.color       = faceBoxColor
            boxStrokePaint.alpha       = 220
            boxStrokePaint.strokeWidth = 4f
            canvas.drawRoundRect(rect, cornerRadius, cornerRadius, boxStrokePaint)

            // Corner ticks
            tickPaint.color = faceBoxColor
            tickPaint.alpha = 255
            drawCornerTicks(canvas, rect)

            // Emotion pill — draw above the box
            val emotionConf = (face.emotionConf * 100).toInt()
            val emotionText = "${face.emotion}  $emotionConf%"
            val pillBottom  = drawPill(canvas, emotionText, left, top, faceEmotionColor, faceLabelTextPaint)

            // Gender pill — stacked below emotion pill (but still above the box)
            if (face.gender != null) {
                val genderText = buildString {
                    face.gender?.let { g ->
                        append(g)
                        face.genderConf?.let { append("  ${(it * 100).toInt()}%") }
                    }
                }
                if (genderText.isNotEmpty()) {
                    drawPill(canvas, genderText, left, pillBottom - 4f, faceGenderColor, faceLabelTextPaint)
                }
            }
        }
    }

    /**
     * Draws a rounded label pill and returns the Y of its top edge
     * (so callers can stack additional pills).
     */
    private fun drawPill(
        canvas:    Canvas,
        text:      String,
        anchorX:   Float,
        anchorY:   Float,
        bgColor:   Int,
        textPaint: Paint
    ): Float {
        val textW   = textPaint.measureText(text)
        val ascent  = -textPaint.ascent()
        val descent = textPaint.descent()
        val pillW   = textW   + labelPadH * 2
        val pillH   = ascent + descent + labelPadV * 2

        val pillL = anchorX.coerceAtMost(width  - pillW)
        val pillT = (anchorY - pillH - 4f).coerceAtLeast(0f)
        val pillR = RectF(pillL, pillT, pillL + pillW, pillT + pillH)

        labelBgPaint.color = bgColor
        labelBgPaint.alpha = 230
        canvas.drawRoundRect(pillR, labelRadius, labelRadius, labelBgPaint)

        textPaint.color = Color.WHITE
        canvas.drawText(text, pillL + labelPadH, pillT + labelPadV + ascent, textPaint)

        return pillT
    }

    private fun drawCornerTicks(canvas: Canvas, r: RectF) {
        // Top-left
        canvas.drawLine(r.left,            r.top + tickLen, r.left,            r.top, tickPaint)
        canvas.drawLine(r.left,            r.top,           r.left + tickLen,  r.top, tickPaint)
        // Top-right
        canvas.drawLine(r.right - tickLen, r.top,           r.right,           r.top, tickPaint)
        canvas.drawLine(r.right,           r.top,           r.right, r.top + tickLen,  tickPaint)
        // Bottom-left
        canvas.drawLine(r.left,            r.bottom - tickLen, r.left,            r.bottom, tickPaint)
        canvas.drawLine(r.left,            r.bottom,           r.left + tickLen,  r.bottom, tickPaint)
        // Bottom-right
        canvas.drawLine(r.right - tickLen, r.bottom, r.right,           r.bottom,           tickPaint)
        canvas.drawLine(r.right,           r.bottom, r.right, r.bottom - tickLen,            tickPaint)
    }

    companion object {
        @Suppress("unused")
        private const val BOUNDING_RECT_TEXT_PADDING = 8
    }
}
