package com.rahul.yolov8tflite

/**
 * Holds the result of analysing a single detected face:
 *  - bounding box (normalised 0–1 coordinates)
 *  - dominant emotion + confidence
 *  - optional gender (populated only when a gender model is present)
 */
data class FaceAnalysisResult(
    val x1: Float,
    val y1: Float,
    val x2: Float,
    val y2: Float,
    val emotion: String,
    val emotionConf: Float,
    val gender: String? = null,
    val genderConf: Float? = null
)
