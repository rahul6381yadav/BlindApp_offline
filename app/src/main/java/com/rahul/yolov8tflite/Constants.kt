package com.rahul.yolov8tflite

object Constants {
    // ── Object detection ──────────────────────────────────────────────────────
    const val MODEL_PATH              = "model.tflite"
    const val LABELS_PATH             = "labels.txt"

    // ── Depth & segmentation ──────────────────────────────────────────────────
    const val DEPTH_MODEL_PATH        = "depth.tflite"
    const val SEGMENTATION_MODEL_PATH = "deeplabv3_257_mv_gpu.tflite"

    // ── Emotion detection ─────────────────────────────────────────────────────
    // Placed in assets/emotion_model.tflite + assets/emotion_labels.txt
    const val EMOTION_MODEL_PATH      = "emotion_model.tflite"
    const val EMOTION_LABELS_PATH     = "emotion_labels.txt"

    // ── Gender + Age estimation (shubham0204/Age-Gender_Estimation_TF-Android) ─
    //
    // The repo ships SEPARATE age and gender models in 4 variants each.
    // GenderAgeDetector auto-selects the best available file in this order:
    //
    //  Age    : model_lite_age_q.tflite  →  model_lite_age_nonq.tflite
    //           → model_age_q.tflite     →  model_age_nonq.tflite
    //
    //  Gender : model_lite_gender_q.tflite  →  model_lite_gender_nonq.tflite
    //           → model_gender_q.tflite     →  model_gender_nonq.tflite
    //
    // Copy any ONE age file + ONE gender file into app/src/main/assets/.
    // Recommendation: use the lite + quantized pair for best mobile performance.
    const val AGE_MODEL_PREFERRED     = "model_lite_age_q.tflite"
    const val GENDER_MODEL_PREFERRED  = "model_lite_gender_q.tflite"
}
