package com.rahul.yolov8tflite

import android.Manifest
import android.content.Context
import android.content.pm.PackageManager
import android.graphics.Bitmap
import android.graphics.Matrix
import android.graphics.Rect
import android.os.Bundle
import android.os.Handler
import android.os.Looper
import android.os.VibrationEffect
import android.os.Vibrator
import android.speech.tts.TextToSpeech
import android.util.Log
import android.view.View
import android.widget.Toast
import androidx.activity.result.contract.ActivityResultContracts
import androidx.appcompat.app.AppCompatActivity
import androidx.camera.core.*
import androidx.camera.lifecycle.ProcessCameraProvider
import androidx.core.app.ActivityCompat
import androidx.core.content.ContextCompat
import com.google.mlkit.vision.common.InputImage
import com.google.mlkit.vision.face.FaceDetection
import com.google.mlkit.vision.face.FaceDetector
import com.google.mlkit.vision.face.FaceDetectorOptions
import com.google.mlkit.vision.text.TextRecognition
import com.google.mlkit.vision.text.TextRecognizer
import com.google.mlkit.vision.text.latin.TextRecognizerOptions
import com.rahul.yolov8tflite.Constants.DEPTH_MODEL_PATH
import com.rahul.yolov8tflite.Constants.LABELS_PATH
import com.rahul.yolov8tflite.Constants.MODEL_PATH
import com.rahul.yolov8tflite.Constants.SEGMENTATION_MODEL_PATH
import com.rahul.yolov8tflite.databinding.ActivityMainBinding
import java.util.Locale
import java.util.concurrent.ExecutorService
import java.util.concurrent.Executors

// ─────────────────────────────────────────────────────────────────────────────
// Enums
// ─────────────────────────────────────────────────────────────────────────────
private enum class AppMode    { IDLE, DETECTING, WALKING, FACE_ANALYSIS }
private enum class GuidanceLevel { SAFE, CAUTION, DANGER, IDLE }

class MainActivity : AppCompatActivity(), Detector.DetectorListener {

    private lateinit var binding: ActivityMainBinding

    // Camera direction — toggled by the flip button
    @Volatile private var isFrontCamera = false

    // ── Mode ──────────────────────────────────────────────────────────────────
    @Volatile private var appMode: AppMode = AppMode.IDLE

    // ── Camera ────────────────────────────────────────────────────────────────
    private var preview:       Preview?               = null
    private var imageAnalyzer: ImageAnalysis?         = null
    private var camera:        Camera?                = null
    private var cameraProvider: ProcessCameraProvider? = null

    // ── TFLite models ─────────────────────────────────────────────────────────
    private var detector:       Detector?      = null
    private var depthEstimator: DepthEstimator? = null
    private var segmentor:      Segmentor?     = null

    // ── Emotion & gender ──────────────────────────────────────────────────────
    private var emotionDetector:   EmotionDetector?   = null
    private var genderAgeDetector: GenderAgeDetector? = null
    @Volatile private var isFaceAnalysisBusy = false

    // ── ML Kit face detector (for bounding boxes) ─────────────────────────────
    private lateinit var mlKitFaceDetector: FaceDetector

    // ── ONNX NLP narrator ─────────────────────────────────────────────────────
    private var narrator: SceneNarrator? = null

    // ── OCR ───────────────────────────────────────────────────────────────────
    @Volatile private var lastFrameForOcr: Bitmap? = null
    @Volatile private var lastOcrTexts: List<String> = emptyList()
    private lateinit var textRecognizer: TextRecognizer

    // ── TTS ───────────────────────────────────────────────────────────────────
    private var tts: TextToSpeech? = null
    @Volatile private var isTtsReady = false

    // ── Depth / segmentation cache ────────────────────────────────────────────
    @Volatile private var lastDepthMap:  FloatArray?      = null
    @Volatile private var depthWidth:    Int              = 0
    @Volatile private var depthHeight:   Int              = 0
    @Volatile private var lastDepthTime: Long             = 0L
    @Volatile private var lastSegMap:    Array<IntArray>? = null
    @Volatile private var lastSegTime:   Long             = 0L

    // ── Walking guidance throttle ─────────────────────────────────────────────
    @Volatile private var lastGuidanceTime: Long   = 0L
    @Volatile private var lastGuidanceText: String? = null

    // ── Auto-describe ─────────────────────────────────────────────────────────
    private val autoDescribeHandler    = Handler(Looper.getMainLooper())
    private val autoDescribeIntervalMs = 5_000L
    private val narratorBgExecutor     = Executors.newSingleThreadExecutor()
    @Volatile private var latestBoxes:  List<BoundingBox> = emptyList()
    @Volatile private var narratorBusy: Boolean           = false

    private val autoDescribeRunnable = object : Runnable {
        override fun run() {
            if (appMode == AppMode.DETECTING) {
                triggerNarration(latestBoxes, lastOcrTexts)
                autoDescribeHandler.postDelayed(this, autoDescribeIntervalMs)
            }
        }
    }

    // ── Vibration ─────────────────────────────────────────────────────────────
    private var vibrator: Vibrator? = null

    private val uiHandler        = Handler(Looper.getMainLooper())
    private lateinit var cameraExecutor: ExecutorService

    // ─────────────────────────────────────────────────────────────────────────
    // Lifecycle
    // ─────────────────────────────────────────────────────────────────────────

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        binding = ActivityMainBinding.inflate(layoutInflater)
        setContentView(binding.root)

        @Suppress("DEPRECATION")
        vibrator = getSystemService(Context.VIBRATOR_SERVICE) as? Vibrator

        // TTS
        tts = TextToSpeech(this) { status ->
            if (status == TextToSpeech.SUCCESS) {
                val result = tts?.setLanguage(Locale.getDefault())
                isTtsReady = result != TextToSpeech.LANG_MISSING_DATA &&
                             result != TextToSpeech.LANG_NOT_SUPPORTED
                if (isTtsReady) { tts?.setSpeechRate(0.9f); tts?.setPitch(1.0f) }
            }
        }

        // OCR
        textRecognizer = TextRecognition.getClient(TextRecognizerOptions.DEFAULT_OPTIONS)

        // ML Kit face detector — fast mode, min face 10% of frame
        mlKitFaceDetector = FaceDetection.getClient(
            FaceDetectorOptions.Builder()
                .setPerformanceMode(FaceDetectorOptions.PERFORMANCE_MODE_FAST)
                .setMinFaceSize(0.10f)
                .build()
        )

        cameraExecutor = Executors.newSingleThreadExecutor()

        // Load all TFLite models in background
        cameraExecutor.execute {
            detector          = Detector(baseContext, MODEL_PATH, LABELS_PATH, this)
            depthEstimator    = DepthEstimator(baseContext, DEPTH_MODEL_PATH)
            segmentor         = Segmentor(baseContext, SEGMENTATION_MODEL_PATH)
            emotionDetector   = EmotionDetector(baseContext)
            genderAgeDetector = GenderAgeDetector(baseContext)
        }

        // Load narrator
        narratorBgExecutor.execute {
            val n = SceneNarrator(applicationContext)
            n.initialize()
            narrator = n
            runOnUiThread { updateNarratorStatusBadge(n) }
        }

        if (allPermissionsGranted()) startCamera()
        else ActivityCompat.requestPermissions(this, REQUIRED_PERMISSIONS, REQUEST_CODE_PERMISSIONS)

        bindListeners()
    }

    override fun onResume() {
        super.onResume()
        if (allPermissionsGranted()) startCamera()
        else requestPermissionLauncher.launch(REQUIRED_PERMISSIONS)
    }

    override fun onDestroy() {
        super.onDestroy()
        autoDescribeHandler.removeCallbacks(autoDescribeRunnable)
        detector?.close()
        depthEstimator?.close()
        segmentor?.close()
        emotionDetector?.close()
        genderAgeDetector?.close()
        narrator?.close()
        narratorBgExecutor.shutdownNow()
        mlKitFaceDetector.close()
        if (::textRecognizer.isInitialized) textRecognizer.close()
        tts?.stop()
        tts?.shutdown()
        cameraExecutor.shutdown()
    }

    // ─────────────────────────────────────────────────────────────────────────
    // Button wiring
    // ─────────────────────────────────────────────────────────────────────────

    private fun bindListeners() {

        // ── Camera flip ───────────────────────────────────────────────────────
        binding.cameraFlipButton.setOnClickListener {
            isFrontCamera = !isFrontCamera
            bindCameraUseCases()
        }

        // ── OCR ───────────────────────────────────────────────────────────────
        binding.ocrButton.setOnClickListener {
            val bitmap = lastFrameForOcr
            if (bitmap == null) { toast(getString(R.string.no_frame)); return@setOnClickListener }

            binding.statusText.text = getString(R.string.status_reading)
            showGuidance("Scanning for text…", GuidanceLevel.IDLE)

            val image = InputImage.fromBitmap(bitmap, 0)
            textRecognizer.process(image)
                .addOnSuccessListener { visionText ->
                    val lines = visionText.text.trim().lines()
                        .map { it.trim() }
                        .filter { it.isNotBlank() && it.length >= 2 }
                        .distinct()
                        .take(6)

                    if (lines.isEmpty()) {
                        toast(getString(R.string.no_text_found))
                        hideGuidance()
                        binding.statusText.text = getString(R.string.status_idle)
                    } else {
                        lastOcrTexts = lines
                        showGuidance(lines.joinToString(" • "), GuidanceLevel.IDLE)
                        triggerNarration(latestBoxes, lines, forceSpeak = true)
                    }
                }
                .addOnFailureListener { e ->
                    toast("OCR failed: ${e.localizedMessage}")
                    hideGuidance()
                    binding.statusText.text = getString(R.string.status_idle)
                }
        }

        // ── Detect mode ───────────────────────────────────────────────────────
        binding.detectButton.setOnClickListener {
            if (appMode == AppMode.DETECTING) setMode(AppMode.IDLE)
            else                              setMode(AppMode.DETECTING)
        }

        // ── Face analysis mode ────────────────────────────────────────────────
        binding.faceButton.setOnClickListener {
            if (appMode == AppMode.FACE_ANALYSIS) setMode(AppMode.IDLE)
            else                                  setMode(AppMode.FACE_ANALYSIS)
        }

        // ── Walking mode ──────────────────────────────────────────────────────
        binding.walkButton.setOnClickListener {
            if (appMode == AppMode.WALKING) {
                setMode(AppMode.IDLE)
            } else {
                setMode(AppMode.WALKING)
                speak("Navigation mode activated. I will guide you.", "WALK_START")
            }
        }
    }

    // ─────────────────────────────────────────────────────────────────────────
    // Mode management
    // ─────────────────────────────────────────────────────────────────────────

    private fun setMode(mode: AppMode) {
        appMode = mode
        autoDescribeHandler.removeCallbacks(autoDescribeRunnable)
        isFaceAnalysisBusy = false

        runOnUiThread {
            // Reset all button backgrounds
            binding.ocrButton.background    = drawable(R.drawable.bg_mode_button)
            binding.detectButton.background = drawable(R.drawable.bg_mode_button)
            binding.faceButton.background   = drawable(R.drawable.bg_mode_button)
            binding.walkButton.background   = drawable(R.drawable.bg_mode_button)

            when (mode) {
                AppMode.IDLE -> {
                    binding.overlay.clear()
                    binding.inferenceTime.text = ""
                    binding.statusText.text    = getString(R.string.status_idle)
                    binding.modeLabel.text     = getString(R.string.select_mode)
                    hideGuidance()
                    hideDirectionView()
                    lastGuidanceText = null
                    lastGuidanceTime = 0L
                }
                AppMode.DETECTING -> {
                    binding.detectButton.background = drawable(R.drawable.bg_mode_button_active)
                    binding.statusText.text = getString(R.string.status_detecting)
                    binding.modeLabel.text  = "Object Detection + NLP"
                    hideDirectionView()
                    hideGuidance()
                    autoDescribeHandler.postDelayed(autoDescribeRunnable, autoDescribeIntervalMs)
                }
                AppMode.FACE_ANALYSIS -> {
                    binding.faceButton.background = drawable(R.drawable.bg_mode_button_face_active)
                    binding.statusText.text = getString(R.string.status_face)
                    val hasGender = genderAgeDetector?.isReady == true
                    binding.modeLabel.text = if (hasGender) "Emotion + Gender" else "Emotion Detection"
                    hideDirectionView()
                    hideGuidance()
                }
                AppMode.WALKING -> {
                    binding.walkButton.background   = drawable(R.drawable.bg_mode_button_walk_active)
                    binding.detectButton.background = drawable(R.drawable.bg_mode_button_active)
                    binding.statusText.text = getString(R.string.status_walking)
                    binding.modeLabel.text  = "Navigation Mode"
                    showDirectionView(DirectionView.Direction.NONE)
                    lastGuidanceText = null
                    lastGuidanceTime = 0L
                }
            }
        }
    }

    // ─────────────────────────────────────────────────────────────────────────
    // Camera setup
    // ─────────────────────────────────────────────────────────────────────────

    private fun startCamera() {
        val cameraProviderFuture = ProcessCameraProvider.getInstance(this)
        cameraProviderFuture.addListener({
            cameraProvider = cameraProviderFuture.get()
            bindCameraUseCases()
        }, ContextCompat.getMainExecutor(this))
    }

    private fun bindCameraUseCases() {
        val provider = cameraProvider ?: return
        val rotation = binding.viewFinder.display?.rotation ?: return

        val lensFacing = if (isFrontCamera) CameraSelector.LENS_FACING_FRONT
                         else               CameraSelector.LENS_FACING_BACK
        val selector = CameraSelector.Builder().requireLensFacing(lensFacing).build()

        preview = Preview.Builder()
            .setTargetAspectRatio(AspectRatio.RATIO_4_3)
            .setTargetRotation(rotation).build()

        imageAnalyzer = ImageAnalysis.Builder()
            .setTargetAspectRatio(AspectRatio.RATIO_4_3)
            .setBackpressureStrategy(ImageAnalysis.STRATEGY_KEEP_ONLY_LATEST)
            .setTargetRotation(rotation)
            .setOutputImageFormat(ImageAnalysis.OUTPUT_IMAGE_FORMAT_RGBA_8888)
            .build()

        imageAnalyzer?.setAnalyzer(cameraExecutor) { proxy ->
            val deg = proxy.imageInfo.rotationDegrees
            val w = proxy.width; val h = proxy.height
            val buf = proxy.planes[0].buffer.also { it.rewind() }
            val bmp = Bitmap.createBitmap(w, h, Bitmap.Config.ARGB_8888)
                .also { it.copyPixelsFromBuffer(buf) }
            proxy.close()

            // Step 1 — rotate to upright orientation
            val rotated = Bitmap.createBitmap(
                bmp, 0, 0, w, h,
                Matrix().apply { postRotate(deg.toFloat()) },
                true
            )

            // Step 2 — mirror for front camera AFTER rotation so the pivot is
            // always the centre of the already-rotated (correctly-sized) bitmap.
            // Combining both transforms in one Matrix uses pre-rotation dimensions
            // as the pivot, which shifts the mirror axis and offsets all boxes.
            val frame = if (isFrontCamera) {
                Bitmap.createBitmap(
                    rotated, 0, 0, rotated.width, rotated.height,
                    Matrix().apply {
                        postScale(-1f, 1f)
                        postTranslate(rotated.width.toFloat(), 0f)
                    },
                    true
                )
            } else rotated

            lastFrameForOcr = frame

            when (appMode) {
                AppMode.DETECTING -> detector?.detect(frame)
                AppMode.WALKING   -> {
                    detector?.detect(frame)
                    val now = System.currentTimeMillis()
                    if (now - lastDepthTime > 1_000L) {
                        lastDepthTime = now
                        depthEstimator?.estimateDepth(frame)?.let {
                            lastDepthMap = it.data; depthWidth = it.width; depthHeight = it.height
                        }
                    }
                    if (now - lastSegTime > 1_000L) {
                        lastSegTime = now
                        segmentor?.segment(frame)?.let { lastSegMap = it }
                    }
                }
                AppMode.FACE_ANALYSIS -> {
                    if (!isFaceAnalysisBusy) {
                        isFaceAnalysisBusy = true
                        analyzeFaces(frame)
                    }
                }
                AppMode.IDLE -> { /* nothing */ }
            }
        }

        provider.unbindAll()
        try {
            camera = provider.bindToLifecycle(this, selector, preview, imageAnalyzer)
            preview?.setSurfaceProvider(binding.viewFinder.surfaceProvider)
        } catch (e: Exception) { Log.e(TAG, "Camera bind failed", e) }
    }

    // ─────────────────────────────────────────────────────────────────────────
    // Face analysis pipeline
    // ─────────────────────────────────────────────────────────────────────────

    /**
     * Uses ML Kit Face Detection to find faces in [frame], then runs the
     * emotion classifier (and optional gender/age estimator) on each crop.
     * Results are posted back to the UI overlay.
     */
    private fun analyzeFaces(frame: Bitmap) {
        val image = InputImage.fromBitmap(frame, 0)
        mlKitFaceDetector.process(image)
            .addOnSuccessListener { faces ->
                if (appMode != AppMode.FACE_ANALYSIS) {
                    isFaceAnalysisBusy = false
                    return@addOnSuccessListener
                }

                val results = faces.mapNotNull { face ->
                    val crop = cropFace(frame, face.boundingBox) ?: return@mapNotNull null

                    val emotionResult    = emotionDetector?.classify(crop)
                    val genderAgeResult  = genderAgeDetector?.analyze(crop)

                    FaceAnalysisResult(
                        x1          = face.boundingBox.left.toFloat()  / frame.width,
                        y1          = face.boundingBox.top.toFloat()   / frame.height,
                        x2          = face.boundingBox.right.toFloat() / frame.width,
                        y2          = face.boundingBox.bottom.toFloat()/ frame.height,
                        emotion     = emotionResult?.first  ?: "—",
                        emotionConf = emotionResult?.second ?: 0f,
                        gender      = genderAgeResult?.gender,
                        genderConf  = genderAgeResult?.genderConf
                    )
                }

                runOnUiThread {
                    if (appMode == AppMode.FACE_ANALYSIS) {
                        binding.overlay.setFaceResults(results)
                        // Update status with a live summary
                        if (results.isNotEmpty()) {
                            val summary = results.joinToString("  |  ") { r ->
                                buildString {
                                    append(r.emotion)
                                    r.gender?.let { append(" • $it") }
                                }
                            }
                            binding.statusText.text = summary
                        } else {
                            binding.statusText.text = "No faces detected"
                        }
                    }
                    isFaceAnalysisBusy = false
                }
            }
            .addOnFailureListener { e ->
                Log.e(TAG, "Face detection error: ${e.message}")
                isFaceAnalysisBusy = false
            }
    }

    /**
     * Safely crops the face bounding box from [bitmap], clamping to valid bounds.
     * Returns null if the resulting crop is empty.
     */
    private fun cropFace(bitmap: Bitmap, box: Rect): Bitmap? {
        val left   = box.left.coerceIn(0, bitmap.width  - 1)
        val top    = box.top.coerceIn(0, bitmap.height - 1)
        val right  = box.right.coerceIn(left + 1, bitmap.width)
        val bottom = box.bottom.coerceIn(top  + 1, bitmap.height)
        val w      = right  - left
        val h      = bottom - top
        if (w <= 0 || h <= 0) return null
        return Bitmap.createBitmap(bitmap, left, top, w, h)
    }

    // ─────────────────────────────────────────────────────────────────────────
    // Detector callbacks
    // ─────────────────────────────────────────────────────────────────────────

    override fun onEmptyDetect() {
        latestBoxes = emptyList()
        runOnUiThread {
            binding.overlay.clear()
            if (appMode == AppMode.WALKING) provideWalkingGuidance(emptyList())
        }
    }

    override fun onDetect(boundingBoxes: List<BoundingBox>, inferenceTime: Long) {
        latestBoxes = boundingBoxes
        runOnUiThread {
            if (appMode == AppMode.IDLE) {
                binding.overlay.clear(); binding.inferenceTime.text = ""
                return@runOnUiThread
            }
            binding.inferenceTime.text = "${inferenceTime}ms"
            binding.overlay.setResults(boundingBoxes)
            if (appMode == AppMode.WALKING) provideWalkingGuidance(boundingBoxes)
        }
    }

    // ─────────────────────────────────────────────────────────────────────────
    // NLP narration
    // ─────────────────────────────────────────────────────────────────────────

    private fun triggerNarration(
        boxes: List<BoundingBox>,
        ocrTexts: List<String>,
        forceSpeak: Boolean = false
    ) {
        if (narratorBusy && !forceSpeak) return
        narratorBusy = true
        val objectLabels = boxes.map { it.clsName }
        val texts        = ocrTexts.toList()

        narratorBgExecutor.execute {
            try {
                val n = narrator
                val description = if (n != null && n.isReady) {
                    n.generateDescription(objectLabels, texts)
                } else {
                    SceneNarrator(applicationContext).buildFallbackDescription(objectLabels, texts)
                }
                runOnUiThread {
                    if (description.isNotBlank()) {
                        showGuidance(description, GuidanceLevel.IDLE)
                        speak(description, "NLP_DESC")
                    }
                }
            } catch (e: Exception) {
                Log.e(TAG, "Narration error: ${e.message}")
            } finally {
                narratorBusy = false
            }
        }
    }

    // ─────────────────────────────────────────────────────────────────────────
    // Walking guidance
    // ─────────────────────────────────────────────────────────────────────────

    private fun provideWalkingGuidance(boundingBoxes: List<BoundingBox>) {
        if (tts == null || !isTtsReady) return
        val now = System.currentTimeMillis()
        if (now - lastGuidanceTime < 1_500L) return
        lastGuidanceTime = now

        val depth = lastDepthMap
        val w = depthWidth; val h = depthHeight
        val seg = lastSegMap

        val threshClose     = 0.60f
        val threshVeryClose = 0.80f

        var guidance:  String?                   = null
        var direction: DirectionView.Direction   = DirectionView.Direction.FORWARD
        var level:     GuidanceLevel             = GuidanceLevel.SAFE

        if (depth != null && w > 0 && h > 0) {
            val center = sampleDepth(depth, w, h, 0.5f, 0.5f)

            if (center > threshVeryClose) {
                guidance = "Stop! Obstacle very close. Do not move."
                direction = DirectionView.Direction.STOP; level = GuidanceLevel.DANGER
                vibrateStop()
            }

            if (guidance == null) {
                val midY = ((h - 1) * 0.5f).toInt()
                val sX = ((w - 1) * 0.2f).toInt(); val eX = ((w - 1) * 0.8f).toInt()
                var cnt = 0
                for (x in sX..eX) { if (depth[midY * w + x] > threshClose) cnt++ }
                if (cnt > (eX - sX + 1) * 0.6f) {
                    val lD = sampleDepth(depth, w, h, 0.2f, 0.5f)
                    val rD = sampleDepth(depth, w, h, 0.8f, 0.5f)
                    if (lD < rD) { guidance = "Wall ahead. Turn left.";  direction = DirectionView.Direction.LEFT }
                    else         { guidance = "Wall ahead. Turn right."; direction = DirectionView.Direction.RIGHT }
                    level = GuidanceLevel.CAUTION; vibrateCaution()
                }
            }

            if (guidance == null) {
                val near = boundingBoxes.filter { it.cx in 0.35f..0.65f }.maxByOrNull { it.h }
                if (near != null && center > threshClose) {
                    val lbl = near.clsName
                    guidance = when {
                        lbl.contains("car", true) || lbl.contains("vehicle", true) -> "Warning! Vehicle very near ahead."
                        lbl.contains("person", true) -> "Person very close in front."
                        else -> "Warning! $lbl very close ahead."
                    }
                    direction = DirectionView.Direction.STOP; level = GuidanceLevel.DANGER; vibrateCaution()
                }
            }

            if (guidance == null && seg != null && sampleSeg(seg, 0.5f, 0.5f) == 15) {
                guidance = "Person directly ahead. Please go around."
                direction = DirectionView.Direction.STOP; level = GuidanceLevel.CAUTION
            }

            if (guidance == null) {
                val lD = sampleDepth(depth, w, h, 0.25f, 0.5f)
                val rD = sampleDepth(depth, w, h, 0.75f, 0.5f)
                val bY = ((h - 1) * 0.8f).toInt()
                val pS = ((w - 1) * 0.4f).toInt(); val pE = ((w - 1) * 0.6f).toInt()
                var sum = 0f; var n = 0
                for (x in pS..pE) { val idx = bY * w + x; if (idx in depth.indices) { sum += depth[idx]; n++ } }
                val avg = if (n > 0) sum / n else 0f

                var segObs = false; var segL = false; var segR = false
                if (seg != null) {
                    val sH = seg.size; val sW = if (sH > 0) seg[0].size else 0
                    if (sW > 0 && sH > 0) {
                        val byS = (0.85f * (sH - 1)).toInt()
                        val sxS = (0.35f * (sW - 1)).toInt(); val exS = (0.65f * (sW - 1)).toInt()
                        for (x in sxS..exS) { if (seg[byS][x] != 0) { segObs = true; break } }
                        val lC = seg[(0.8f*(sH-1)).toInt()][(0.2f*(sW-1)).toInt()]
                        val rC = seg[(0.8f*(sH-1)).toInt()][(0.8f*(sW-1)).toInt()]
                        if (lC != 0 && rC == 0) segR = true
                        if (rC != 0 && lC == 0) segL = true
                    }
                }

                when {
                    center > threshClose -> {
                        when {
                            segL -> { guidance = "Move left.";  direction = DirectionView.Direction.LEFT }
                            segR -> { guidance = "Move right."; direction = DirectionView.Direction.RIGHT }
                            else -> if (lD < rD) {
                                guidance = "Obstacle ahead. Move left.";  direction = DirectionView.Direction.LEFT
                            } else {
                                guidance = "Obstacle ahead. Move right."; direction = DirectionView.Direction.RIGHT
                            }
                        }
                        level = GuidanceLevel.CAUTION
                    }
                    avg > threshClose || segObs -> {
                        guidance = "Caution. Path partially blocked."
                        direction = DirectionView.Direction.STOP; level = GuidanceLevel.CAUTION
                    }
                    else -> {
                        guidance = "Path clear. Walk forward."
                        direction = DirectionView.Direction.FORWARD; level = GuidanceLevel.SAFE
                    }
                }
            }

        } else {
            if (boundingBoxes.isEmpty()) {
                guidance = "Path looks clear. Walk forward."
                direction = DirectionView.Direction.FORWARD; level = GuidanceLevel.SAFE
            } else {
                val wide   = boundingBoxes.filter { (it.x2-it.x1) > 0.8f && (it.y2-it.y1) > 0.6f }
                val centre = boundingBoxes.filter { it.cx in 0.33f..0.67f }
                when {
                    wide.isNotEmpty() -> {
                        val obj = wide.maxBy { it.h }
                        guidance = "Stop. ${obj.clsName} blocking the way. Turn left or right."
                        direction = DirectionView.Direction.STOP; level = GuidanceLevel.DANGER; vibrateStop()
                    }
                    centre.isNotEmpty() -> {
                        val obj = centre.maxBy { it.h }
                        val dir = if (obj.cx < 0.5f) "right" else "left"
                        guidance = "Stop. ${obj.clsName} ahead. Move $dir."
                        direction = if (dir == "left") DirectionView.Direction.LEFT else DirectionView.Direction.RIGHT
                        level = GuidanceLevel.CAUTION; vibrateCaution()
                    }
                    else -> {
                        val lO = boundingBoxes.filter { it.cx < 0.33f }
                        val rO = boundingBoxes.filter { it.cx > 0.67f }
                        when {
                            lO.isNotEmpty() && rO.isNotEmpty() -> {
                                guidance = "Objects on both sides. Walk carefully."
                                direction = DirectionView.Direction.FORWARD; level = GuidanceLevel.CAUTION
                            }
                            lO.isNotEmpty() -> {
                                guidance = "Clear on the right. Move slightly right."
                                direction = DirectionView.Direction.RIGHT; level = GuidanceLevel.CAUTION
                            }
                            rO.isNotEmpty() -> {
                                guidance = "Clear on the left. Move slightly left."
                                direction = DirectionView.Direction.LEFT; level = GuidanceLevel.CAUTION
                            }
                            else -> {
                                guidance = "Path looks clear. Walk forward."
                                direction = DirectionView.Direction.FORWARD; level = GuidanceLevel.SAFE
                            }
                        }
                    }
                }
            }
        }

        guidance?.let {
            showDirectionView(direction)
            showGuidance(it, level)
            speakGuidance(it)
        }
    }

    // ─────────────────────────────────────────────────────────────────────────
    // UI helpers
    // ─────────────────────────────────────────────────────────────────────────

    private fun updateNarratorStatusBadge(n: SceneNarrator) {
        val statusStr = if (n.modelFound) "NLP ✓" else "NLP (template)"
        binding.inferenceTime.text = statusStr
        uiHandler.postDelayed({ if (binding.inferenceTime.text == statusStr) binding.inferenceTime.text = "" }, 4_000)
    }

    private fun showGuidance(text: String, level: GuidanceLevel) {
        runOnUiThread {
            binding.guidanceText.visibility = View.VISIBLE
            binding.guidanceText.text = text
            binding.guidanceText.background = drawable(when (level) {
                GuidanceLevel.SAFE    -> R.drawable.bg_guidance_safe
                GuidanceLevel.CAUTION -> R.drawable.bg_guidance_caution
                GuidanceLevel.DANGER  -> R.drawable.bg_guidance_danger
                GuidanceLevel.IDLE    -> R.drawable.bg_guidance_default
            })
        }
    }

    private fun hideGuidance()      { runOnUiThread { binding.guidanceText.visibility = View.GONE } }

    private fun showDirectionView(dir: DirectionView.Direction) {
        runOnUiThread {
            binding.directionView.visibility = View.VISIBLE
            binding.directionView.setDirection(dir)
        }
    }
    private fun hideDirectionView() { runOnUiThread { binding.directionView.visibility = View.GONE } }

    private fun flashSpeakingDot() {
        runOnUiThread {
            binding.speakingDot.visibility = View.VISIBLE
            uiHandler.postDelayed({ binding.speakingDot.visibility = View.INVISIBLE }, 700)
        }
    }

    private fun drawable(res: Int) = ContextCompat.getDrawable(this, res)

    // ─────────────────────────────────────────────────────────────────────────
    // TTS
    // ─────────────────────────────────────────────────────────────────────────

    private fun speak(text: String, uttId: String) {
        if (!isTtsReady) { toast(getString(R.string.tts_not_ready)); return }
        flashSpeakingDot()
        tts?.speak(text, TextToSpeech.QUEUE_FLUSH, null, uttId)
    }

    private fun speakGuidance(text: String) {
        if (text == lastGuidanceText) return
        lastGuidanceText = text
        speak(text, "WALK_GUIDE")
    }

    // ─────────────────────────────────────────────────────────────────────────
    // Vibration
    // ─────────────────────────────────────────────────────────────────────────

    @Suppress("DEPRECATION")
    private fun vibrateStop() {
        vibrator?.let { v ->
            if (android.os.Build.VERSION.SDK_INT >= android.os.Build.VERSION_CODES.O)
                v.vibrate(VibrationEffect.createWaveform(longArrayOf(0, 200, 100, 200), -1))
            else v.vibrate(longArrayOf(0, 200, 100, 200), -1)
        }
    }

    @Suppress("DEPRECATION")
    private fun vibrateCaution() {
        vibrator?.let { v ->
            if (android.os.Build.VERSION.SDK_INT >= android.os.Build.VERSION_CODES.O)
                v.vibrate(VibrationEffect.createOneShot(120, VibrationEffect.DEFAULT_AMPLITUDE))
            else v.vibrate(120)
        }
    }

    // ─────────────────────────────────────────────────────────────────────────
    // Depth / segmentation sampling
    // ─────────────────────────────────────────────────────────────────────────

    private fun sampleDepth(d: FloatArray, w: Int, h: Int, xN: Float, yN: Float): Float {
        if (w <= 0 || h <= 0) return 0f
        val x = (xN.coerceIn(0f,1f) * (w-1)).toInt()
        val y = (yN.coerceIn(0f,1f) * (h-1)).toInt()
        val i = y * w + x
        return if (i in d.indices) d[i] else 0f
    }

    private fun sampleSeg(seg: Array<IntArray>, xN: Float, yN: Float): Int {
        val sh = seg.size; if (sh == 0) return 0
        val sw = seg[0].size; if (sw == 0) return 0
        val x = (xN.coerceIn(0f,1f) * (sw-1)).toInt()
        val y = (yN.coerceIn(0f,1f) * (sh-1)).toInt()
        return seg[y][x]
    }

    // ─────────────────────────────────────────────────────────────────────────
    // Permissions
    // ─────────────────────────────────────────────────────────────────────────

    private fun allPermissionsGranted() = REQUIRED_PERMISSIONS.all {
        ContextCompat.checkSelfPermission(baseContext, it) == PackageManager.PERMISSION_GRANTED
    }

    private val requestPermissionLauncher =
        registerForActivityResult(ActivityResultContracts.RequestMultiplePermissions()) {
            if (it[Manifest.permission.CAMERA] == true) startCamera()
        }

    private fun toast(msg: String) = Toast.makeText(this, msg, Toast.LENGTH_SHORT).show()

    companion object {
        private const val TAG = "VisionAI"
        private const val REQUEST_CODE_PERMISSIONS = 10
        private val REQUIRED_PERMISSIONS = arrayOf(Manifest.permission.CAMERA)
    }
}
