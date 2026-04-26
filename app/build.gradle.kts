plugins {
    id("com.android.application")
    id("org.jetbrains.kotlin.android")
}

android {
    namespace = "com.rahul.yolov8tflite"
    compileSdk = 34

    defaultConfig {
        applicationId = "com.rahul.yolov8tflite"
        minSdk = 26
        targetSdk = 34
        versionCode = 1
        versionName = "1.0"
        testInstrumentationRunner = "androidx.test.runner.AndroidJUnitRunner"
    }

    buildTypes {
        release {
            isMinifyEnabled = false
            proguardFiles(
                getDefaultProguardFile("proguard-android-optimize.txt"),
                "proguard-rules.pro"
            )
        }
    }

    compileOptions {
        sourceCompatibility = JavaVersion.VERSION_17
        targetCompatibility = JavaVersion.VERSION_17
    }
    kotlinOptions {
        jvmTarget = "17"
    }

    buildFeatures {
        viewBinding = true
    }

    // ── Prevent AAPT from compressing ML model files ──────────────────────────
    // Large model files must NOT be compressed in the APK so the ONNX runtime
    // can memory-map them directly from the filesystem.
    androidResources {
        noCompress += listOf("onnx", "tflite", "bin", "json", "txt")
    }

    packaging {
        // Keep only one ABI to reduce APK size during development
        // Remove this block for a production release targeting all devices
        jniLibs {
            pickFirsts += listOf("**/*.so")
        }
    }
}

dependencies {
    implementation("androidx.core:core-ktx:1.13.0")
    implementation("androidx.appcompat:appcompat:1.6.1")
    implementation("com.google.android.material:material:1.11.0")
    implementation("androidx.constraintlayout:constraintlayout:2.1.4")

    // ── Camera ────────────────────────────────────────────────────────────────
    val cameraxVersion = "1.4.0-alpha04"
    implementation("androidx.camera:camera-camera2:$cameraxVersion")
    implementation("androidx.camera:camera-lifecycle:$cameraxVersion")
    implementation("androidx.camera:camera-view:$cameraxVersion")

    // ── TensorFlow Lite (object detection, depth, segmentation) ──────────────
    implementation("org.tensorflow:tensorflow-lite:2.16.1")
    implementation("org.tensorflow:tensorflow-lite-support:0.4.4")
    implementation("org.tensorflow:tensorflow-lite-api:2.16.1")
    implementation("org.tensorflow:tensorflow-lite-select-tf-ops:2.16.1")

    // ── ML Kit OCR — on-device, fully offline ─────────────────────────────────
    implementation("com.google.android.gms:play-services-mlkit-text-recognition:19.0.1")
    implementation("com.google.mlkit:text-recognition:16.0.1")

    // ── ML Kit Face Detection — on-device, fully offline ─────────────────────
    implementation("com.google.mlkit:face-detection:16.1.5")

    // ── ONNX Runtime for Android — offline DistilGPT2 inference ──────────────
    // INT8-quantised DistilGPT2 (~82 MB) runs comfortably on NNAPI / CPU.
    implementation("com.microsoft.onnxruntime:onnxruntime-android:1.17.3")

    // ── Test ──────────────────────────────────────────────────────────────────
    testImplementation("junit:junit:4.13.2")
    androidTestImplementation("androidx.test.ext:junit:1.1.5")
    androidTestImplementation("androidx.test.espresso:espresso-core:3.5.1")
}
