plugins {
    id("com.android.application")
    id("org.jetbrains.kotlin.android")
}

android {
    namespace = "com.sally.assistant"
    compileSdk = 35

    defaultConfig {
        applicationId = "com.sally.assistant"
        minSdk = 30
        // Android 11 = the A70's version. Keeps background/foreground-service rules simple.
        targetSdk = 30
        versionCode = 1
        versionName = "0.1"
        ndk { abiFilters += "arm64-v8a" }
    }

    buildTypes {
        release { isMinifyEnabled = false }
    }
    compileOptions {
        sourceCompatibility = JavaVersion.VERSION_17
        targetCompatibility = JavaVersion.VERSION_17
    }
    kotlinOptions { jvmTarget = "17" }

    // llama-server is shipped as "libllamaserver.so" so Android unpacks it to an executable
    // folder (nativeLibraryDir). That needs the old-style "extract native libs" packaging.
    packaging { jniLibs { useLegacyPackaging = true } }

    lint { abortOnError = false; checkReleaseBuilds = false }
    // PC-side tests of the request parser: Android calls return empty values instead of crashing.
    testOptions { unitTests.isReturnDefaultValues = true }
}

dependencies {
    // Plain Android views, threads and HttpURLConnection, plus ML Kit's text reader.
    // Reading words in screenshots, fully offline (the ~4 MB model is inside the app). User OK'd the download.
    implementation("com.google.mlkit:text-recognition:16.0.1")
    testImplementation("junit:junit:4.13.2")   // PC-side tests only, not in the app
}
