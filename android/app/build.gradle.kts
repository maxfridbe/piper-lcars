import java.util.Properties

plugins {
    id("com.android.application")
    id("org.jetbrains.kotlin.android")
}

val lcarsKeystoreFile = System.getenv("LCARS_KEYSTORE_FILE")
val lcarsKeystorePropsFile = System.getenv("LCARS_KEYSTORE_PROPERTIES")
val lcarsKeystoreProps = Properties().apply {
    if (!lcarsKeystorePropsFile.isNullOrBlank()) {
        val f = file(lcarsKeystorePropsFile)
        if (f.exists()) {
            f.inputStream().use { load(it) }
        }
    }
}

android {
    namespace = "com.lcars.tts"
    compileSdk = 35

    defaultConfig {
        applicationId = "com.lcars.tts"
        minSdk = 26
        targetSdk = 35
        versionCode = System.getenv("LCARS_VERSION_CODE")?.toIntOrNull() ?: 26122101
        versionName = System.getenv("LCARS_VERSION_NAME") ?: "26.1221.01"

        ndk {
            abiFilters += listOf("arm64-v8a")
        }
    }

    signingConfigs {
        if (!lcarsKeystoreFile.isNullOrBlank() && file(lcarsKeystoreFile).exists()) {
            create("release") {
                storeFile = file(lcarsKeystoreFile)
                storePassword = lcarsKeystoreProps.getProperty("storePassword") ?: "android"
                keyAlias = lcarsKeystoreProps.getProperty("keyAlias") ?: "androidbase"
                keyPassword = lcarsKeystoreProps.getProperty("keyPassword") ?: "android"
            }
        }
    }

    buildTypes {
        release {
            isMinifyEnabled = false
            signingConfig = signingConfigs.findByName("release") ?: signingConfigs.getByName("debug")
        }
    }

    compileOptions {
        sourceCompatibility = JavaVersion.VERSION_17
        targetCompatibility = JavaVersion.VERSION_17
    }

    kotlinOptions {
        jvmTarget = "17"
    }

    packaging {
        jniLibs {
            useLegacyPackaging = true
        }
        resources {
            excludes += listOf(
                "META-INF/DEPENDENCIES",
                "META-INF/LICENSE",
                "META-INF/LICENSE.txt",
                "META-INF/NOTICE",
                "META-INF/NOTICE.txt",
            )
        }
    }
}

dependencies {
    implementation("androidx.core:core-ktx:1.15.0")
    implementation("androidx.media:media:1.7.0")
    implementation("com.tom-roush:pdfbox-android:2.0.27.0")
    implementation("org.jsoup:jsoup:1.18.3")
}
