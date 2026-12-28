/*
 * Copyright 2025 Google LLC
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

package com.google.ai.edge.gallery

import android.app.Application
import android.os.Process
import android.system.Os
import android.util.Log
import com.google.ai.edge.gallery.data.DataStoreRepository
import com.google.ai.edge.gallery.notifications.NotificationScheduleManager
import com.google.ai.edge.gallery.services.tts.TtsMemoryTrimCallbacks
import com.google.ai.edge.gallery.ui.theme.ThemeSettings
import com.google.firebase.FirebaseApp
import dagger.hilt.android.HiltAndroidApp
import javax.inject.Inject

@HiltAndroidApp
class GalleryApplication : Application() {

  @Inject lateinit var dataStoreRepository: DataStoreRepository
  @Inject lateinit var notificationScheduleManager: NotificationScheduleManager
  @Inject lateinit var ttsMemoryTrimCallbacks: TtsMemoryTrimCallbacks

  override fun onCreate() {
    // androidx.pdf parses PDFs in an isolated service process, which also instantiates this
    // Application. Isolated processes have no access to storage or most system services (e.g.
    // Firebase initialization crashes there), so skip all app initialization in them.
    if (Process.isIsolated()) {
      return
    }
    super.onCreate()
    // Configure Hexagon cDSP search path for Qualcomm QNN HTP skel libraries (V73/V75/V79/V81).
    runCatching {
      val nativeLibDir = applicationInfo.nativeLibraryDir
      val existing = Os.getenv("ADSP_LIBRARY_PATH") ?: ""
      val adspPath =
        listOf(
            nativeLibDir,
            "/vendor/dsp/cdsp",
            "/vendor/lib/rfsa/adsp",
            "/system/lib/rfsa/adsp",
            existing,
          )
          .filter { it.isNotBlank() }
          .distinct()
          .joinToString(";")
      Os.setenv("ADSP_LIBRARY_PATH", adspPath, true)
      Log.i("GalleryApplication", "ADSP_LIBRARY_PATH=$adspPath")
    }.onFailure { e ->
      Log.w("GalleryApplication", "Failed to set ADSP_LIBRARY_PATH: ${e.message}")
    }
    registerComponentCallbacks(ttsMemoryTrimCallbacks)
    // Initialize the notification schedule manager to load the scheduled notifications from the
    // disk.
    notificationScheduleManager.initialize()

    // Load saved theme.
    ThemeSettings.themeOverride.value = dataStoreRepository.readTheme()

    FirebaseApp.initializeApp(this)
    firebaseAnalytics?.setAnalyticsCollectionEnabled(dataStoreRepository.readFirebaseAnalytics())
  }
}
