package com.google.ai.edge.gallery.api

import android.app.Notification
import android.app.NotificationChannel
import android.app.NotificationManager
import android.app.PendingIntent
import android.app.Service
import android.content.Context
import android.content.Intent
import android.content.pm.ServiceInfo
import android.net.wifi.WifiManager
import android.os.Build
import android.os.IBinder
import android.os.PowerManager
import android.util.Log
import com.google.ai.edge.gallery.MainActivity

class LanApiService : Service() {

  private var server: LanApiServer? = null
  private var wakeLock: PowerManager.WakeLock? = null
  private var wifiLock: WifiManager.WifiLock? = null

  override fun onBind(intent: Intent?): IBinder? = null

  override fun onStartCommand(intent: Intent?, flags: Int, startId: Int): Int {
    when (intent?.action) {
      ACTION_STOP -> {
        shutdown()
        return START_NOT_STICKY
      }
      ACTION_UNLOAD -> {
        Thread({ server?.unloadEngine() }, "gallery-api-unload").start()
        return START_STICKY
      }
    }
    if (server != null) return START_STICKY

    createChannel()
    startForegroundCompat(buildNotification("Starting LAN API..."))
    acquireLocks()

    val s = LanApiServer(applicationContext, LanApiServer.DEFAULT_PORT) { statusText ->
      notify(buildNotification(statusText))
    }
    try {
      s.start()
      server = s
      running = true
      // Pre-load default Gemma 4 model on GPU in background so the first request has zero cold-start lag
      s.warmupAsync()
    } catch (e: Exception) {
      Log.e(TAG, "Failed to start LAN API server", e)
      releaseLocks()
      running = false
      stopForeground(STOP_FOREGROUND_REMOVE)
      stopSelf()
      return START_NOT_STICKY
    }
    return START_STICKY
  }

  override fun onDestroy() {
    shutdown()
    super.onDestroy()
  }

  private fun startForegroundCompat(notification: Notification) {
    if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.UPSIDE_DOWN_CAKE) {
      startForeground(NOTIF_ID, notification, ServiceInfo.FOREGROUND_SERVICE_TYPE_SPECIAL_USE)
    } else {
      startForeground(NOTIF_ID, notification)
    }
  }

  private fun acquireLocks() {
    runCatching {
      val pm = getSystemService(PowerManager::class.java)
      if (pm != null && wakeLock == null) {
        wakeLock = pm.newWakeLock(PowerManager.PARTIAL_WAKE_LOCK, "$packageName:LanApiWakeLock").apply {
          setReferenceCounted(false)
          acquire()
        }
      }
    }.onFailure { e -> Log.w(TAG, "Could not acquire WakeLock: ${e.message}") }

    runCatching {
      val wm = applicationContext.getSystemService(WifiManager::class.java)
      if (wm != null && wifiLock == null) {
        wifiLock = wm.createWifiLock(WifiManager.WIFI_MODE_FULL_LOW_LATENCY, "$packageName:LanApiWifiLock").apply {
          setReferenceCounted(false)
          acquire()
        }
      }
    }.onFailure { e -> Log.w(TAG, "Could not acquire WifiLock: ${e.message}") }
  }

  private fun releaseLocks() {
    runCatching {
      wakeLock?.let { if (it.isHeld) it.release() }
    }
    wakeLock = null
    runCatching {
      wifiLock?.let { if (it.isHeld) it.release() }
    }
    wifiLock = null
  }

  private fun shutdown() {
    runCatching { server?.stop() }
    server = null
    releaseLocks()
    running = false
    stopForeground(STOP_FOREGROUND_REMOVE)
    stopSelf()
  }

  private fun buildNotification(text: String): Notification {
    val openIntent = PendingIntent.getActivity(
      this,
      0,
      Intent(this, MainActivity::class.java),
      PendingIntent.FLAG_IMMUTABLE or PendingIntent.FLAG_UPDATE_CURRENT,
    )
    val unloadIntent = PendingIntent.getService(
      this,
      1,
      Intent(this, LanApiService::class.java).setAction(ACTION_UNLOAD),
      PendingIntent.FLAG_IMMUTABLE or PendingIntent.FLAG_UPDATE_CURRENT,
    )
    val stopIntent = PendingIntent.getService(
      this,
      2,
      Intent(this, LanApiService::class.java).setAction(ACTION_STOP),
      PendingIntent.FLAG_IMMUTABLE or PendingIntent.FLAG_UPDATE_CURRENT,
    )
    return Notification.Builder(this, CHANNEL_ID)
      .setSmallIcon(android.R.drawable.stat_sys_data_bluetooth)
      .setContentTitle("AI Edge Gallery LAN API")
      .setContentText(text)
      .setOngoing(true)
      .setContentIntent(openIntent)
      .addAction(Notification.Action.Builder(null, "Unload GPU", unloadIntent).build())
      .addAction(Notification.Action.Builder(null, "Stop", stopIntent).build())
      .build()
  }

  private fun notify(n: Notification) {
    getSystemService(NotificationManager::class.java).notify(NOTIF_ID, n)
  }

  private fun createChannel() {
    if (Build.VERSION.SDK_INT < Build.VERSION_CODES.O) return
    val ch = NotificationChannel(
      CHANNEL_ID,
      "Local OpenAI LAN API",
      NotificationManager.IMPORTANCE_LOW,
    )
    ch.description = "Runs an OpenAI-compatible HTTP server on port 8770"
    getSystemService(NotificationManager::class.java).createNotificationChannel(ch)
  }

  companion object {
    private const val TAG = "GalleryLanApiService"
    private const val CHANNEL_ID = "gallery_lan_api"
    private const val NOTIF_ID = 2048
    private const val ACTION_STOP = "com.google.ai.edge.gallery.STOP_LAN_API"
    private const val ACTION_UNLOAD = "com.google.ai.edge.gallery.UNLOAD_LAN_API"

    @Volatile var running: Boolean = false
      private set

    fun start(ctx: Context) {
      if (running) return
      runCatching {
        ctx.startForegroundService(Intent(ctx, LanApiService::class.java))
      }.onFailure { e ->
        Log.w(TAG, "Could not start LanApiService: ${e.message}")
      }
    }
  }
}
