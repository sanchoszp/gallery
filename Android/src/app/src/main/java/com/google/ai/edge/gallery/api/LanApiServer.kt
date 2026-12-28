package com.google.ai.edge.gallery.api

import android.app.ActivityManager
import android.content.Context
import android.content.Intent
import android.content.IntentFilter
import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.media.AudioAttributes
import android.media.AudioFormat
import android.media.AudioTrack
import android.media.MediaPlayer
import android.os.BatteryManager
import android.os.Build
import android.os.PowerManager
import android.util.Base64
import android.util.Log
import com.google.ai.edge.gallery.common.ImageUtils
import com.google.ai.edge.litertlm.ActivationDataType
import com.google.ai.edge.litertlm.Backend
import com.google.ai.edge.litertlm.Content
import com.google.ai.edge.litertlm.Contents
import com.google.ai.edge.litertlm.Conversation
import com.google.ai.edge.litertlm.ConversationConfig
import com.google.ai.edge.litertlm.Engine
import com.google.ai.edge.litertlm.EngineConfig
import com.google.ai.edge.litertlm.ExperimentalApi
import com.google.ai.edge.litertlm.ExperimentalFlags
import com.google.ai.edge.litertlm.Message
import com.google.ai.edge.litertlm.MessageCallback
import com.google.ai.edge.litertlm.ModelInfo
import com.google.ai.edge.litertlm.SamplerConfig
import com.google.ai.edge.litertlm.ThinkingConfig
import java.io.BufferedInputStream
import java.io.ByteArrayOutputStream
import java.io.File
import java.io.FileOutputStream
import java.io.IOException
import java.io.OutputStream
import java.net.InetAddress
import java.net.InetSocketAddress
import java.net.NetworkInterface
import java.net.ServerSocket
import java.net.Socket
import java.net.SocketTimeoutException
import java.util.Locale
import java.util.UUID
import java.util.concurrent.ArrayBlockingQueue
import java.util.concurrent.CancellationException
import java.util.concurrent.CountDownLatch
import java.util.concurrent.Executors
import java.util.concurrent.ThreadPoolExecutor
import java.util.concurrent.TimeUnit
import java.util.concurrent.atomic.AtomicBoolean
import java.util.concurrent.atomic.AtomicLong
import java.util.concurrent.atomic.AtomicReference
import org.json.JSONArray
import org.json.JSONObject

/**
 * High-performance OpenAI-compatible Multimodal LAN HTTP API server (port 8770) running LiteRT-LM on Adreno GPU.
 *
 * v7-sophia-turbo optimizations:
 *   - Protected KV-Cache Session Reuse: ephemeral/bg_worker requests never evict active chat KV-cache
 *   - 12K/16K Context Window support (12288 -> 8192 automatic GPU fallback; STT never shrinks context)
 *   - True OpenAI-compatible SSE Streaming (stream: true) via LiteRT-LM sendMessageAsync
 *   - Instant Barge-In Cancellation: POST /v1/sessions/cancel (cancelProcess) + POST /v1/audio/stop
 *   - HTTP/1.1 Keep-Alive + TCP_NODELAY for zero-overhead LAN connection pooling
 *   - Fast Vision Pipeline: inSampleSize pre-downsampling + uncompressed TGA (ImageUtils.encodeTga)
 *   - Async Startup Warmup (POST /warmup + auto-warmup on service start)
 *   - Live Telemetry in /health: KV-cache hit/miss, TTFT, battery, thermal status, free RAM
 */
class LanApiServer(
  private val ctx: Context,
  private val port: Int = DEFAULT_PORT,
  private val onStatus: (String) -> Unit = {},
) {
  private var serverSocket: ServerSocket? = null
  private val running = AtomicBoolean(false)

  // Dynamic worker pool so idle HTTP Keep-Alive sockets never starve /health, /cancel, or /audio/*
  private val workers = ThreadPoolExecutor(
    4,
    32,
    60L,
    TimeUnit.SECONDS,
    ArrayBlockingQueue(64),
    { r -> Thread(r, "gallery-api-worker").apply { isDaemon = true } },
    ThreadPoolExecutor.CallerRunsPolicy(),
  )

  // Dedicated single-thread FIFO voice queue with instant epoch-based barge-in cancellation
  private val voiceExecutor = Executors.newSingleThreadExecutor { r ->
    Thread(r, "gallery-voice-queue").apply { isDaemon = true }
  }
  private val voiceEpoch = AtomicLong(0L)
  @Volatile private var activeVoiceTrack: AudioTrack? = null

  // Native Android Audio Speaker: Voice (AudioTrack) + Music (MediaPlayer) with auto-ducking
  private val voiceLock = Any()
  private val musicLock = Any()
  @Volatile private var musicPlayer: MediaPlayer? = null
  @Volatile private var musicVolume: Float = 0.70f
  @Volatile private var musicPaused: Boolean = false
  @Volatile private var voicePlayingCount: Int = 0

  private val engineLock = Any()
  private var activeEngine: Engine? = null
  @Volatile private var activeModelPath: String? = null
  @Volatile private var activeModelName: String? = null
  @Volatile private var activeBackendName: String = "gpu"
  @Volatile private var activeSpeculative: Boolean = false
  @Volatile private var activeActivationType: String = "default"
  @Volatile private var activeVision: Boolean = false
  @Volatile private var activeAudio: Boolean = false
  @Volatile private var activeMaxImages: Int = 0
  @Volatile private var activeMaxTokens: Int = 0
  @Volatile private var lastInitError: String? = null

  // Active in-flight conversation reference for lock-free barge-in cancellation
  @Volatile private var inFlightConv: Conversation? = null
  @Volatile private var inFlightCancelled: Boolean = false

  // Warm KV-cache conversation reuse for low-latency multi-turn chat
  private var cachedConv: Conversation? = null
  @Volatile private var cachedSessionId: String? = null
  private var cachedSessionSig: String? = null
  @Volatile private var cachedTurnCount: Int = 0

  // Lightweight live telemetry
  private val kvCacheHits = AtomicLong(0L)
  private val kvCacheMisses = AtomicLong(0L)
  private val totalChatRequests = AtomicLong(0L)
  private val lastTtftMs = AtomicLong(0L)
  private val lastElapsedMs = AtomicLong(0L)
  @Volatile private var lastPrefillTokens: Int = 0
  @Volatile private var lastDecodeTokens: Int = 0
  @Volatile private var lastPrefillTps: Double = 0.0
  @Volatile private var lastDecodeTps: Double = 0.0

  fun start(): Int {
    val s = ServerSocket()
    s.reuseAddress = true
    s.bind(InetSocketAddress(InetAddress.getByName("0.0.0.0"), port), 32)
    serverSocket = s
    running.set(true)
    Thread({ acceptLoop(s) }, "gallery-api-accept").apply { isDaemon = true }.start()
    val url = lanUrl()
    Log.i(TAG, "LAN OpenAI API ($API_VERSION) listening on $url")
    onStatus(url)
    return s.localPort
  }

  fun warmupAsync(
    requestedModel: String? = null,
    maxNumTokens: Int = DEFAULT_CONTEXT_TOKENS,
    activationPref: String? = null,
  ) {
    Thread({
      try {
        val modelFile = pickModelFile(requestedModel)
        if (modelFile == null) {
          Log.i(TAG, "Warmup skipped: no downloaded .litertlm/.task model found")
          return@Thread
        }
        val t0 = System.currentTimeMillis()
        synchronized(engineLock) {
          getOrLoadEngine(modelFile, useCpu = false, maxNumTokens = maxNumTokens, activationPref = activationPref)
        }
        val dt = System.currentTimeMillis() - t0
        Log.i(TAG, "Warmup complete: ${modelFile.name} ready in ${dt}ms (ctx=$activeMaxTokens, spec=$activeSpeculative)")
        onStatus("${lanUrl()} • Ready (${modelFile.name})")
      } catch (e: Exception) {
        Log.w(TAG, "Warmup failed: ${e.message}")
      }
    }, "gallery-api-warmup").apply { isDaemon = true }.start()
  }

  fun stop() {
    running.set(false)
    cancelInFlight()
    stopVoicePlayback()
    stopMusicPlayback()
    runCatching { serverSocket?.close() }
    serverSocket = null
    workers.shutdownNow()
    voiceExecutor.shutdownNow()
    unloadEngine()
  }

  fun cancelInFlight(): Boolean {
    val conv = inFlightConv ?: return false
    inFlightCancelled = true
    return runCatching {
      conv.cancelProcess()
      Log.i(TAG, "Cancelled in-flight LiteRT-LM inference")
      true
    }.getOrDefault(false)
  }

  private fun clearCachedSessionLocked() {
    runCatching { cachedConv?.close() }
    cachedConv = null
    cachedSessionId = null
    cachedSessionSig = null
    cachedTurnCount = 0
  }

  fun resetSession() {
    synchronized(engineLock) {
      clearCachedSessionLocked()
      Log.i(TAG, "Cached KV-cache session cleared")
    }
  }

  fun unloadEngine() {
    cancelInFlight()
    synchronized(engineLock) {
      clearCachedSessionLocked()
      runCatching { activeEngine?.close() }
      activeEngine = null
      activeModelPath = null
      activeModelName = null
      activeVision = false
      activeAudio = false
      activeMaxImages = 0
      activeMaxTokens = 0
      activeSpeculative = false
      activeActivationType = "default"
      Log.i(TAG, "LiteRT-LM Engine unloaded (RAM/GPU freed)")
    }
  }

  fun lanUrl(): String {
    val ip = detectLanIp() ?: "127.0.0.1"
    return "http://$ip:$port"
  }

  private fun discoverModels(): List<File> {
    val roots = listOfNotNull(
      ctx.getExternalFilesDir(null),
      ctx.filesDir,
    )
    val found = ArrayList<File>()
    for (root in roots) {
      if (!root.exists()) continue
      root.walkTopDown()
        .maxDepth(6)
        .filter { f ->
          f.isFile &&
            f.length() > 10_000_000L &&
            (f.name.endsWith(".litertlm", ignoreCase = true) ||
              f.name.endsWith(".task", ignoreCase = true))
        }
        .forEach { found.add(it) }
    }
    return found.distinctBy { it.absolutePath }.sortedBy { it.name.lowercase(Locale.US) }
  }

  private fun pickModelFile(requested: String?): File? {
    val models = discoverModels()
    if (models.isEmpty()) return null
    val q = requested?.trim()?.lowercase(Locale.US).orEmpty()
    if (q.isNotEmpty() && q != "default" && q != "auto") {
      models.firstOrNull { it.name.lowercase(Locale.US) == q }?.let { return it }
      models.firstOrNull { it.name.lowercase(Locale.US).contains(q) }?.let { return it }
      val normQ = q.replace("_", "-")
      models.firstOrNull { it.name.lowercase(Locale.US).replace("_", "-").contains(normQ) }
        ?.let { return it }
    }
    return models.firstOrNull { it.name.lowercase(Locale.US).contains("gemma-4-e4b") }
      ?: models.firstOrNull { it.name.lowercase(Locale.US).contains("e4b") }
      ?: models.firstOrNull { it.name.lowercase(Locale.US).contains("gemma-4") }
      ?: models.firstOrNull { it.name.endsWith(".litertlm", ignoreCase = true) }
      ?: models.first()
  }

  private data class InitAttempt(
    val label: String,
    val mainBackend: Backend,
    val backendName: String,
    val vision: Backend?,
    val audio: Backend?,
    val maxImages: Int?,
    val actType: ActivationDataType?,
    val actLabel: String,
  )

  @OptIn(ExperimentalApi::class)
  private fun getOrLoadEngine(
    modelFile: File,
    useCpu: Boolean,
    maxNumTokens: Int,
    activationPref: String? = null,
  ): Engine {
    val modelLow = modelFile.name.lowercase(Locale.US)
    val normAct = activationPref?.trim()?.lowercase(Locale.US)?.takeIf { it.isNotEmpty() }
    val preferNpu = !useCpu && (
      normAct == "npu" ||
      modelLow.contains("npu") ||
      modelLow.contains("qnn") ||
      modelLow.contains("sm8550") ||
      modelLow.contains("sm8650") ||
      modelLow.contains("sm8750") ||
      modelLow.contains("sm8850") ||
      modelLow.contains("qualcomm") ||
      modelLow.contains("htp")
    )
    val wantBackend = when {
      useCpu -> "cpu"
      preferNpu -> "npu"
      else -> "gpu"
    }
    val wantFp32 = normAct == "fp32" || normAct == "float32"
    val wantFp16 = normAct == "fp16" || normAct == "float16" || normAct == "default"
    val activationMatches = when {
      useCpu || preferNpu -> true
      wantFp32 -> activeActivationType == "float32"
      wantFp16 -> activeActivationType != "float32"
      else -> true
    }
    if (
      activeEngine != null &&
      activeModelPath == modelFile.absolutePath &&
      activeBackendName == wantBackend &&
      activationMatches
    ) {
      return activeEngine!!
    }
    clearCachedSessionLocked()
    runCatching { activeEngine?.close() }
    activeEngine = null
    activeModelPath = null
    activeModelName = null
    activeSpeculative = false
    activeVision = false
    activeAudio = false
    activeMaxImages = 0
    activeMaxTokens = 0

    val supportsSpeculative = try {
      ModelInfo.from(modelFile.absolutePath).use { info ->
        info is ModelInfo.Llm && info.hasSpeculativeDecodingSupport()
      }
    } catch (_: Exception) {
      false
    }

    val cacheDir = ctx.getExternalFilesDir(null)?.absolutePath ?: ctx.cacheDir.absolutePath
    val nativeLibDir = ctx.applicationInfo.nativeLibraryDir

    // For AOT Qualcomm NPU models (e.g. ctx4096), compiled KV-cache length is fixed;
    // passing maxNumTokens > compiled cache fails NPU init.
    val explicitCtxMatch = Regex("ctx(\\d{4,5})").find(modelLow)
    val explicitCtx = explicitCtxMatch?.groupValues?.getOrNull(1)?.toIntOrNull()
    val desiredTokens = when {
      explicitCtx != null -> explicitCtx.coerceIn(MIN_CONTEXT_TOKENS, MAX_CONTEXT_TOKENS)
      preferNpu -> maxNumTokens.coerceIn(MIN_CONTEXT_TOKENS, 4096)
      else -> maxOf(maxNumTokens, 8192).coerceIn(MIN_CONTEXT_TOKENS, MAX_CONTEXT_TOKENS)
    }
    val contextLadder = when {
      explicitCtx != null -> listOf(desiredTokens)
      preferNpu -> listOf(desiredTokens, 4096).distinct()
      desiredTokens > 8192 -> listOf(desiredTokens, 8192)
      else -> listOf(desiredTokens)
    }

    val gpuAttempts = if (wantFp32) {
      listOf(
        InitAttempt("gpu+vision+audio+fp32", Backend.GPU(), "gpu", Backend.GPU(), Backend.CPU(), 4, ActivationDataType.FLOAT32, "float32"),
        InitAttempt("gpu+vision+audio+fp16", Backend.GPU(), "gpu", Backend.GPU(), Backend.CPU(), 4, null, "default(fp16)"),
        InitAttempt("gpu+vision+fp32", Backend.GPU(), "gpu", Backend.GPU(), null, 4, ActivationDataType.FLOAT32, "float32"),
        InitAttempt("gpu+vision+fp16", Backend.GPU(), "gpu", Backend.GPU(), null, 4, null, "default(fp16)"),
        InitAttempt("gpu+text+fp32", Backend.GPU(), "gpu", null, null, null, ActivationDataType.FLOAT32, "float32"),
        InitAttempt("gpu+text+fp16", Backend.GPU(), "gpu", null, null, null, null, "default(fp16)"),
      )
    } else {
      listOf(
        InitAttempt("gpu+vision+audio+fp16", Backend.GPU(), "gpu", Backend.GPU(), Backend.CPU(), 4, null, "default(fp16)"),
        InitAttempt("gpu+vision+audio+fp32", Backend.GPU(), "gpu", Backend.GPU(), Backend.CPU(), 4, ActivationDataType.FLOAT32, "float32"),
        InitAttempt("gpu+vision+fp16", Backend.GPU(), "gpu", Backend.GPU(), null, 4, null, "default(fp16)"),
        InitAttempt("gpu+vision+fp32", Backend.GPU(), "gpu", Backend.GPU(), null, 4, ActivationDataType.FLOAT32, "float32"),
        InitAttempt("gpu+text+fp16", Backend.GPU(), "gpu", null, null, null, null, "default(fp16)"),
        InitAttempt("gpu+text+fp32", Backend.GPU(), "gpu", null, null, null, ActivationDataType.FLOAT32, "float32"),
      )
    }

    val attempts = when {
      useCpu -> listOf(
        InitAttempt("cpu+vision+audio", Backend.CPU(), "cpu", Backend.CPU(), Backend.CPU(), 4, null, "default"),
        InitAttempt("cpu+text", Backend.CPU(), "cpu", null, null, null, null, "default"),
      )
      preferNpu -> {
        val npu = Backend.NPU(nativeLibraryDir = nativeLibDir)
        listOf(
          InitAttempt("npu+vision(gpu)+audio", npu, "npu", Backend.GPU(), Backend.CPU(), 4, null, "npu"),
          InitAttempt("npu+vision(npu)+audio", npu, "npu", npu, Backend.CPU(), 4, null, "npu"),
          InitAttempt("npu+vision(gpu)", npu, "npu", Backend.GPU(), null, 4, null, "npu"),
          InitAttempt("npu+text", npu, "npu", null, null, null, null, "npu"),
        )
      }
      else -> gpuAttempts
    }

    var lastErr: Exception? = null
    for (ctxTokens in contextLadder) {
      for (a in attempts) {
        try {
          Log.i(TAG, "Trying ${modelFile.name} [${a.label}] (maxNumTokens=$ctxTokens, speculative=$supportsSpeculative)...")
          val cfg = EngineConfig(
            modelPath = modelFile.absolutePath,
            backend = a.mainBackend,
            visionBackend = a.vision,
            audioBackend = a.audio,
            maxNumTokens = ctxTokens,
            maxNumImages = a.maxImages,
            cacheDir = cacheDir,
            activationDataType = a.actType,
          )
          ExperimentalFlags.enableBenchmark = true
          ExperimentalFlags.enableSpeculativeDecoding = supportsSpeculative
          val e = Engine(cfg)
          try {
            e.initialize()
            // LiteRT-LM validates missing vision/audio subgraphs (e.g. tf_lite_audio_encoder_hw)
            // lazily on createConversation(), not during initialize(). Probe once here so models
            // without audio/vision automatically fall back to vision-only or text-only attempts.
            if (a.vision != null || a.audio != null) {
              e.createConversation(ConversationConfig()).close()
            }
          } catch (initEx: Exception) {
            runCatching { e.close() }
            throw initEx
          } finally {
            ExperimentalFlags.enableSpeculativeDecoding = false
            ExperimentalFlags.enableBenchmark = false
          }

          activeEngine = e
          activeModelPath = modelFile.absolutePath
          activeModelName = modelFile.name
          activeBackendName = a.backendName
          activeSpeculative = supportsSpeculative
          activeActivationType = a.actLabel
          activeVision = a.vision != null
          activeAudio = a.audio != null
          activeMaxImages = a.maxImages ?: 0
          activeMaxTokens = ctxTokens
          lastInitError = null
          Log.i(
            TAG,
            "Loaded ${modelFile.name} [${a.label}] (ctx=$ctxTokens, vision=$activeVision, audio=$activeAudio, activation=$activeActivationType, speculative=$activeSpeculative)",
          )
          return e
        } catch (e: Exception) {
          lastErr = e
          lastInitError = "[${a.label} @ $ctxTokens] ${e.message}"
          Log.w(TAG, "Init [${a.label} @ $ctxTokens] failed: ${e.message}")
        }
      }
    }

    throw lastErr ?: IllegalStateException("Failed to initialize LiteRT-LM Engine")
  }

  private fun acceptLoop(s: ServerSocket) {
    while (running.get()) {
      val client = try {
        s.accept()
      } catch (_: Exception) {
        break
      }
      workers.execute {
        try {
          client.tcpNoDelay = true
          handleClient(client)
        } catch (_: SocketTimeoutException) {
          // Normal idle Keep-Alive timeout
        } catch (e: Exception) {
          Log.w(TAG, "Client error: ${e.message}")
        } finally {
          runCatching { client.close() }
        }
      }
    }
  }

  private fun readAsciiLine(inp: BufferedInputStream): String? {
    val buf = ByteArrayOutputStream(128)
    while (true) {
      val b = inp.read()
      if (b == -1) return if (buf.size() == 0) null else buf.toString("ISO-8859-1")
      if (b == '\n'.code) {
        val arr = buf.toByteArray()
        val len = if (arr.isNotEmpty() && arr[arr.size - 1] == '\r'.code.toByte()) arr.size - 1 else arr.size
        return String(arr, 0, len, Charsets.ISO_8859_1)
      }
      buf.write(b)
      if (buf.size() > 16384) return null
    }
  }

  private fun readBody(inp: BufferedInputStream, contentLength: Long): ByteArray {
    if (contentLength <= 0L) return ByteArray(0)
    val maxBytes = 128L * 1024L * 1024L
    val toRead = minOf(contentLength, maxBytes).toInt()
    val out = ByteArray(toRead)
    var offset = 0
    while (offset < toRead) {
      val n = inp.read(out, offset, toRead - offset)
      if (n <= 0) break
      offset += n
    }
    return if (offset == toRead) out else out.copyOf(offset)
  }

  private fun writeJson(
    out: OutputStream,
    status: Int,
    reason: String,
    json: String,
    keepAlive: Boolean = false,
  ) {
    val bytes = json.toByteArray(Charsets.UTF_8)
    val connHdr = if (keepAlive) {
      "Connection: keep-alive\r\nKeep-Alive: timeout=30, max=100\r\n"
    } else {
      "Connection: close\r\n"
    }
    val hdr = "HTTP/1.1 $status $reason\r\n" +
      "Content-Type: application/json; charset=utf-8\r\n" +
      "Access-Control-Allow-Origin: *\r\n" +
      "Content-Length: ${bytes.size}\r\n" +
      connHdr + "\r\n"
    out.write(hdr.toByteArray(Charsets.ISO_8859_1))
    out.write(bytes)
    out.flush()
  }

  private fun writeSseHeaders(out: OutputStream) {
    val hdr = "HTTP/1.1 200 OK\r\n" +
      "Content-Type: text/event-stream; charset=utf-8\r\n" +
      "Cache-Control: no-cache\r\n" +
      "X-Accel-Buffering: no\r\n" +
      "Access-Control-Allow-Origin: *\r\n" +
      "Connection: close\r\n\r\n"
    out.write(hdr.toByteArray(Charsets.ISO_8859_1))
    out.flush()
  }

  private data class ParsedTurn(
    val role: String,
    val text: String,
    val imagesEncoded: List<ByteArray>,
    val audiosWav: List<ByteArray>,
  ) {
    fun hasMedia(): Boolean = imagesEncoded.isNotEmpty() || audiosWav.isNotEmpty()
    fun isEmpty(): Boolean = text.isEmpty() && imagesEncoded.isEmpty() && audiosWav.isEmpty()
  }

  private fun decodeBase64Payload(raw: String): ByteArray? {
    val trimmed = raw.trim()
    if (trimmed.isEmpty()) return null
    val b64 = if (trimmed.startsWith("data:", ignoreCase = true)) {
      val comma = trimmed.indexOf(',')
      if (comma < 0) return null
      trimmed.substring(comma + 1)
    } else {
      trimmed
    }
    return try {
      Base64.decode(b64, Base64.DEFAULT)
    } catch (_: Exception) {
      null
    }
  }

  /**
   * Fast vision image normalizer:
   * 1. Pre-downsamples huge photos with inSampleSize before full bitmap allocation (saves RAM & CPU).
   * 2. Encodes via uncompressed BGRA TGA (ImageUtils.encodeTga), matching LiteRT-LM's native fast path (~3ms vs ~200ms PNG).
   */
  private fun normalizeImageForVision(rawBytes: ByteArray): ByteArray? {
    val maxDim = 1024
    val bounds = BitmapFactory.Options().apply { inJustDecodeBounds = true }
    BitmapFactory.decodeByteArray(rawBytes, 0, rawBytes.size, bounds)
    val srcW = bounds.outWidth
    val srcH = bounds.outHeight
    if (srcW <= 0 || srcH <= 0) return null

    var sampleSize = 1
    while (srcW / (sampleSize * 2) >= maxDim && srcH / (sampleSize * 2) >= maxDim) {
      sampleSize *= 2
    }

    val decodeOpts = BitmapFactory.Options().apply {
      inSampleSize = sampleSize
      inPreferredConfig = Bitmap.Config.ARGB_8888
    }
    val bmp = BitmapFactory.decodeByteArray(rawBytes, 0, rawBytes.size, decodeOpts) ?: return null
    return try {
      val w = bmp.width
      val h = bmp.height
      val scaled = if (w > maxDim || h > maxDim) {
        val ratio = maxDim.toFloat() / maxOf(w, h).toFloat()
        val nw = maxOf(1, (w * ratio).toInt())
        val nh = maxOf(1, (h * ratio).toInt())
        Bitmap.createScaledBitmap(bmp, nw, nh, true)
      } else {
        bmp
      }
      try {
        ImageUtils.encodeTga(scaled)
      } finally {
        if (scaled !== bmp) scaled.recycle()
      }
    } finally {
      bmp.recycle()
    }
  }

  private fun parseMessageTurn(msgObj: JSONObject): ParsedTurn {
    val role = msgObj.optString("role", "user").lowercase(Locale.US)
    val content = msgObj.opt("content") ?: return ParsedTurn(role, "", emptyList(), emptyList())
    if (content is String) {
      return ParsedTurn(role, content.trim(), emptyList(), emptyList())
    }
    if (content is JSONArray) {
      val sb = StringBuilder()
      val imgs = ArrayList<ByteArray>()
      val audios = ArrayList<ByteArray>()
      for (i in 0 until content.length()) {
        val part = content.optJSONObject(i) ?: continue
        when (part.optString("type", "").lowercase(Locale.US)) {
          "text", "input_text" -> {
            val t = part.optString("text", "")
            if (t.isNotEmpty()) {
              if (sb.isNotEmpty()) sb.append("\n")
              sb.append(t)
            }
          }
          "image_url", "input_image" -> {
            val urlStr = when (val iu = part.opt("image_url")) {
              is JSONObject -> iu.optString("url", "")
              is String -> iu
              else -> part.optString("url", "")
            }
            val raw = decodeBase64Payload(urlStr)
            if (raw != null && raw.isNotEmpty()) {
              val encoded = normalizeImageForVision(raw)
              if (encoded != null && encoded.isNotEmpty()) {
                imgs.add(encoded)
              }
            }
          }
          "input_audio", "audio" -> {
            val ia = part.optJSONObject("input_audio")
            val dataStr = ia?.optString("data", "") ?: part.optString("data", "")
            val raw = decodeBase64Payload(dataStr)
            if (raw != null && raw.isNotEmpty()) {
              audios.add(raw)
            }
          }
        }
      }
      return ParsedTurn(role, sb.toString().trim(), imgs, audios)
    }
    return ParsedTurn(role, content.toString().trim(), emptyList(), emptyList())
  }

  private fun buildContentsForTurn(turn: ParsedTurn): Contents {
    val items = ArrayList<Content>()
    for (img in turn.imagesEncoded) {
      items.add(Content.ImageBytes(img))
    }
    for (aud in turn.audiosWav) {
      items.add(Content.AudioBytes(aud))
    }
    if (turn.text.isNotEmpty()) {
      items.add(Content.Text(turn.text))
    }
    return Contents.of(items)
  }

  private fun handleClient(client: Socket) {
    val inp = BufferedInputStream(client.getInputStream(), 32768)
    val out = client.getOutputStream()

    var requestsOnSocket = 0
    while (running.get() && requestsOnSocket < 100) {
      client.soTimeout = if (requestsOnSocket == 0) ACTIVE_IO_TIMEOUT_MS else KEEP_ALIVE_IDLE_MS
      val reqLine = try {
        readAsciiLine(inp)
      } catch (_: SocketTimeoutException) {
        return
      } ?: return
      if (reqLine.isBlank()) continue

      client.soTimeout = ACTIVE_IO_TIMEOUT_MS
      requestsOnSocket += 1

      val parts = reqLine.split(" ")
      if (parts.size < 2) return
      val method = parts[0].uppercase(Locale.US)
      val rawTarget = parts[1]
      val httpVer = if (parts.size >= 3) parts[2].uppercase(Locale.US) else "HTTP/1.1"
      val path = rawTarget.substringBefore('?')
      val queryStr = rawTarget.substringAfter('?', "")

      var contentLength = 0L
      var contentType = ""
      var connectionHdr = ""
      var expectContinue = false
      while (true) {
        val line = readAsciiLine(inp) ?: return
        if (line.isEmpty()) break
        val colon = line.indexOf(':')
        if (colon > 0) {
          val k = line.substring(0, colon).trim()
          val v = line.substring(colon + 1).trim()
          when {
            k.equals("Content-Length", ignoreCase = true) -> contentLength = v.toLongOrNull() ?: 0L
            k.equals("Content-Type", ignoreCase = true) -> contentType = v.lowercase(Locale.US)
            k.equals("Connection", ignoreCase = true) -> connectionHdr = v.lowercase(Locale.US)
            k.equals("Expect", ignoreCase = true) && v.equals("100-continue", ignoreCase = true) -> expectContinue = true
          }
        }
      }

      if (expectContinue) {
        out.write("HTTP/1.1 100 Continue\r\n\r\n".toByteArray(Charsets.ISO_8859_1))
        out.flush()
      }

      var keepAlive = if (httpVer == "HTTP/1.0") {
        connectionHdr.contains("keep-alive")
      } else {
        !connectionHdr.contains("close")
      }

      if (method == "OPTIONS") {
        val connLine = if (keepAlive) "Connection: keep-alive\r\n" else "Connection: close\r\n"
        val hdr = "HTTP/1.1 204 No Content\r\n" +
          "Access-Control-Allow-Origin: *\r\n" +
          "Access-Control-Allow-Methods: GET, POST, OPTIONS\r\n" +
          "Access-Control-Allow-Headers: Content-Type, Authorization\r\n" +
          "Content-Length: 0\r\n" +
          connLine + "\r\n"
        out.write(hdr.toByteArray(Charsets.ISO_8859_1))
        out.flush()
        if (!keepAlive) return
        continue
      }

      val bodyBytes = readBody(inp, contentLength)

      when {
        method == "GET" && (path == "/health" || path == "/") -> {
          handleHealth(out, keepAlive)
        }

        method == "GET" && path == "/v1/models" -> {
          val models = discoverModels()
          val data = JSONArray()
          val nowSec = System.currentTimeMillis() / 1000L
          for (m in models) {
            data.put(
              JSONObject().apply {
                put("id", m.name)
                put("object", "model")
                put("created", nowSec)
                put("owned_by", "google-ai-edge-gallery")
              }
            )
          }
          val resp = JSONObject().apply {
            put("object", "list")
            put("data", data)
          }
          writeJson(out, 200, "OK", resp.toString(), keepAlive)
        }

        method == "POST" && path == "/warmup" -> {
          var reqModel: String? = null
          var reqCtx = DEFAULT_CONTEXT_TOKENS
          var reqAct: String? = null
          if (bodyBytes.isNotEmpty()) {
            runCatching {
              val j = JSONObject(String(bodyBytes, Charsets.UTF_8))
              reqModel = j.optString("model", "").ifBlank { null }
              if (j.has("max_context_tokens")) {
                reqCtx = j.optInt("max_context_tokens", DEFAULT_CONTEXT_TOKENS)
              }
              reqAct = j.optString("activation", "").ifBlank { null }
            }
          }
          warmupAsync(reqModel, reqCtx, reqAct)
          writeJson(out, 200, "OK", JSONObject().put("ok", true).put("warming_up", true).put("activation", reqAct ?: "default(fp16)").toString(), keepAlive)
        }

        method == "POST" && path == "/unload" -> {
          unloadEngine()
          writeJson(out, 200, "OK", JSONObject().put("ok", true).put("unloaded", true).toString(), keepAlive)
        }

        method == "POST" && path == "/v1/sessions/reset" -> {
          resetSession()
          writeJson(out, 200, "OK", JSONObject().put("ok", true).put("reset", true).toString(), keepAlive)
        }

        method == "POST" && path == "/v1/sessions/cancel" -> {
          val cancelled = cancelInFlight()
          writeJson(out, 200, "OK", JSONObject().put("ok", true).put("cancelled", cancelled).toString(), keepAlive)
        }

        method == "POST" && path == "/v1/chat/completions" -> {
          keepAlive = handleChatCompletions(bodyBytes, out, keepAlive)
        }

        method == "POST" && path == "/v1/audio/transcriptions" -> {
          handleAudioTranscriptions(bodyBytes, contentType, out, keepAlive)
        }

        method == "POST" && path == "/v1/audio/play" -> {
          handleAudioPlay(bodyBytes, contentType, queryStr, out, keepAlive)
        }

        method == "POST" && path == "/v1/audio/stop" -> {
          stopVoicePlayback()
          writeJson(out, 200, "OK", JSONObject().put("ok", true).put("voice_stopped", true).toString(), keepAlive)
        }

        method == "POST" && path == "/v1/audio/all/stop" -> {
          stopVoicePlayback()
          stopMusicPlayback()
          writeJson(out, 200, "OK", JSONObject().put("ok", true).put("voice_stopped", true).put("music_stopped", true).toString(), keepAlive)
        }

        method == "POST" && path == "/v1/audio/music/play" -> {
          handleMusicPlay(bodyBytes, contentType, queryStr, out, keepAlive)
        }

        method == "POST" && path == "/v1/audio/music/stop" -> {
          stopMusicPlayback()
          writeJson(out, 200, "OK", JSONObject().put("ok", true).put("playing", false).toString(), keepAlive)
        }

        method == "POST" && path == "/v1/audio/music/pause" -> {
          pauseMusicPlayback()
          writeJson(out, 200, "OK", JSONObject().put("ok", true).put("paused", true).toString(), keepAlive)
        }

        method == "POST" && path == "/v1/audio/music/resume" -> {
          resumeMusicPlayback()
          writeJson(out, 200, "OK", JSONObject().put("ok", true).put("paused", false).toString(), keepAlive)
        }

        method == "POST" && path == "/v1/audio/music/volume" -> {
          handleMusicVolume(bodyBytes, queryStr, out, keepAlive)
        }

        method == "GET" && path == "/v1/audio/music/status" -> {
          handleMusicStatus(out, keepAlive)
        }

        else -> {
          writeJson(out, 404, "Not Found", JSONObject().put("error", "not found: $path").toString(), keepAlive)
        }
      }

      if (!keepAlive) return
    }
  }

  private fun handleHealth(out: OutputStream, keepAlive: Boolean) {
    val models = discoverModels()
    val arr = JSONArray()
    models.forEach { arr.put(it.name) }

    val batteryIntent = runCatching {
      ctx.registerReceiver(null, IntentFilter(Intent.ACTION_BATTERY_CHANGED))
    }.getOrNull()
    val level = batteryIntent?.getIntExtra(BatteryManager.EXTRA_LEVEL, -1) ?: -1
    val scale = batteryIntent?.getIntExtra(BatteryManager.EXTRA_SCALE, -1) ?: -1
    val batteryPct = if (level >= 0 && scale > 0) (level * 100) / scale else -1
    val battStatus = batteryIntent?.getIntExtra(BatteryManager.EXTRA_STATUS, -1) ?: -1
    val charging = battStatus == BatteryManager.BATTERY_STATUS_CHARGING || battStatus == BatteryManager.BATTERY_STATUS_FULL

    val thermalStatus = runCatching {
      if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.Q) {
        val pm = ctx.getSystemService(PowerManager::class.java)
        when (pm?.currentThermalStatus) {
          PowerManager.THERMAL_STATUS_NONE -> "none"
          PowerManager.THERMAL_STATUS_LIGHT -> "light"
          PowerManager.THERMAL_STATUS_MODERATE -> "moderate"
          PowerManager.THERMAL_STATUS_SEVERE -> "severe"
          PowerManager.THERMAL_STATUS_CRITICAL -> "critical"
          PowerManager.THERMAL_STATUS_EMERGENCY -> "emergency"
          PowerManager.THERMAL_STATUS_SHUTDOWN -> "shutdown"
          else -> "unknown"
        }
      } else {
        "unsupported"
      }
    }.getOrDefault("unknown")

    val availRamMb = runCatching {
      val am = ctx.getSystemService(ActivityManager::class.java)
      val mi = ActivityManager.MemoryInfo()
      am?.getMemoryInfo(mi)
      mi.availMem / (1024L * 1024L)
    }.getOrDefault(-1L)

    val resp = JSONObject().apply {
      put("ok", true)
      put("api_version", API_VERSION)
      put("loaded_model", activeModelName ?: JSONObject.NULL)
      put("backend", activeBackendName)
      put("max_context_tokens", activeMaxTokens)
      put("vision", activeVision)
      put("audio", activeAudio)
      put("audio_speaker", true)
      put("streaming_sse", true)
      put("keep_alive", true)
      put("max_images", activeMaxImages)
      put("speculative_decoding", activeSpeculative)
      put("activation_type", activeActivationType)
      put("active_session_id", cachedSessionId ?: JSONObject.NULL)
      put("cached_turn_count", cachedTurnCount)
      put("kv_cache_hits", kvCacheHits.get())
      put("kv_cache_misses", kvCacheMisses.get())
      put("total_chat_requests", totalChatRequests.get())
      put("last_ttft_ms", lastTtftMs.get())
      put("last_elapsed_ms", lastElapsedMs.get())
      put("last_prefill_tokens", lastPrefillTokens)
      put("last_decode_tokens", lastDecodeTokens)
      put("last_prefill_tps", Math.round(lastPrefillTps * 100.0) / 100.0)
      put("last_decode_tps", Math.round(lastDecodeTps * 100.0) / 100.0)
      put("in_flight", inFlightConv != null)
      put("battery_pct", batteryPct)
      put("charging", charging)
      put("thermal_status", thermalStatus)
      put("avail_ram_mb", availRamMb)
      put("last_init_error", lastInitError ?: JSONObject.NULL)
      put("available_models", arr)
    }
    writeJson(out, 200, "OK", resp.toString(), keepAlive)
  }

  private fun handleAudioTranscriptions(
    bodyBytes: ByteArray,
    contentType: String,
    out: OutputStream,
    keepAlive: Boolean,
  ) {
    val wavBytes: ByteArray
    val promptText: String
    val requestedModel: String
    val useCpu: Boolean

    if (contentType.contains("application/json")) {
      val req = try {
        JSONObject(String(bodyBytes, Charsets.UTF_8))
      } catch (e: Exception) {
        writeJson(out, 400, "Bad Request", JSONObject().put("error", "invalid JSON: ${e.message}").toString(), keepAlive)
        return
      }
      val b64 = req.optString("audio_base64", req.optString("audio", ""))
      val decoded = decodeBase64Payload(b64)
      if (decoded == null || decoded.isEmpty()) {
        writeJson(out, 400, "Bad Request", JSONObject().put("error", "audio_base64 (16kHz mono WAV) is required").toString(), keepAlive)
        return
      }
      wavBytes = decoded
      val lang = req.optString("language", "ru").trim()
      val customPrompt = req.optString("prompt", "").trim()
      promptText = if (customPrompt.isNotEmpty()) {
        customPrompt
      } else if (lang.equals("ru", ignoreCase = true)) {
        "Точно транскрибируй речь из этого аудио на русском языке. Верни ТОЛЬКО распознанный текст без кавычек и комментариев. Если речи нет, верни пустую строку."
      } else {
        "Transcribe the speech in this audio accurately. Return ONLY the transcribed text without quotes or commentary."
      }
      requestedModel = req.optString("model", "")
      useCpu = req.optString("backend", "gpu").equals("cpu", ignoreCase = true)
    } else {
      if (bodyBytes.size < 44) {
        writeJson(out, 400, "Bad Request", JSONObject().put("error", "WAV body too small").toString(), keepAlive)
        return
      }
      wavBytes = bodyBytes
      promptText = "Точно транскрибируй речь из этого аудио на русском языке. Верни ТОЛЬКО распознанный текст без кавычек и комментариев. Если речи нет, верни пустую строку."
      requestedModel = ""
      useCpu = false
    }

    val modelFile = pickModelFile(requestedModel)
    if (modelFile == null) {
      writeJson(
        out,
        404,
        "Not Found",
        JSONObject().put("error", "No downloaded .litertlm or .task model found in AI Edge Gallery").toString(),
        keepAlive,
      )
      return
    }

    val t0 = System.currentTimeMillis()
    val text = try {
      synchronized(engineLock) {
        val engine = getOrLoadEngine(modelFile, useCpu = useCpu, maxNumTokens = DEFAULT_CONTEXT_TOKENS)
        if (!activeAudio) {
          writeJson(
            out,
            400,
            "Bad Request",
            JSONObject().put("error", "Loaded model ${modelFile.name} does not have audioBackend enabled").toString(),
            keepAlive,
          )
          return
        }
        val conv = engine.createConversation(
          ConversationConfig(
            samplerConfig = SamplerConfig(topK = 1, topP = 1.0, temperature = 0.05),
            extraContext = mapOf("enable_thinking" to false),
            maxOutputToken = 256,
            thinkingConfig = ThinkingConfig(enableThinking = false, thinkingTokenBudget = 0),
          )
        )
        try {
          val contents = Contents.of(listOf(Content.AudioBytes(wavBytes), Content.Text(promptText)))
          val msg = conv.sendMessage(contents)
          msg.toString().trim()
        } finally {
          runCatching { conv.close() }
        }
      }
    } catch (e: Exception) {
      Log.e(TAG, "Audio transcription failed", e)
      writeJson(
        out,
        500,
        "Internal Server Error",
        JSONObject().put("error", "${e.javaClass.simpleName}: ${e.message}").toString(),
        keepAlive,
      )
      return
    }

    val dtMs = System.currentTimeMillis() - t0
    Log.i(TAG, "audio/transcriptions (${modelFile.name}) -> ${text.length} chars in ${dtMs}ms")
    val resp = JSONObject().apply {
      put("text", text)
      put("model", modelFile.name)
      put("elapsed_ms", dtMs)
    }
    writeJson(out, 200, "OK", resp.toString(), keepAlive)
  }

  private data class InferenceRunResult(
    val replyText: String,
    val thoughtText: String,
    val ttftMs: Long,
    val prefillTokens: Int,
    val decodeTokens: Int,
    val prefillTps: Double,
    val decodeTps: Double,
    val wasCancelled: Boolean,
    val clientDisconnected: Boolean,
    val error: Throwable?,
  )

  private fun runAsyncConversationTurn(
    conv: Conversation,
    contents: Contents,
    enableThinking: Boolean,
    maxTokens: Int?,
    stream: Boolean,
    completionId: String,
    createdSec: Long,
    modelName: String,
    out: OutputStream,
    t0: Long,
  ): InferenceRunResult {
    val replySb = StringBuilder()
    val thoughtSb = StringBuilder()
    val latch = CountDownLatch(1)
    val errRef = AtomicReference<Throwable?>(null)
    val cancelledFlag = AtomicBoolean(false)
    val disconnectedFlag = AtomicBoolean(false)
    val ttftRef = AtomicLong(-1L)
    var prefillTokensSnap = 0
    var prefillTpsSnap = 0.0
    var decodeTokensSnap = 0
    var decodeTpsSnap = 0.0

    inFlightConv = conv
    inFlightCancelled = false

    val extraCtx: Map<String, Any> = mapOf("enable_thinking" to enableThinking)
    try {
      conv.sendMessageAsync(
        contents,
        object : MessageCallback {
          override fun onMessage(message: Message) {
            val chunkText = message.toString()
            val chunkThought = runCatching { message.channels["thought"].orEmpty() }.getOrDefault("")
            if (chunkText.isEmpty() && chunkThought.isEmpty()) return

            if (ttftRef.get() < 0L) {
              if (ttftRef.compareAndSet(-1L, System.currentTimeMillis() - t0)) {
                runCatching {
                  @OptIn(ExperimentalApi::class)
                  val bi = conv.getBenchmarkInfo()
                  if (bi.lastPrefillTokenCount > 0) prefillTokensSnap = bi.lastPrefillTokenCount
                  if (bi.lastPrefillTokensPerSecond > 0.0) prefillTpsSnap = bi.lastPrefillTokensPerSecond
                }
              }
            }

            if (stream) {
              if (disconnectedFlag.get()) return
              val delta = JSONObject().apply {
                if (chunkText.isNotEmpty()) put("content", chunkText)
                if (chunkThought.isNotEmpty()) put("reasoning_content", chunkThought)
              }
              val chunkJson = JSONObject().apply {
                put("id", completionId)
                put("object", "chat.completion.chunk")
                put("created", createdSec)
                put("model", modelName)
                put(
                  "choices",
                  JSONArray().put(
                    JSONObject().apply {
                      put("index", 0)
                      put("delta", delta)
                      put("finish_reason", JSONObject.NULL)
                    }
                  ),
                )
              }
              try {
                out.write(("data: $chunkJson\n\n").toByteArray(Charsets.UTF_8))
                out.flush()
              } catch (_: IOException) {
                disconnectedFlag.set(true)
                runCatching { conv.cancelProcess() }
              }
            } else {
              if (chunkText.isNotEmpty()) replySb.append(chunkText)
              if (chunkThought.isNotEmpty()) thoughtSb.append(chunkThought)
            }
          }

          override fun onDone() {
            runCatching {
              @OptIn(ExperimentalApi::class)
              val bi = conv.getBenchmarkInfo()
              if (prefillTokensSnap <= 0 && bi.lastPrefillTokenCount > 0) prefillTokensSnap = bi.lastPrefillTokenCount
              if (prefillTpsSnap <= 0.0 && bi.lastPrefillTokensPerSecond > 0.0) prefillTpsSnap = bi.lastPrefillTokensPerSecond
              if (bi.lastDecodeTokenCount > 0) decodeTokensSnap = bi.lastDecodeTokenCount
              if (bi.lastDecodeTokensPerSecond > 0.0) decodeTpsSnap = bi.lastDecodeTokensPerSecond
            }
            latch.countDown()
          }

          override fun onError(throwable: Throwable) {
            if (throwable is CancellationException || inFlightCancelled || disconnectedFlag.get()) {
              cancelledFlag.set(true)
            } else {
              errRef.set(throwable)
            }
            latch.countDown()
          }
        },
        extraCtx,
        maxOutputToken = maxTokens,
      )
      latch.await()
    } catch (e: Exception) {
      errRef.set(e)
    } finally {
      if (inFlightConv === conv) {
        inFlightConv = null
      }
    }

    val ttft = ttftRef.get().let { if (it < 0L) System.currentTimeMillis() - t0 else it }
    return InferenceRunResult(
      replyText = replySb.toString().trim(),
      thoughtText = thoughtSb.toString().trim(),
      ttftMs = ttft,
      prefillTokens = prefillTokensSnap,
      decodeTokens = decodeTokensSnap,
      prefillTps = prefillTpsSnap,
      decodeTps = decodeTpsSnap,
      wasCancelled = cancelledFlag.get() || inFlightCancelled,
      clientDisconnected = disconnectedFlag.get(),
      error = errRef.get(),
    )
  }

  /**
   * Returns updated keepAlive flag (false for SSE streaming or fatal write errors).
   */
  private fun handleChatCompletions(bodyBytes: ByteArray, out: OutputStream, keepAlive: Boolean): Boolean {
    val req = try {
      JSONObject(String(bodyBytes, Charsets.UTF_8))
    } catch (e: Exception) {
      writeJson(out, 400, "Bad Request", JSONObject().put("error", "invalid JSON: ${e.message}").toString(), keepAlive)
      return keepAlive
    }

    val requestedModel = req.optString("model", "")
    val modelFile = pickModelFile(requestedModel)
    if (modelFile == null) {
      writeJson(
        out,
        404,
        "Not Found",
        JSONObject().put("error", "No downloaded .litertlm or .task model found in AI Edge Gallery").toString(),
        keepAlive,
      )
      return keepAlive
    }

    val messagesArr = req.optJSONArray("messages")
    if (messagesArr == null || messagesArr.length() == 0) {
      writeJson(out, 400, "Bad Request", JSONObject().put("error", "messages array is required").toString(), keepAlive)
      return keepAlive
    }

    val systemParts = ArrayList<String>()
    val turns = ArrayList<ParsedTurn>()
    for (i in 0 until messagesArr.length()) {
      val m = messagesArr.optJSONObject(i) ?: continue
      val parsed = parseMessageTurn(m)
      if (parsed.isEmpty()) continue
      if (parsed.role == "system") {
        if (parsed.text.isNotEmpty()) systemParts.add(parsed.text)
      } else {
        turns.add(parsed)
      }
    }
    if (turns.isEmpty()) {
      writeJson(out, 400, "Bad Request", JSONObject().put("error", "no user message provided").toString(), keepAlive)
      return keepAlive
    }

    val lastTurn = turns.removeAt(turns.lastIndex)
    val initialMessages = turns.mapNotNull { t ->
      if (t.text.isEmpty() && !t.hasMedia()) {
        null
      } else if (t.role == "assistant" || t.role == "model") {
        Message.model(t.text)
      } else if (t.text.isNotEmpty()) {
        Message.user(t.text)
      } else {
        null
      }
    }
    val systemText = systemParts.joinToString("\n\n")
    val systemInstruction = if (systemText.isNotEmpty()) Contents.of(systemText) else null

    val temperature = req.optDouble("temperature", 0.45).coerceIn(0.0, 2.0)
    val topP = req.optDouble("top_p", 0.85).coerceIn(0.05, 1.0)
    val topK = req.optInt("top_k", 40).coerceIn(1, 256)
    val maxTokens = if (req.has("max_tokens")) req.optInt("max_tokens", 512).coerceIn(16, 4096) else null
    val contextSize = req.optInt("max_context_tokens", DEFAULT_CONTEXT_TOKENS).coerceIn(MIN_CONTEXT_TOKENS, MAX_CONTEXT_TOKENS)
    val useCpu = req.optString("backend", "gpu").equals("cpu", ignoreCase = true)
    val stream = req.optBoolean("stream", false)

    val enableThinking = req.optBoolean("enable_thinking", false)
    val thinkingBudget = if (enableThinking) {
      req.optInt("thinking_budget", 1024).coerceIn(64, 4096)
    } else {
      0
    }

    val sessionId = req.optString("session_id", "").trim()
    val resetRequested = req.optBoolean("reset_session", false)
    val lowId = sessionId.lowercase(Locale.US)
    val requestedActivation = req.optString("activation", "").trim().ifEmpty { null }
    val isEphemeral = req.optBoolean("ephemeral", false) ||
      sessionId.isEmpty() ||
      lowId.startsWith("bg_") ||
      lowId.startsWith("ephemeral_") ||
      lowId.startsWith("oneshot_") ||
      lowId.contains("thought_stream")

    val completionId = "chatcmpl-${UUID.randomUUID().toString().take(12)}"
    val createdSec = System.currentTimeMillis() / 1000L
    val t0 = System.currentTimeMillis()
    totalChatRequests.incrementAndGet()

    var replyText = ""
    var thoughtText = ""
    var ttftMs = 0L
    var prefillTokens = 0
    var decodeTokens = 0
    var prefillTps = 0.0
    var decodeTps = 0.0
    var kvHit = false
    var finishReason = "stop"
    var sseHeadersWritten = false

    try {
      synchronized(engineLock) {
        val engine = getOrLoadEngine(modelFile, useCpu = useCpu, maxNumTokens = contextSize, activationPref = requestedActivation)

        if (lastTurn.imagesEncoded.isNotEmpty() && !activeVision) {
          writeJson(
            out,
            400,
            "Bad Request",
            JSONObject().put("error", "Model ${modelFile.name} initialized without visionBackend; cannot process image_url").toString(),
            keepAlive,
          )
          return keepAlive
        }
        if (lastTurn.audiosWav.isNotEmpty() && !activeAudio) {
          writeJson(
            out,
            400,
            "Bad Request",
            JSONObject().put("error", "Model ${modelFile.name} initialized without audioBackend; cannot process input_audio").toString(),
            keepAlive,
          )
          return keepAlive
        }

        val lastContents = buildContentsForTurn(lastTurn)
        val wantReuse = !isEphemeral && !lastTurn.hasMedia()
        val systemKey = req.optString("system_cache_key", "").trim().ifEmpty { systemText.hashCode().toString() }
        val sessionSig = "${modelFile.absolutePath}|$activeBackendName|$systemKey|$enableThinking|$thinkingBudget"

        fun createFreshConversation(): Conversation = engine.createConversation(
          ConversationConfig(
            samplerConfig = SamplerConfig(
              topK = topK,
              topP = topP,
              temperature = temperature,
            ),
            systemInstruction = systemInstruction,
            initialMessages = initialMessages,
            extraContext = mapOf("enable_thinking" to enableThinking),
            maxOutputToken = maxTokens,
            thinkingConfig = ThinkingConfig(
              enableThinking = enableThinking,
              thinkingTokenBudget = thinkingBudget,
            ),
          )
        )

        // Targeted reset: ephemeral/bg_worker requests NEVER wipe Sophia's live chat KV-cache.
        if (resetRequested && !isEphemeral && (cachedSessionId == null || cachedSessionId == sessionId)) {
          clearCachedSessionLocked()
        }

        val canReuseCached = wantReuse &&
          !resetRequested &&
          cachedConv != null &&
          cachedSessionId == sessionId &&
          cachedSessionSig == sessionSig &&
          cachedTurnCount < MAX_CACHED_TURNS

        if (stream) {
          writeSseHeaders(out)
          sseHeadersWritten = true
        }

        var result: InferenceRunResult
        if (canReuseCached) {
          kvHit = true
          val reusedConv = cachedConv!!
          result = runAsyncConversationTurn(
            conv = reusedConv,
            contents = lastContents,
            enableThinking = enableThinking,
            maxTokens = maxTokens,
            stream = stream,
            completionId = completionId,
            createdSec = createdSec,
            modelName = modelFile.name,
            out = out,
            t0 = t0,
          )
          if (result.error != null && !result.wasCancelled && !result.clientDisconnected && !stream) {
            Log.w(TAG, "Cached session [$sessionId] failed (${result.error?.message}), rebuilding fresh conversation")
            clearCachedSessionLocked()
            kvHit = false
            val fresh = createFreshConversation()
            result = runAsyncConversationTurn(
              conv = fresh,
              contents = lastContents,
              enableThinking = enableThinking,
              maxTokens = maxTokens,
              stream = false,
              completionId = completionId,
              createdSec = createdSec,
              modelName = modelFile.name,
              out = out,
              t0 = t0,
            )
            if (result.error == null && !result.wasCancelled && !result.clientDisconnected) {
              cachedConv = fresh
              cachedSessionId = sessionId
              cachedSessionSig = sessionSig
              cachedTurnCount = 1
            } else {
              runCatching { fresh.close() }
            }
          } else if (result.error != null || result.wasCancelled || result.clientDisconnected) {
            clearCachedSessionLocked()
          } else {
            cachedTurnCount += 1
          }
        } else {
          kvHit = false
          val fresh = createFreshConversation()
          result = runAsyncConversationTurn(
            conv = fresh,
            contents = lastContents,
            enableThinking = enableThinking,
            maxTokens = maxTokens,
            stream = stream,
            completionId = completionId,
            createdSec = createdSec,
            modelName = modelFile.name,
            out = out,
            t0 = t0,
          )
          if (wantReuse && result.error == null && !result.wasCancelled && !result.clientDisconnected) {
            clearCachedSessionLocked()
            cachedConv = fresh
            cachedSessionId = sessionId
            cachedSessionSig = sessionSig
            cachedTurnCount = 1
          } else {
            runCatching { fresh.close() }
          }
        }

        if (kvHit) kvCacheHits.incrementAndGet() else kvCacheMisses.incrementAndGet()

        if (result.error != null) {
          throw result.error
        }

        replyText = result.replyText
        thoughtText = result.thoughtText
        ttftMs = result.ttftMs
        prefillTokens = result.prefillTokens
        decodeTokens = result.decodeTokens
        prefillTps = result.prefillTps
        decodeTps = result.decodeTps
        finishReason = if (result.wasCancelled) "cancelled" else "stop"

        if (stream && !result.clientDisconnected) {
          val sseTotalMs = System.currentTimeMillis() - t0
          val doneChunk = JSONObject().apply {
            put("id", completionId)
            put("object", "chat.completion.chunk")
            put("created", createdSec)
            put("model", modelFile.name)
            put("kv_cache_hit", kvHit)
            put("ttft_ms", ttftMs)
            put(
              "usage",
              JSONObject().apply {
                put("prompt_tokens", prefillTokens)
                put("completion_tokens", decodeTokens)
                put("total_tokens", prefillTokens + decodeTokens)
              },
            )
            put(
              "timings",
              JSONObject().apply {
                put("prompt_n", prefillTokens)
                put("prompt_per_second", Math.round(prefillTps * 100.0) / 100.0)
                put("predicted_n", decodeTokens)
                put("predicted_per_second", Math.round(decodeTps * 100.0) / 100.0)
                put("ttft_ms", ttftMs)
                put("total_ms", sseTotalMs)
              },
            )
            put(
              "choices",
              JSONArray().put(
                JSONObject().apply {
                  put("index", 0)
                  put("delta", JSONObject())
                  put("finish_reason", finishReason)
                }
              ),
            )
          }
          runCatching {
            out.write(("data: $doneChunk\n\ndata: [DONE]\n\n").toByteArray(Charsets.UTF_8))
            out.flush()
          }
        }
      }
    } catch (e: Throwable) {
      Log.e(TAG, "Inference failed", e)
      if (sseHeadersWritten) {
        runCatching {
          val errChunk = JSONObject().put("error", "${e.javaClass.simpleName}: ${e.message}")
          out.write(("data: $errChunk\n\ndata: [DONE]\n\n").toByteArray(Charsets.UTF_8))
          out.flush()
        }
        return false
      }
      writeJson(
        out,
        500,
        "Internal Server Error",
        JSONObject().put("error", "${e.javaClass.simpleName}: ${e.message}").toString(),
        keepAlive,
      )
      return keepAlive
    }

    val dtMs = System.currentTimeMillis() - t0
    lastTtftMs.set(ttftMs)
    lastElapsedMs.set(dtMs)
    lastPrefillTokens = prefillTokens
    lastDecodeTokens = decodeTokens
    lastPrefillTps = prefillTps
    lastDecodeTps = decodeTps
    val pStr = String.format(Locale.US, "%.1f", prefillTps)
    val gStr = String.format(Locale.US, "%.1f", decodeTps)
    onStatus("${lanUrl()} • Prefill: $pStr t/s ($prefillTokens) • Gen: $gStr t/s ($decodeTokens)")
    Log.i(
      TAG,
      "chat/completions (${modelFile.name}, sess=${sessionId.ifEmpty { "ephemeral" }}, kvHit=$kvHit, stream=$stream, imgs=${lastTurn.imagesEncoded.size}, aud=${lastTurn.audiosWav.size}, think=$enableThinking) -> ${replyText.length} chars (+${thoughtText.length} thought) prefill=${prefillTokens}tok@${pStr}t/s gen=${decodeTokens}tok@${gStr}t/s ttft=${ttftMs}ms total=${dtMs}ms",
    )

    if (stream) return false

    val msgJson = JSONObject().apply {
      put("role", "assistant")
      put("content", replyText)
      if (thoughtText.isNotEmpty()) {
        put("reasoning_content", thoughtText)
      }
    }
    val choice = JSONObject().apply {
      put("index", 0)
      put("message", msgJson)
      put("finish_reason", finishReason)
    }
    val resp = JSONObject().apply {
      put("id", completionId)
      put("object", "chat.completion")
      put("created", createdSec)
      put("model", modelFile.name)
      put("elapsed_ms", dtMs)
      put("ttft_ms", ttftMs)
      put("kv_cache_hit", kvHit)
      put(
        "usage",
        JSONObject().apply {
          put("prompt_tokens", prefillTokens)
          put("completion_tokens", decodeTokens)
          put("total_tokens", prefillTokens + decodeTokens)
        },
      )
      put(
        "timings",
        JSONObject().apply {
          put("prompt_n", prefillTokens)
          put("prompt_per_second", Math.round(prefillTps * 100.0) / 100.0)
          put("predicted_n", decodeTokens)
          put("predicted_per_second", Math.round(decodeTps * 100.0) / 100.0)
          put("ttft_ms", ttftMs)
          put("total_ms", dtMs)
        },
      )
      put("choices", JSONArray().put(choice))
    }
    writeJson(out, 200, "OK", resp.toString(), keepAlive)
    return keepAlive
  }

  // ============================================================================
  //  NATIVE ANDROID AUDIO SPEAKER (v7: FIFO Voice Queue + Barge-In Stop + Music)
  // ============================================================================

  private fun parseQueryParam(query: String, key: String): String? {
    if (query.isEmpty()) return null
    for (pair in query.split('&')) {
      val idx = pair.indexOf('=')
      if (idx > 0 && pair.substring(0, idx).equals(key, ignoreCase = true)) {
        return pair.substring(idx + 1)
      }
    }
    return null
  }

  private fun updateMusicGainLocked() {
    val mp = musicPlayer ?: return
    val gain = if (voicePlayingCount > 0) (musicVolume * 0.22f) else musicVolume
    val clamped = gain.coerceIn(0f, 1f)
    runCatching { mp.setVolume(clamped, clamped) }
  }

  fun stopVoicePlayback() {
    voiceEpoch.incrementAndGet()
    val track = activeVoiceTrack
    if (track != null) {
      runCatching { track.pause() }
      runCatching { track.flush() }
      runCatching { track.stop() }
    }
  }

  private fun stopMusicPlayback() {
    synchronized(musicLock) {
      musicPaused = false
      val mp = musicPlayer
      musicPlayer = null
      if (mp != null) {
        runCatching { if (mp.isPlaying) mp.stop() }
        runCatching { mp.reset() }
        runCatching { mp.release() }
      }
    }
  }

  private fun pauseMusicPlayback() {
    synchronized(musicLock) {
      val mp = musicPlayer ?: return
      runCatching {
        if (mp.isPlaying) {
          mp.pause()
          musicPaused = true
        }
      }
    }
  }

  private fun resumeMusicPlayback() {
    synchronized(musicLock) {
      val mp = musicPlayer ?: return
      runCatching {
        if (musicPaused) {
          updateMusicGainLocked()
          mp.start()
          musicPaused = false
        }
      }
    }
  }

  private fun handleMusicVolume(bodyBytes: ByteArray, query: String, out: OutputStream, keepAlive: Boolean) {
    var vol = parseQueryParam(query, "volume")?.toFloatOrNull()
    if (vol == null && bodyBytes.isNotEmpty()) {
      runCatching {
        val j = JSONObject(String(bodyBytes, Charsets.UTF_8))
        if (j.has("volume")) vol = j.getDouble("volume").toFloat()
      }
    }
    val v = (vol ?: musicVolume).let { if (it > 1.5f) it / 100f else it }.coerceIn(0f, 1f)
    synchronized(musicLock) {
      musicVolume = v
      updateMusicGainLocked()
    }
    writeJson(out, 200, "OK", JSONObject().put("ok", true).put("volume", v.toDouble()).toString(), keepAlive)
  }

  private fun handleMusicStatus(out: OutputStream, keepAlive: Boolean) {
    var playing = false
    var posMs = 0
    var durMs = 0
    var paused = false
    synchronized(musicLock) {
      paused = musicPaused
      val mp = musicPlayer
      if (mp != null) {
        playing = runCatching { mp.isPlaying }.getOrDefault(false)
        posMs = runCatching { mp.currentPosition }.getOrDefault(0)
        durMs = runCatching { mp.duration }.getOrDefault(0)
      }
    }
    val resp = JSONObject().apply {
      put("ok", true)
      put("playing", playing)
      put("paused", paused)
      put("position_ms", posMs)
      put("duration_ms", durMs)
      put("volume", musicVolume.toDouble())
    }
    writeJson(out, 200, "OK", resp.toString(), keepAlive)
  }

  private fun handleMusicPlay(
    bodyBytes: ByteArray,
    contentType: String,
    query: String,
    out: OutputStream,
    keepAlive: Boolean,
  ) {
    var vol = parseQueryParam(query, "volume")?.toFloatOrNull()
    var seekMs = parseQueryParam(query, "seek_ms")?.toIntOrNull() ?: 0
    var streamUrl: String? = null

    if (contentType.contains("application/json")) {
      try {
        val j = JSONObject(String(bodyBytes, Charsets.UTF_8))
        streamUrl = j.optString("url", "").trim().ifEmpty { null }
        if (j.has("volume")) vol = j.getDouble("volume").toFloat()
        if (j.has("seek_ms")) seekMs = j.optInt("seek_ms", seekMs)
      } catch (e: Exception) {
        writeJson(out, 400, "Bad Request", JSONObject().put("error", "invalid JSON: ${e.message}").toString(), keepAlive)
        return
      }
    }

    val v = (vol ?: musicVolume).let { if (it > 1.5f) it / 100f else it }.coerceIn(0.05f, 1f)
    val musicFile = File(ctx.cacheDir, "lan_music_current.audio")

    if (streamUrl == null) {
      if (bodyBytes.size < 1024) {
        writeJson(out, 400, "Bad Request", JSONObject().put("error", "audio payload too small").toString(), keepAlive)
        return
      }
      try {
        FileOutputStream(musicFile).use { it.write(bodyBytes) }
      } catch (e: Exception) {
        writeJson(out, 500, "Internal Server Error", JSONObject().put("error", "write failed: ${e.message}").toString(), keepAlive)
        return
      }
    }

    stopMusicPlayback()

    try {
      val mp = MediaPlayer().apply {
        setAudioAttributes(
          AudioAttributes.Builder()
            .setUsage(AudioAttributes.USAGE_MEDIA)
            .setContentType(AudioAttributes.CONTENT_TYPE_MUSIC)
            .build()
        )
        if (streamUrl != null) {
          setDataSource(streamUrl)
        } else {
          setDataSource(musicFile.absolutePath)
        }
        prepare()
        setOnCompletionListener { player ->
          synchronized(musicLock) {
            if (musicPlayer === player) {
              musicPlayer = null
              musicPaused = false
            }
          }
          runCatching { player.release() }
          Log.i(TAG, "LAN music playback completed")
        }
        setOnErrorListener { player, what, extra ->
          Log.w(TAG, "LAN music MediaPlayer error: what=$what extra=$extra")
          synchronized(musicLock) {
            if (musicPlayer === player) {
              musicPlayer = null
              musicPaused = false
            }
          }
          runCatching { player.release() }
          true
        }
      }
      val durMs = runCatching { mp.duration }.getOrDefault(0)
      synchronized(musicLock) {
        musicVolume = v
        musicPaused = false
        musicPlayer = mp
        updateMusicGainLocked()
        if (seekMs > 0 && (durMs <= 0 || seekMs < durMs - 1000)) {
          runCatching { mp.seekTo(seekMs) }
        }
        mp.start()
      }
      Log.i(TAG, "LAN music started (bytes=${bodyBytes.size}, dur=${durMs}ms, vol=$v)")
      writeJson(
        out,
        200,
        "OK",
        JSONObject().put("ok", true).put("playing", true).put("duration_ms", durMs).toString(),
        keepAlive,
      )
    } catch (e: Exception) {
      Log.e(TAG, "LAN music play failed", e)
      writeJson(
        out,
        500,
        "Internal Server Error",
        JSONObject().put("error", "MediaPlayer failed: ${e.message}").toString(),
        keepAlive,
      )
    }
  }

  private fun parseWavHeader(raw: ByteArray): Triple<Int, Int, Int> {
    if (raw.size >= 44 &&
      raw[0] == 'R'.code.toByte() && raw[1] == 'I'.code.toByte() &&
      raw[2] == 'F'.code.toByte() && raw[3] == 'F'.code.toByte()
    ) {
      val channels = ((raw[22].toInt() and 0xFF) or ((raw[23].toInt() and 0xFF) shl 8)).coerceIn(1, 2)
      val sampleRate = ((raw[24].toInt() and 0xFF)
        or ((raw[25].toInt() and 0xFF) shl 8)
        or ((raw[26].toInt() and 0xFF) shl 16)
        or ((raw[27].toInt() and 0xFF) shl 24)).coerceIn(8000, 48000)
      var pos = 12
      while (pos + 8 <= raw.size) {
        val id = String(raw, pos, 4, Charsets.ISO_8859_1)
        val sz = (raw[pos + 4].toInt() and 0xFF) or
          ((raw[pos + 5].toInt() and 0xFF) shl 8) or
          ((raw[pos + 6].toInt() and 0xFF) shl 16) or
          ((raw[pos + 7].toInt() and 0xFF) shl 24)
        if (id == "data") {
          return Triple(sampleRate, channels, pos + 8)
        }
        if (sz < 0) break
        pos += 8 + sz
      }
      return Triple(sampleRate, channels, 44)
    }
    return Triple(24000, 1, 0)
  }

  private fun playVoiceWavSync(wavBytes: ByteArray, vol: Float, myEpoch: Long) {
    if (voiceEpoch.get() != myEpoch || !running.get()) return
    val (sampleRate, channels, offset) = parseWavHeader(wavBytes)
    val pcmLen = wavBytes.size - offset
    if (pcmLen <= 32) return

    synchronized(musicLock) {
      voicePlayingCount += 1
      updateMusicGainLocked()
    }
    try {
      synchronized(voiceLock) {
        if (voiceEpoch.get() != myEpoch || !running.get()) return
        val chMask = if (channels == 2) AudioFormat.CHANNEL_OUT_STEREO else AudioFormat.CHANNEL_OUT_MONO
        val minBuf = AudioTrack.getMinBufferSize(sampleRate, chMask, AudioFormat.ENCODING_PCM_16BIT).coerceAtLeast(4096)
        val track = AudioTrack.Builder()
          .setAudioAttributes(
            AudioAttributes.Builder()
              .setUsage(AudioAttributes.USAGE_MEDIA)
              .setContentType(AudioAttributes.CONTENT_TYPE_SPEECH)
              .build()
          )
          .setAudioFormat(
            AudioFormat.Builder()
              .setEncoding(AudioFormat.ENCODING_PCM_16BIT)
              .setSampleRate(sampleRate)
              .setChannelMask(chMask)
              .build()
          )
          .setBufferSizeInBytes(minBuf * 2)
          .setTransferMode(AudioTrack.MODE_STREAM)
          .build()
        activeVoiceTrack = track
        try {
          val g = vol.coerceIn(0.05f, 1f)
          track.setVolume(g)
          track.play()
          var pos = offset
          while (pos < wavBytes.size && running.get() && voiceEpoch.get() == myEpoch) {
            val chunk = minOf(8192, wavBytes.size - pos)
            val written = track.write(wavBytes, pos, chunk)
            if (written <= 0) break
            pos += written
          }
          runCatching { track.stop() }
        } finally {
          if (activeVoiceTrack === track) activeVoiceTrack = null
          runCatching { track.release() }
        }
      }
    } finally {
      synchronized(musicLock) {
        voicePlayingCount = (voicePlayingCount - 1).coerceAtLeast(0)
        updateMusicGainLocked()
      }
    }
  }

  private fun handleAudioPlay(
    bodyBytes: ByteArray,
    contentType: String,
    query: String,
    out: OutputStream,
    keepAlive: Boolean,
  ) {
    var vol = parseQueryParam(query, "volume")?.toFloatOrNull() ?: 1.0f
    var interrupt = parseQueryParam(query, "interrupt")?.equals("true", ignoreCase = true) == true
    val wavBytes: ByteArray
    if (contentType.contains("application/json")) {
      try {
        val j = JSONObject(String(bodyBytes, Charsets.UTF_8))
        val b64 = j.optString("audio_base64", j.optString("audio", ""))
        wavBytes = decodeBase64Payload(b64) ?: ByteArray(0)
        if (j.has("volume")) vol = j.getDouble("volume").toFloat()
        if (j.has("interrupt")) interrupt = j.optBoolean("interrupt", interrupt)
      } catch (e: Exception) {
        writeJson(out, 400, "Bad Request", JSONObject().put("error", "invalid JSON: ${e.message}").toString(), keepAlive)
        return
      }
    } else {
      wavBytes = bodyBytes
    }
    if (wavBytes.size < 44) {
      writeJson(out, 400, "Bad Request", JSONObject().put("error", "WAV/PCM audio payload required").toString(), keepAlive)
      return
    }
    val g = (if (vol > 1.5f) vol / 100f else vol).coerceIn(0.05f, 1f)
    if (interrupt) {
      stopVoicePlayback()
    }
    val myEpoch = voiceEpoch.get()
    voiceExecutor.execute {
      runCatching { playVoiceWavSync(wavBytes, g, myEpoch) }
    }
    writeJson(out, 200, "OK", JSONObject().put("ok", true).put("bytes", wavBytes.size).toString(), keepAlive)
  }

  companion object {
    private const val TAG = "GalleryLanApi"
    const val API_VERSION = "v7.2-sophia-turbo"
    const val DEFAULT_PORT = 8770
    const val DEFAULT_CONTEXT_TOKENS = 12288
    const val MIN_CONTEXT_TOKENS = 1024
    const val MAX_CONTEXT_TOKENS = 16384
    const val MAX_CACHED_TURNS = 32
    const val KEEP_ALIVE_IDLE_MS = 30_000
    const val ACTIVE_IO_TIMEOUT_MS = 180_000

    fun detectLanIp(): String? {
      return try {
        val ifaces = NetworkInterface.getNetworkInterfaces()?.toList().orEmpty()
        for (iface in ifaces) {
          if (!iface.isUp || iface.isLoopback) continue
          for (addr in iface.inetAddresses.toList()) {
            val host = addr.hostAddress ?: continue
            if (!addr.isLoopbackAddress && host.indexOf(':') < 0) {
              return host
            }
          }
        }
        null
      } catch (_: Exception) {
        null
      }
    }
  }
}
