package com.google.ai.edge.gallery.api

import android.content.Context
import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.media.AudioAttributes
import android.media.AudioFormat
import android.media.AudioTrack
import android.media.MediaPlayer
import android.util.Base64
import android.util.Log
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
import com.google.ai.edge.litertlm.ModelInfo
import com.google.ai.edge.litertlm.SamplerConfig
import com.google.ai.edge.litertlm.ThinkingConfig
import java.io.BufferedInputStream
import java.io.ByteArrayOutputStream
import java.io.File
import java.io.FileOutputStream
import java.io.OutputStream
import java.net.InetAddress
import java.net.InetSocketAddress
import java.net.NetworkInterface
import java.net.ServerSocket
import java.net.Socket
import java.util.Locale
import java.util.UUID
import java.util.concurrent.Executors
import java.util.concurrent.atomic.AtomicBoolean
import org.json.JSONArray
import org.json.JSONObject

/**
 * Lightweight OpenAI-compatible Multimodal LAN HTTP API server (port 8770) running LiteRT-LM on Adreno GPU.
 *
 * v5-multimodal features:
 *   - Native Vision (visionBackend = GPU, Content.ImageBytes with auto-resize & PNG normalize)
 *   - Native Audio Input (audioBackend = CPU, Content.AudioBytes 16 kHz mono WAV)
 *   - Native Thinking / Reasoning Mode (ThinkingConfig + extraContext + channels["thought"])
 *   - Dedicated Audio Transcription endpoint (POST /v1/audio/transcriptions)
 *   - Optional KV-Cache Session Reuse (session_id / reset_session / POST /v1/sessions/reset)
 *   - FLOAT32 GPU activations (with automatic fallback) + Speculative Decoding
 *
 * Endpoints:
 *   GET  /health                   -> server, multimodal capabilities & loaded model status
 *   GET  /v1/models                -> list of downloaded .litertlm / .task models on the phone
 *   POST /v1/chat/completions      -> OpenAI-compatible multimodal chat completion
 *   POST /v1/audio/transcriptions  -> local speech-to-text via Gemma 4 native audio encoder
 *   POST /v1/sessions/reset        -> clear cached KV-cache conversation session
 *   POST /unload                   -> close LiteRT-LM Engine and free GPU/RAM immediately
 */
class LanApiServer(
  private val ctx: Context,
  private val port: Int = DEFAULT_PORT,
  private val onStatus: (String) -> Unit = {},
) {
  private var serverSocket: ServerSocket? = null
  private val running = AtomicBoolean(false)
  private val workers = Executors.newFixedThreadPool(8)

  // Native Android Audio Speaker (v6): Voice (AudioTrack) + Music (MediaPlayer) with auto-ducking
  private val voiceLock = Any()
  private val musicLock = Any()
  @Volatile private var musicPlayer: MediaPlayer? = null
  @Volatile private var musicVolume: Float = 0.70f
  @Volatile private var musicPaused: Boolean = false
  @Volatile private var voicePlayingCount: Int = 0

  private val engineLock = Any()
  private var activeEngine: Engine? = null
  private var activeModelPath: String? = null
  private var activeModelName: String? = null
  private var activeBackendName: String = "gpu"
  private var activeSpeculative: Boolean = false
  private var activeActivationType: String = "default"
  private var activeVision: Boolean = false
  private var activeAudio: Boolean = false
  private var activeMaxImages: Int = 0

  // Optional warm KV-cache conversation reuse for low-latency multi-turn chat
  private var cachedConv: Conversation? = null
  private var cachedSessionId: String? = null
  private var cachedSessionSig: String? = null
  private var cachedTurnCount: Int = 0

  fun start(): Int {
    val s = ServerSocket()
    s.reuseAddress = true
    s.bind(InetSocketAddress(InetAddress.getByName("0.0.0.0"), port), 16)
    serverSocket = s
    running.set(true)
    Thread({ acceptLoop(s) }, "gallery-api-accept").apply { isDaemon = true }.start()
    val url = lanUrl()
    Log.i(TAG, "LAN OpenAI API ($API_VERSION) listening on $url")
    onStatus(url)
    return s.localPort
  }

  fun stop() {
    running.set(false)
    runCatching { serverSocket?.close() }
    serverSocket = null
    stopMusicPlayback()
    workers.shutdownNow()
    unloadEngine()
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
    synchronized(engineLock) {
      clearCachedSessionLocked()
      runCatching { activeEngine?.close() }
      activeEngine = null
      activeModelPath = null
      activeModelName = null
      activeVision = false
      activeAudio = false
      activeMaxImages = 0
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
    val vision: Backend?,
    val audio: Backend?,
    val maxImages: Int?,
    val actType: ActivationDataType?,
    val actLabel: String,
  )

  @OptIn(ExperimentalApi::class)
  private fun getOrLoadEngine(modelFile: File, useCpu: Boolean, maxNumTokens: Int): Engine {
    val wantBackend = if (useCpu) "cpu" else "gpu"
    if (activeEngine != null && activeModelPath == modelFile.absolutePath && activeBackendName == wantBackend) {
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

    val supportsSpeculative = try {
      ModelInfo.from(modelFile.absolutePath).use { info ->
        info is ModelInfo.Llm && info.hasSpeculativeDecodingSupport()
      }
    } catch (_: Exception) {
      false
    }

    val backend = if (useCpu) Backend.CPU() else Backend.GPU()
    val cacheDir = ctx.getExternalFilesDir(null)?.absolutePath ?: ctx.cacheDir.absolutePath
    val clampedTokens = maxNumTokens.coerceIn(1024, 8192)

    val attempts = if (!useCpu) {
      listOf(
        InitAttempt("gpu+vision+audio+fp32", Backend.GPU(), Backend.CPU(), 4, ActivationDataType.FLOAT32, "float32"),
        InitAttempt("gpu+vision+audio+default", Backend.GPU(), Backend.CPU(), 4, null, "default"),
        InitAttempt("gpu+vision+fp32", Backend.GPU(), null, 4, ActivationDataType.FLOAT32, "float32"),
        InitAttempt("gpu+vision+default", Backend.GPU(), null, 4, null, "default"),
        InitAttempt("gpu+text+fp32", null, null, null, ActivationDataType.FLOAT32, "float32"),
        InitAttempt("gpu+text+default", null, null, null, null, "default"),
      )
    } else {
      listOf(
        InitAttempt("cpu+vision+audio", Backend.CPU(), Backend.CPU(), 4, null, "default"),
        InitAttempt("cpu+text", null, null, null, null, "default"),
      )
    }

    var lastErr: Exception? = null
    for (a in attempts) {
      try {
        Log.i(TAG, "Trying ${modelFile.name} [${a.label}] (maxNumTokens=$clampedTokens, speculative=$supportsSpeculative)...")
        val cfg = EngineConfig(
          modelPath = modelFile.absolutePath,
          backend = backend,
          visionBackend = a.vision,
          audioBackend = a.audio,
          maxNumTokens = clampedTokens,
          maxNumImages = a.maxImages,
          cacheDir = cacheDir,
          activationDataType = a.actType,
        )
        ExperimentalFlags.enableSpeculativeDecoding = supportsSpeculative
        val e = Engine(cfg)
        try {
          e.initialize()
        } catch (initEx: Exception) {
          runCatching { e.close() }
          throw initEx
        } finally {
          ExperimentalFlags.enableSpeculativeDecoding = false
        }

        activeEngine = e
        activeModelPath = modelFile.absolutePath
        activeModelName = modelFile.name
        activeBackendName = wantBackend
        activeSpeculative = supportsSpeculative
        activeActivationType = a.actLabel
        activeVision = a.vision != null
        activeAudio = a.audio != null
        activeMaxImages = a.maxImages ?: 0
        Log.i(
          TAG,
          "Loaded ${modelFile.name} [${a.label}] (vision=$activeVision, audio=$activeAudio, activation=$activeActivationType, speculative=$activeSpeculative)",
        )
        return e
      } catch (e: Exception) {
        lastErr = e
        Log.w(TAG, "Init [${a.label}] failed: ${e.message}")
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
          handleClient(client)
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

  private fun writeJson(out: OutputStream, status: Int, reason: String, json: String) {
    val bytes = json.toByteArray(Charsets.UTF_8)
    val hdr = "HTTP/1.1 $status $reason\r\n" +
      "Content-Type: application/json; charset=utf-8\r\n" +
      "Access-Control-Allow-Origin: *\r\n" +
      "Content-Length: ${bytes.size}\r\n" +
      "Connection: close\r\n\r\n"
    out.write(hdr.toByteArray(Charsets.ISO_8859_1))
    out.write(bytes)
    out.flush()
  }

  private data class ParsedTurn(
    val role: String,
    val text: String,
    val imagesPng: List<ByteArray>,
    val audiosWav: List<ByteArray>,
  ) {
    fun hasMedia(): Boolean = imagesPng.isNotEmpty() || audiosWav.isNotEmpty()
    fun isEmpty(): Boolean = text.isEmpty() && imagesPng.isEmpty() && audiosWav.isEmpty()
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

  private fun normalizeImageToPng(rawBytes: ByteArray): ByteArray? {
    val bmp = BitmapFactory.decodeByteArray(rawBytes, 0, rawBytes.size) ?: return null
    return try {
      val maxDim = 1024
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
        val baos = ByteArrayOutputStream(65536)
        scaled.compress(Bitmap.CompressFormat.PNG, 100, baos)
        baos.toByteArray()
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
              val png = normalizeImageToPng(raw)
              if (png != null && png.isNotEmpty()) {
                imgs.add(png)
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
    for (img in turn.imagesPng) {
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
    client.soTimeout = 180_000
    val inp = BufferedInputStream(client.getInputStream(), 32768)
    val out = client.getOutputStream()

    val reqLine = readAsciiLine(inp) ?: return
    val parts = reqLine.split(" ")
    if (parts.size < 2) return
    val method = parts[0].uppercase(Locale.US)
    val rawTarget = parts[1]
    val path = rawTarget.substringBefore('?')
    val queryStr = rawTarget.substringAfter('?', "")

    var contentLength = 0L
    var contentType = ""
    while (true) {
      val line = readAsciiLine(inp) ?: return
      if (line.isEmpty()) break
      val colon = line.indexOf(':')
      if (colon > 0) {
        val k = line.substring(0, colon).trim()
        val v = line.substring(colon + 1).trim()
        if (k.equals("Content-Length", ignoreCase = true)) {
          contentLength = v.toLongOrNull() ?: 0L
        } else if (k.equals("Content-Type", ignoreCase = true)) {
          contentType = v.lowercase(Locale.US)
        }
      }
    }

    if (method == "OPTIONS") {
      val hdr = "HTTP/1.1 204 No Content\r\n" +
        "Access-Control-Allow-Origin: *\r\n" +
        "Access-Control-Allow-Methods: GET, POST, OPTIONS\r\n" +
        "Access-Control-Allow-Headers: Content-Type, Authorization\r\n" +
        "Connection: close\r\n\r\n"
      out.write(hdr.toByteArray(Charsets.ISO_8859_1))
      out.flush()
      return
    }

    val bodyBytes = readBody(inp, contentLength)

    when {
      method == "GET" && (path == "/health" || path == "/") -> {
        val models = discoverModels()
        val arr = JSONArray()
        models.forEach { arr.put(it.name) }
        val resp = JSONObject().apply {
          put("ok", true)
          put("api_version", API_VERSION)
          put("loaded_model", activeModelName ?: JSONObject.NULL)
          put("backend", activeBackendName)
          put("vision", activeVision)
          put("audio", activeAudio)
          put("audio_speaker", true)
          put("max_images", activeMaxImages)
          put("speculative_decoding", activeSpeculative)
          put("activation_type", activeActivationType)
          put("active_session_id", cachedSessionId ?: JSONObject.NULL)
          put("available_models", arr)
        }
        writeJson(out, 200, "OK", resp.toString())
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
        writeJson(out, 200, "OK", resp.toString())
      }

      method == "POST" && path == "/unload" -> {
        unloadEngine()
        writeJson(out, 200, "OK", JSONObject().put("ok", true).put("unloaded", true).toString())
      }

      method == "POST" && path == "/v1/sessions/reset" -> {
        resetSession()
        writeJson(out, 200, "OK", JSONObject().put("ok", true).put("reset", true).toString())
      }

      method == "POST" && path == "/v1/chat/completions" -> {
        handleChatCompletions(bodyBytes, out)
      }

      method == "POST" && path == "/v1/audio/transcriptions" -> {
        handleAudioTranscriptions(bodyBytes, contentType, out)
      }

      method == "POST" && path == "/v1/audio/play" -> {
        handleAudioPlay(bodyBytes, contentType, queryStr, out)
      }

      method == "POST" && path == "/v1/audio/music/play" -> {
        handleMusicPlay(bodyBytes, contentType, queryStr, out)
      }

      method == "POST" && path == "/v1/audio/music/stop" -> {
        stopMusicPlayback()
        writeJson(out, 200, "OK", JSONObject().put("ok", true).put("playing", false).toString())
      }

      method == "POST" && path == "/v1/audio/music/pause" -> {
        pauseMusicPlayback()
        writeJson(out, 200, "OK", JSONObject().put("ok", true).put("paused", true).toString())
      }

      method == "POST" && path == "/v1/audio/music/resume" -> {
        resumeMusicPlayback()
        writeJson(out, 200, "OK", JSONObject().put("ok", true).put("paused", false).toString())
      }

      method == "POST" && path == "/v1/audio/music/volume" -> {
        handleMusicVolume(bodyBytes, queryStr, out)
      }

      method == "GET" && path == "/v1/audio/music/status" -> {
        handleMusicStatus(out)
      }

      else -> {
        writeJson(out, 404, "Not Found", JSONObject().put("error", "not found: $path").toString())
      }
    }
  }

  private fun handleAudioTranscriptions(bodyBytes: ByteArray, contentType: String, out: OutputStream) {
    val wavBytes: ByteArray
    val promptText: String
    val requestedModel: String
    val useCpu: Boolean

    if (contentType.contains("application/json")) {
      val req = try {
        JSONObject(String(bodyBytes, Charsets.UTF_8))
      } catch (e: Exception) {
        writeJson(out, 400, "Bad Request", JSONObject().put("error", "invalid JSON: ${e.message}").toString())
        return
      }
      val b64 = req.optString("audio_base64", req.optString("audio", ""))
      val decoded = decodeBase64Payload(b64)
      if (decoded == null || decoded.isEmpty()) {
        writeJson(out, 400, "Bad Request", JSONObject().put("error", "audio_base64 (16kHz mono WAV) is required").toString())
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
        writeJson(out, 400, "Bad Request", JSONObject().put("error", "WAV body too small").toString())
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
      )
      return
    }

    val t0 = System.currentTimeMillis()
    val text = try {
      synchronized(engineLock) {
        val engine = getOrLoadEngine(modelFile, useCpu = useCpu, maxNumTokens = 4096)
        if (!activeAudio) {
          writeJson(
            out,
            400,
            "Bad Request",
            JSONObject().put("error", "Loaded model ${modelFile.name} does not have audioBackend enabled").toString(),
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
    writeJson(out, 200, "OK", resp.toString())
  }

  private fun handleChatCompletions(bodyBytes: ByteArray, out: OutputStream) {
    val req = try {
      JSONObject(String(bodyBytes, Charsets.UTF_8))
    } catch (e: Exception) {
      writeJson(out, 400, "Bad Request", JSONObject().put("error", "invalid JSON: ${e.message}").toString())
      return
    }

    val requestedModel = req.optString("model", "")
    val modelFile = pickModelFile(requestedModel)
    if (modelFile == null) {
      writeJson(
        out,
        404,
        "Not Found",
        JSONObject().put("error", "No downloaded .litertlm or .task model found in AI Edge Gallery").toString(),
      )
      return
    }

    val messagesArr = req.optJSONArray("messages")
    if (messagesArr == null || messagesArr.length() == 0) {
      writeJson(out, 400, "Bad Request", JSONObject().put("error", "messages array is required").toString())
      return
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
      writeJson(out, 400, "Bad Request", JSONObject().put("error", "no user message provided").toString())
      return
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
    val contextSize = req.optInt("max_context_tokens", 4096).coerceIn(1024, 8192)
    val useCpu = req.optString("backend", "gpu").equals("cpu", ignoreCase = true)

    val enableThinking = req.optBoolean("enable_thinking", false)
    val thinkingBudget = if (enableThinking) {
      req.optInt("thinking_budget", 1024).coerceIn(64, 4096)
    } else {
      0
    }

    val sessionId = req.optString("session_id", "").trim()
    val resetRequested = req.optBoolean("reset_session", false)

    val t0 = System.currentTimeMillis()
    var replyText = ""
    var thoughtText = ""

    try {
      synchronized(engineLock) {
        val engine = getOrLoadEngine(modelFile, useCpu = useCpu, maxNumTokens = contextSize)

        if (lastTurn.imagesPng.isNotEmpty() && !activeVision) {
          writeJson(
            out,
            400,
            "Bad Request",
            JSONObject().put("error", "Model ${modelFile.name} initialized without visionBackend; cannot process image_url").toString(),
          )
          return
        }
        if (lastTurn.audiosWav.isNotEmpty() && !activeAudio) {
          writeJson(
            out,
            400,
            "Bad Request",
            JSONObject().put("error", "Model ${modelFile.name} initialized without audioBackend; cannot process input_audio").toString(),
          )
          return
        }

        val lastContents = buildContentsForTurn(lastTurn)
        val wantReuse = sessionId.isNotEmpty() && !lastTurn.hasMedia()
        val sessionSig = "${modelFile.absolutePath}|$activeBackendName|${systemText.hashCode()}|$enableThinking|$thinkingBudget"

        fun runFreshConversation(): Message {
          val conv = engine.createConversation(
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
          if (wantReuse) {
            clearCachedSessionLocked()
            val msg = try {
              conv.sendMessage(lastContents)
            } catch (e: Exception) {
              runCatching { conv.close() }
              throw e
            }
            cachedConv = conv
            cachedSessionId = sessionId
            cachedSessionSig = sessionSig
            cachedTurnCount = 1
            return msg
          } else {
            return try {
              conv.sendMessage(lastContents)
            } finally {
              runCatching { conv.close() }
            }
          }
        }

        val msg = if (wantReuse && !resetRequested && cachedConv != null && cachedSessionId == sessionId && cachedSessionSig == sessionSig && cachedTurnCount < 16) {
          try {
            val m = cachedConv!!.sendMessage(lastContents)
            cachedTurnCount += 1
            m
          } catch (e: Exception) {
            Log.w(TAG, "Cached session [$sessionId] failed (${e.message}), rebuilding fresh conversation")
            clearCachedSessionLocked()
            runFreshConversation()
          }
        } else {
          if (resetRequested) clearCachedSessionLocked()
          runFreshConversation()
        }

        replyText = msg.toString().trim()
        thoughtText = runCatching { msg.channels["thought"]?.trim().orEmpty() }.getOrDefault("")
      }
    } catch (e: Exception) {
      Log.e(TAG, "Inference failed", e)
      writeJson(
        out,
        500,
        "Internal Server Error",
        JSONObject().put("error", "${e.javaClass.simpleName}: ${e.message}").toString(),
      )
      return
    }

    val dtMs = System.currentTimeMillis() - t0
    Log.i(
      TAG,
      "chat/completions (${modelFile.name}, imgs=${lastTurn.imagesPng.size}, aud=${lastTurn.audiosWav.size}, think=$enableThinking) -> ${replyText.length} chars (+${thoughtText.length} thought) in ${dtMs}ms",
    )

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
      put("finish_reason", "stop")
    }
    val resp = JSONObject().apply {
      put("id", "chatcmpl-${UUID.randomUUID().toString().take(12)}")
      put("object", "chat.completion")
      put("created", System.currentTimeMillis() / 1000L)
      put("model", modelFile.name)
      put("elapsed_ms", dtMs)
      put("choices", JSONArray().put(choice))
    }
    writeJson(out, 200, "OK", resp.toString())
  }


  // ============================================================================
  //  NATIVE ANDROID AUDIO SPEAKER (v6: Voice via AudioTrack + Music via MediaPlayer)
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

  private fun handleMusicVolume(bodyBytes: ByteArray, query: String, out: OutputStream) {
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
    writeJson(out, 200, "OK", JSONObject().put("ok", true).put("volume", v.toDouble()).toString())
  }

  private fun handleMusicStatus(out: OutputStream) {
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
    writeJson(out, 200, "OK", resp.toString())
  }

  private fun handleMusicPlay(bodyBytes: ByteArray, contentType: String, query: String, out: OutputStream) {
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
        writeJson(out, 400, "Bad Request", JSONObject().put("error", "invalid JSON: ${e.message}").toString())
        return
      }
    }

    val v = (vol ?: musicVolume).let { if (it > 1.5f) it / 100f else it }.coerceIn(0.05f, 1f)
    val musicFile = File(ctx.cacheDir, "lan_music_current.audio")

    if (streamUrl == null) {
      if (bodyBytes.size < 1024) {
        writeJson(out, 400, "Bad Request", JSONObject().put("error", "audio payload too small").toString())
        return
      }
      try {
        FileOutputStream(musicFile).use { it.write(bodyBytes) }
      } catch (e: Exception) {
        writeJson(out, 500, "Internal Server Error", JSONObject().put("error", "write failed: ${e.message}").toString())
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
      )
    } catch (e: Exception) {
      Log.e(TAG, "LAN music play failed", e)
      writeJson(
        out,
        500,
        "Internal Server Error",
        JSONObject().put("error", "MediaPlayer failed: ${e.message}").toString(),
      )
    }
  }

  private fun parseWavHeader(raw: ByteArray): Triple<Int, Int, Int> {
    // Returns Triple(sampleRate, channels, pcmDataOffset)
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

  private fun playVoiceWavSync(wavBytes: ByteArray, vol: Float) {
    val (sampleRate, channels, offset) = parseWavHeader(wavBytes)
    val pcmLen = wavBytes.size - offset
    if (pcmLen <= 32) return

    synchronized(musicLock) {
      voicePlayingCount += 1
      updateMusicGainLocked()
    }
    try {
      synchronized(voiceLock) {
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
        try {
          val g = vol.coerceIn(0.05f, 1f)
          track.setVolume(g)
          track.play()
          var pos = offset
          while (pos < wavBytes.size && running.get()) {
            val chunk = minOf(8192, wavBytes.size - pos)
            val written = track.write(wavBytes, pos, chunk)
            if (written <= 0) break
            pos += written
          }
          runCatching { track.stop() }
        } finally {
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

  private fun handleAudioPlay(bodyBytes: ByteArray, contentType: String, query: String, out: OutputStream) {
    var vol = parseQueryParam(query, "volume")?.toFloatOrNull() ?: 1.0f
    val wavBytes: ByteArray
    if (contentType.contains("application/json")) {
      try {
        val j = JSONObject(String(bodyBytes, Charsets.UTF_8))
        val b64 = j.optString("audio_base64", j.optString("audio", ""))
        wavBytes = decodeBase64Payload(b64) ?: ByteArray(0)
        if (j.has("volume")) vol = j.getDouble("volume").toFloat()
      } catch (e: Exception) {
        writeJson(out, 400, "Bad Request", JSONObject().put("error", "invalid JSON: ${e.message}").toString())
        return
      }
    } else {
      wavBytes = bodyBytes
    }
    if (wavBytes.size < 44) {
      writeJson(out, 400, "Bad Request", JSONObject().put("error", "WAV/PCM audio payload required").toString())
      return
    }
    val g = (if (vol > 1.5f) vol / 100f else vol).coerceIn(0.05f, 1f)
    Thread({ runCatching { playVoiceWavSync(wavBytes, g) } }, "gallery-voice-play").apply { isDaemon = true }.start()
    writeJson(out, 200, "OK", JSONObject().put("ok", true).put("bytes", wavBytes.size).toString())
  }

  companion object {
    private const val TAG = "GalleryLanApi"
    const val API_VERSION = "v6-multimodal-speaker"
    const val DEFAULT_PORT = 8770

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
