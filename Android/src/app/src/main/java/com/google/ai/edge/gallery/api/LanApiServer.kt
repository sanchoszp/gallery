package com.google.ai.edge.gallery.api

import android.content.Context
import android.util.Log
import com.google.ai.edge.litertlm.ActivationDataType
import com.google.ai.edge.litertlm.Backend
import com.google.ai.edge.litertlm.Contents
import com.google.ai.edge.litertlm.ConversationConfig
import com.google.ai.edge.litertlm.Engine
import com.google.ai.edge.litertlm.EngineConfig
import com.google.ai.edge.litertlm.ExperimentalApi
import com.google.ai.edge.litertlm.ExperimentalFlags
import com.google.ai.edge.litertlm.ModelInfo
import com.google.ai.edge.litertlm.Message
import com.google.ai.edge.litertlm.SamplerConfig
import java.io.BufferedInputStream
import java.io.ByteArrayOutputStream
import java.io.File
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
 * Lightweight OpenAI-compatible LAN HTTP API server (port 8770) running LiteRT-LM on Adreno GPU.
 *
 * Endpoints:
 *   GET  /health               -> server & loaded model status
 *   GET  /v1/models            -> list of downloaded .litertlm / .task models on the phone
 *   POST /v1/chat/completions  -> OpenAI-compatible chat completion (GPU default, keeps NPU free)
 *   POST /unload               -> close LiteRT-LM Engine and free GPU/RAM immediately
 */
class LanApiServer(
  private val ctx: Context,
  private val port: Int = DEFAULT_PORT,
  private val onStatus: (String) -> Unit = {},
) {
  private var serverSocket: ServerSocket? = null
  private val running = AtomicBoolean(false)
  private val workers = Executors.newFixedThreadPool(4)

  private val engineLock = Any()
  private var activeEngine: Engine? = null
  private var activeModelPath: String? = null
  private var activeModelName: String? = null
  private var activeBackendName: String = "gpu"
  private var activeSpeculative: Boolean = false
  private var activeActivationType: String = "default"

  fun start(): Int {
    val s = ServerSocket()
    s.reuseAddress = true
    s.bind(InetSocketAddress(InetAddress.getByName("0.0.0.0"), port), 16)
    serverSocket = s
    running.set(true)
    Thread({ acceptLoop(s) }, "gallery-api-accept").apply { isDaemon = true }.start()
    val url = lanUrl()
    Log.i(TAG, "LAN OpenAI API listening on $url")
    onStatus(url)
    return s.localPort
  }

  fun stop() {
    running.set(false)
    runCatching { serverSocket?.close() }
    serverSocket = null
    workers.shutdownNow()
    unloadEngine()
  }

  fun unloadEngine() {
    synchronized(engineLock) {
      runCatching { activeEngine?.close() }
      activeEngine = null
      activeModelPath = null
      activeModelName = null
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
      // Match e.g. "gemma-4-e4b" against "gemma-4-E4B-it.litertlm"
      val normQ = q.replace("_", "-")
      models.firstOrNull { it.name.lowercase(Locale.US).replace("_", "-").contains(normQ) }
        ?.let { return it }
    }
    // Default preference: Gemma 4 E4B -> Gemma 4 E2B -> any .litertlm -> first available
    return models.firstOrNull { it.name.lowercase(Locale.US).contains("gemma-4-e4b") }
      ?: models.firstOrNull { it.name.lowercase(Locale.US).contains("e4b") }
      ?: models.firstOrNull { it.name.lowercase(Locale.US).contains("gemma-4") }
      ?: models.firstOrNull { it.name.endsWith(".litertlm", ignoreCase = true) }
      ?: models.first()
  }

  @OptIn(ExperimentalApi::class)
  private fun getOrLoadEngine(modelFile: File, useCpu: Boolean, maxNumTokens: Int): Engine {
    val wantBackend = if (useCpu) "cpu" else "gpu"
    if (activeEngine != null && activeModelPath == modelFile.absolutePath && activeBackendName == wantBackend) {
      return activeEngine!!
    }
    runCatching { activeEngine?.close() }
    activeEngine = null
    activeModelPath = null
    activeModelName = null
    activeSpeculative = false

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
    val tryFp32 = !useCpu

    fun buildAndInit(actType: ActivationDataType?): Engine {
      val cfg = EngineConfig(
        modelPath = modelFile.absolutePath,
        backend = backend,
        visionBackend = null,
        audioBackend = null,
        maxNumTokens = clampedTokens,
        cacheDir = cacheDir,
        activationDataType = actType,
      )
      ExperimentalFlags.enableSpeculativeDecoding = supportsSpeculative
      val e = Engine(cfg)
      try {
        e.initialize()
      } finally {
        ExperimentalFlags.enableSpeculativeDecoding = false
      }
      return e
    }

    var usedActType = "default"
    val eng = if (tryFp32) {
      Log.i(TAG, "Loading ${modelFile.name} on $wantBackend with FLOAT32 activations (maxNumTokens=$clampedTokens, speculative=$supportsSpeculative)...")
      try {
        usedActType = "float32"
        buildAndInit(ActivationDataType.FLOAT32)
      } catch (e: Exception) {
        Log.w(TAG, "FLOAT32 activation init failed (${e.message}), falling back to model default activations")
        usedActType = "default"
        buildAndInit(null)
      }
    } else {
      Log.i(TAG, "Loading ${modelFile.name} on $wantBackend (maxNumTokens=$clampedTokens, speculative=$supportsSpeculative)...")
      buildAndInit(null)
    }

    activeEngine = eng
    activeModelPath = modelFile.absolutePath
    activeModelName = modelFile.name
    activeBackendName = wantBackend
    activeSpeculative = supportsSpeculative
    activeActivationType = usedActType
    Log.i(TAG, "Loaded ${modelFile.name} on $wantBackend (activation=$usedActType, speculative=$supportsSpeculative)")
    return eng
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
    val maxBytes = 8L * 1024L * 1024L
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

  private fun extractMessageText(msgObj: JSONObject): String {
    val content = msgObj.opt("content") ?: return ""
    if (content is String) return content
    if (content is JSONArray) {
      val sb = StringBuilder()
      for (i in 0 until content.length()) {
        val part = content.optJSONObject(i) ?: continue
        if (part.optString("type") == "text") {
          val t = part.optString("text", "")
          if (t.isNotEmpty()) {
            if (sb.isNotEmpty()) sb.append("\n")
            sb.append(t)
          }
        }
      }
      return sb.toString()
    }
    return content.toString()
  }

  private fun handleClient(client: Socket) {
    client.soTimeout = 180_000
    val inp = BufferedInputStream(client.getInputStream(), 32768)
    val out = client.getOutputStream()

    val reqLine = readAsciiLine(inp) ?: return
    val parts = reqLine.split(" ")
    if (parts.size < 2) return
    val method = parts[0].uppercase(Locale.US)
    val path = parts[1].substringBefore('?')

    var contentLength = 0L
    while (true) {
      val line = readAsciiLine(inp) ?: return
      if (line.isEmpty()) break
      val colon = line.indexOf(':')
      if (colon > 0) {
        val k = line.substring(0, colon).trim()
        val v = line.substring(colon + 1).trim()
        if (k.equals("Content-Length", ignoreCase = true)) {
          contentLength = v.toLongOrNull() ?: 0L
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
          put("loaded_model", activeModelName ?: JSONObject.NULL)
          put("backend", activeBackendName)
          put("speculative_decoding", activeSpeculative)
          put("activation_type", activeActivationType)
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

      method == "POST" && path == "/v1/chat/completions" -> {
        handleChatCompletions(bodyBytes, out)
      }

      else -> {
        writeJson(out, 404, "Not Found", JSONObject().put("error", "not found: $path").toString())
      }
    }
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
    val turns = ArrayList<Pair<String, String>>()
    for (i in 0 until messagesArr.length()) {
      val m = messagesArr.optJSONObject(i) ?: continue
      val role = m.optString("role", "user").lowercase(Locale.US)
      val text = extractMessageText(m).trim()
      if (text.isEmpty()) continue
      if (role == "system") {
        systemParts.add(text)
      } else {
        turns.add(role to text)
      }
    }
    if (turns.isEmpty()) {
      writeJson(out, 400, "Bad Request", JSONObject().put("error", "no user message provided").toString())
      return
    }

    val lastTurn = turns.removeAt(turns.lastIndex)
    val initialMessages = turns.map { (role, text) ->
      if (role == "assistant" || role == "model") Message.model(text) else Message.user(text)
    }
    val systemInstruction = if (systemParts.isNotEmpty()) {
      Contents.of(systemParts.joinToString("\n\n"))
    } else {
      null
    }

    val temperature = req.optDouble("temperature", 0.45).coerceIn(0.0, 2.0)
    val topP = req.optDouble("top_p", 0.85).coerceIn(0.05, 1.0)
    val topK = req.optInt("top_k", 40).coerceIn(1, 256)
    val maxTokens = if (req.has("max_tokens")) req.optInt("max_tokens", 512).coerceIn(16, 4096) else null
    val contextSize = req.optInt("max_context_tokens", 4096).coerceIn(1024, 8192)
    val useCpu = req.optString("backend", "gpu").equals("cpu", ignoreCase = true)

    val t0 = System.currentTimeMillis()
    val replyText = try {
      synchronized(engineLock) {
        val engine = getOrLoadEngine(modelFile, useCpu = useCpu, maxNumTokens = contextSize)
        val conv = engine.createConversation(
          ConversationConfig(
            samplerConfig = SamplerConfig(
              topK = topK,
              topP = topP,
              temperature = temperature,
            ),
            systemInstruction = systemInstruction,
            initialMessages = initialMessages,
          )
        )
        try {
          val msg = conv.sendMessage(lastTurn.second, maxOutputToken = maxTokens)
          msg.toString().trim()
        } finally {
          runCatching { conv.close() }
        }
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
    Log.i(TAG, "chat/completions (${modelFile.name}) -> ${replyText.length} chars in ${dtMs}ms")

    val choice = JSONObject().apply {
      put("index", 0)
      put("message", JSONObject().put("role", "assistant").put("content", replyText))
      put("finish_reason", "stop")
    }
    val resp = JSONObject().apply {
      put("id", "chatcmpl-${UUID.randomUUID().toString().take(12)}")
      put("object", "chat.completion")
      put("created", System.currentTimeMillis() / 1000L)
      put("model", modelFile.name)
      put("choices", JSONArray().put(choice))
    }
    writeJson(out, 200, "OK", resp.toString())
  }

  companion object {
    private const val TAG = "GalleryLanApi"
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
