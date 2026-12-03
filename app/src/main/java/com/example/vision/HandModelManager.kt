package com.example.vision

import android.content.Context
import android.net.Uri
import java.io.File
import java.io.FileOutputStream
import java.net.HttpURLConnection
import java.net.URL
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.util.concurrent.atomic.AtomicBoolean
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext

sealed interface HandModelState {
  data object NotInstalled : HandModelState
  data class Downloading(val progress: Float) : HandModelState
  data class Ready(val sourceLabel: String, val sizeBytes: Long) : HandModelState
  data class Error(val message: String) : HandModelState
}

/**
 * Manages the MediaPipe `hand_landmarker.task` neural bundle:
 * automatically downloads from official Google Storage on first launch into app-private storage,
 * supports pre-bundled APK assets, and preserves Storage Access Framework (.task) import.
 */
object HandModelManager {
  private const val ASSET_NAME = "hand_landmarker.task"
  private val OFFICIAL_MODEL_URLS =
    listOf(
      "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/latest/hand_landmarker.task",
      "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task",
    )

  private val _state = MutableStateFlow<HandModelState>(HandModelState.NotInstalled)
  val state: StateFlow<HandModelState> = _state.asStateFlow()

  private val autoDownloadTriggered = AtomicBoolean(false)

  @Volatile var modelGeneration: Int = 0
    private set

  private fun localModelFile(context: Context): File {
    val dir = File(context.filesDir, "models")
    if (!dir.exists()) dir.mkdirs()
    return File(dir, ASSET_NAME)
  }

  fun refreshState(context: Context): HandModelState {
    val hasAsset =
      runCatching {
          context.assets.open(ASSET_NAME).use { stream -> stream.available() > 50_000 }
        }
        .getOrDefault(false)
    if (hasAsset) {
      val size = runCatching { context.assets.openFd(ASSET_NAME).length }.getOrDefault(7_500_000L)
      val ready = HandModelState.Ready("Incluido en APK", size)
      _state.value = ready
      return ready
    }

    val file = localModelFile(context)
    if (file.exists() && file.length() > 100_000L) {
      val ready = HandModelState.Ready("Local instalado", file.length())
      _state.value = ready
      return ready
    }

    if (_state.value !is HandModelState.Downloading) {
      _state.value = HandModelState.NotInstalled
    }
    return _state.value
  }

  /**
   * Automatically triggers background download on startup if no local model exists.
   * Idempotent across ViewModel / Service initialization calls.
   */
  fun ensureAutoDownloadStarted(context: Context, scope: CoroutineScope) {
    val current = refreshState(context)
    if (current is HandModelState.Ready || current is HandModelState.Downloading) return
    if (autoDownloadTriggered.compareAndSet(false, true)) {
      val appCtx = context.applicationContext
      scope.launch(Dispatchers.IO) { downloadOfficialModel(appCtx) }
    }
  }

  fun loadModelBuffer(context: Context): ByteBuffer? {
    runCatching {
      context.assets.open(ASSET_NAME).use { input ->
        val bytes = input.readBytes()
        if (bytes.size > 100_000) {
          return ByteBuffer.allocateDirect(bytes.size).apply {
            order(ByteOrder.nativeOrder())
            put(bytes)
            rewind()
          }
        }
      }
    }

    val file = localModelFile(context)
    if (file.exists() && file.length() > 100_000L) {
      return runCatching {
        val bytes = file.readBytes()
        ByteBuffer.allocateDirect(bytes.size).apply {
          order(ByteOrder.nativeOrder())
          put(bytes)
          rewind()
        }
      }.getOrNull()
    }
    return null
  }

  suspend fun downloadOfficialModel(context: Context) {
    if (_state.value is HandModelState.Downloading) return
    _state.value = HandModelState.Downloading(0.02f)

    val result =
      withContext(Dispatchers.IO) {
        val targetFile = localModelFile(context)
        var lastError: HandModelState.Error? = null

        for (urlString in OFFICIAL_MODEL_URLS) {
          val tempFile = File(targetFile.parentFile, "$ASSET_NAME.tmp")
          var connection: HttpURLConnection? = null
          try {
            connection =
              (URL(urlString).openConnection() as HttpURLConnection).apply {
                connectTimeout = 15_000
                readTimeout = 30_000
                instanceFollowRedirects = true
              }
            val code = connection.responseCode
            if (code !in 200..299) {
              lastError = HandModelState.Error("Error HTTP $code al descargar modelo")
              continue
            }
            val totalBytes = connection.contentLengthLong.coerceAtLeast(7_500_000L)
            var downloaded = 0L
            connection.inputStream.use { input ->
              FileOutputStream(tempFile).use { output ->
                val buffer = ByteArray(16_384)
                var read = input.read(buffer)
                while (read != -1) {
                  output.write(buffer, 0, read)
                  downloaded += read
                  _state.value =
                    HandModelState.Downloading(
                      (downloaded.toFloat() / totalBytes).coerceIn(0.02f, 0.99f)
                    )
                  read = input.read(buffer)
                }
              }
            }
            if (tempFile.length() < 500_000L) {
              tempFile.delete()
              lastError = HandModelState.Error("Archivo de modelo incompleto")
              continue
            }
            if (targetFile.exists()) targetFile.delete()
            tempFile.renameTo(targetFile)
            modelGeneration++
            return@withContext HandModelState.Ready(
              "Auto-descargado (${targetFile.length() / 1_048_576} MB)",
              targetFile.length(),
            )
          } catch (t: Throwable) {
            tempFile.delete()
            lastError =
              HandModelState.Error(
                "Sin conexión o error de red: ${t.localizedMessage ?: "desconocido"}"
              )
          } finally {
            connection?.disconnect()
          }
        }
        lastError ?: HandModelState.Error("No se pudo descargar el modelo neuronal")
      }
    _state.value = result
  }

  suspend fun importFromUri(context: Context, uri: Uri) {
    _state.value = HandModelState.Downloading(0.3f)
    val result =
      withContext(Dispatchers.IO) {
        val targetFile = localModelFile(context)
        val tempFile = File(targetFile.parentFile, "$ASSET_NAME.import.tmp")
        try {
          context.contentResolver.openInputStream(uri)?.use { input ->
            FileOutputStream(tempFile).use { output -> input.copyTo(output) }
          } ?: return@withContext HandModelState.Error("No se pudo abrir el archivo seleccionado")

          if (tempFile.length() < 100_000L) {
            tempFile.delete()
            return@withContext HandModelState.Error("El archivo no es un hand_landmarker.task válido")
          }
          if (targetFile.exists()) targetFile.delete()
          tempFile.renameTo(targetFile)
          modelGeneration++
          HandModelState.Ready("Importado local", targetFile.length())
        } catch (t: Throwable) {
          tempFile.delete()
          HandModelState.Error("Error importando: ${t.localizedMessage ?: "archivo inválido"}")
        }
      }
    _state.value = result
  }

  fun deleteLocalModel(context: Context) {
    autoDownloadTriggered.set(false)
    localModelFile(context).delete()
    modelGeneration++
    refreshState(context)
  }
}
