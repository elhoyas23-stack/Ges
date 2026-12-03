package com.example.vision

import android.graphics.Bitmap
import android.graphics.Matrix
import androidx.camera.core.ImageProxy
import com.example.model.NormalizedPoint
import com.example.model.NormalizedRect
import kotlin.math.abs
import kotlin.math.max
import kotlin.math.min

/**
 * Constant-velocity 2D Kalman Filter tracking normalized state [x, y, vx, vy].
 * Predicts hand location between frames and smooths noisy measurements.
 */
class KalmanFilter2D(
  private val processNoisePos: Float = 0.0005f,
  private val processNoiseVel: Float = 2.0f,
  private val baseMeasurementNoise: Float = 0.0015f,
) {
  var x = 0.5f
    private set
  var y = 0.5f
    private set
  var vx = 0f
    private set
  var vy = 0f
    private set

  private var initialized = false

  // Diagonalized decoupled X and Y 2x2 covariances: [p_pos, p_cov, p_vel]
  private var px00 = 0.2f
  private var px01 = 0f
  private var px11 = 2.5f

  private var py00 = 0.2f
  private var py01 = 0f
  private var py11 = 2.5f

  fun isInitialized(): Boolean = initialized

  fun reset() {
    initialized = false
    x = 0.5f
    y = 0.5f
    vx = 0f
    vy = 0f
    px00 = 0.2f
    px01 = 0f
    px11 = 2.5f
    py00 = 0.2f
    py01 = 0f
    py11 = 2.5f
  }

  fun predict(dtSec: Float): NormalizedPoint {
    if (!initialized) return NormalizedPoint(x, y)
    val dt = dtSec.coerceIn(0.005f, 0.25f)

    // State predict: x = x + vx * dt
    x = (x + vx * dt).coerceIn(0f, 1f)
    y = (y + vy * dt).coerceIn(0f, 1f)

    // Covariance predict F * P * F^T + Q
    val newPx00 = px00 + 2f * dt * px01 + dt * dt * px11 + processNoisePos
    val newPx01 = px01 + dt * px11
    val newPx11 = px11 + processNoiseVel * dt
    px00 = newPx00
    px01 = newPx01
    px11 = newPx11

    val newPy00 = py00 + 2f * dt * py01 + dt * dt * py11 + processNoisePos
    val newPy01 = py01 + dt * py11
    val newPy11 = py11 + processNoiseVel * dt
    py00 = newPy00
    py01 = newPy01
    py11 = newPy11

    return NormalizedPoint(x, y)
  }

  fun update(measX: Float, measY: Float, measurementNoiseScale: Float = 1f): NormalizedPoint {
    val mx = measX.coerceIn(0f, 1f)
    val my = measY.coerceIn(0f, 1f)
    if (!initialized) {
      x = mx
      y = my
      vx = 0f
      vy = 0f
      px00 = 0.02f
      px01 = 0f
      px11 = 2.5f
      py00 = 0.02f
      py01 = 0f
      py11 = 2.5f
      initialized = true
      return NormalizedPoint(x, y)
    }

    val r = baseMeasurementNoise * measurementNoiseScale.coerceIn(0.2f, 8f)

    // Update X axis
    val sx = (px00 + r).coerceAtLeast(1e-6f)
    val kx0 = px00 / sx
    val kx1 = px01 / sx
    val innovX = mx - x
    x = (x + kx0 * innovX).coerceIn(0f, 1f)
    vx += kx1 * innovX
    val oldPx00 = px00
    val oldPx01 = px01
    px00 = (1f - kx0) * oldPx00
    px01 = (1f - kx0) * oldPx01
    px11 = (px11 - kx1 * oldPx01).coerceAtLeast(1e-5f)

    // Update Y axis
    val sy = (py00 + r).coerceAtLeast(1e-6f)
    val ky0 = py00 / sy
    val ky1 = py01 / sy
    val innovY = my - y
    y = (y + ky0 * innovY).coerceIn(0f, 1f)
    vy += ky1 * innovY
    val oldPy00 = py00
    val oldPy01 = py01
    py00 = (1f - ky0) * oldPy00
    py01 = (1f - ky0) * oldPy01
    py11 = (py11 - ky1 * oldPy01).coerceAtLeast(1e-5f)

    return NormalizedPoint(x, y)
  }
}

/**
 * Predictive Region-of-Interest (ROI) tracker powered by KalmanFilter2D.
 * Crops zoomed-in Bitmaps around the predicted hand position so distant hands
 * preserve high landmark resolution while ignoring background clutter.
 */
class KalmanRoiTracker {
  private val kalman = KalmanFilter2D()
  private var lastUpdateMs = 0L
  private var missedFrames = 0
  private var estWidth = 0.36f
  private var estHeight = 0.42f

  companion object {
    private const val MAX_MISSED_FRAMES = 6
    private const val MIN_ROI_SPAN = 0.26f
  }

  fun reset() {
    kalman.reset()
    lastUpdateMs = 0L
    missedFrames = 0
    estWidth = 0.36f
    estHeight = 0.42f
  }

  fun predictNextRoi(nowMs: Long): NormalizedRect? {
    if (!kalman.isInitialized()) return null
    val dtSec =
      if (lastUpdateMs > 0L) ((nowMs - lastUpdateMs) / 1000f).coerceIn(0.01f, 0.2f) else 0.06f
    val predictedCenter = kalman.predict(dtSec)
    lastUpdateMs = nowMs

    // Inflate box smoothly during misses and shift slightly along velocity vector
    val missExpansion = 1f + missedFrames * 0.14f
    val velLeadX = (kalman.vx * 0.04f).coerceIn(-0.08f, 0.08f)
    val velLeadY = (kalman.vy * 0.04f).coerceIn(-0.08f, 0.08f)
    val halfW = ((estWidth * 0.5f) * missExpansion + abs(velLeadX) * 0.5f).coerceIn(
      MIN_ROI_SPAN * 0.5f,
      0.5f,
    )
    val halfH = ((estHeight * 0.5f) * missExpansion + abs(velLeadY) * 0.5f).coerceIn(
      MIN_ROI_SPAN * 0.5f,
      0.5f,
    )

    val cx = (predictedCenter.x + velLeadX).coerceIn(halfW, 1f - halfW)
    val cy = (predictedCenter.y + velLeadY).coerceIn(halfH, 1f - halfH)

    val roi =
      NormalizedRect(
        left = (cx - halfW).coerceIn(0f, 1f),
        top = (cy - halfH).coerceIn(0f, 1f),
        right = (cx + halfW).coerceIn(0f, 1f),
        bottom = (cy + halfH).coerceIn(0f, 1f),
      )
    return if (roi.width >= 0.85f && roi.height >= 0.85f) null else roi
  }

  fun observeHandBounds(bounds: NormalizedRect, nowMs: Long, isHighConfidence: Boolean) {
    val dtSec =
      if (lastUpdateMs > 0L) ((nowMs - lastUpdateMs) / 1000f).coerceIn(0.01f, 0.2f) else 0.06f
    if (!kalman.isInitialized()) {
      kalman.update(bounds.centerX, bounds.centerY, 1f)
    } else {
      kalman.predict(dtSec)
      val noiseScale = if (isHighConfidence) 0.7f else 2.2f
      kalman.update(bounds.centerX, bounds.centerY, noiseScale)
    }
    lastUpdateMs = nowMs
    missedFrames = 0

    // Margin around tight hand landmarks (1.65x span, minimum MIN_ROI_SPAN)
    val targetW = max(MIN_ROI_SPAN, bounds.width * 1.65f).coerceAtMost(0.95f)
    val targetH = max(MIN_ROI_SPAN, bounds.height * 1.65f).coerceAtMost(0.95f)
    estWidth = estWidth * 0.70f + targetW * 0.30f
    estHeight = estHeight * 0.70f + targetH * 0.30f
  }

  fun onHandMissed() {
    if (!kalman.isInitialized()) return
    missedFrames++
    if (missedFrames > MAX_MISSED_FRAMES) {
      reset()
    }
  }

  fun currentVelocity(): Pair<Float, Float> = kalman.vx to kalman.vy

  /**
   * Maps a point normalized inside [roi] ([0..1]) back to full-frame HUD coordinates [0..1].
   */
  fun mapRoiPointToFrame(ptX: Float, ptY: Float, roi: NormalizedRect?): NormalizedPoint {
    if (roi == null) return NormalizedPoint(ptX.coerceIn(0f, 1f), ptY.coerceIn(0f, 1f))
    val fx = (roi.left + ptX * roi.width).coerceIn(0f, 1f)
    val fy = (roi.top + ptY * roi.height).coerceIn(0f, 1f)
    return NormalizedPoint(fx, fy)
  }

  /**
   * Converts ImageProxy -> rotated/mirrored upright Bitmap, then slices to [roi] if small enough
   * to zoom detail into the MediaPipe 21-point detector. Caller owns recycling the returned Bitmap.
   */
  fun extractUprightRoiBitmap(
    imageProxy: ImageProxy,
    rotationDegrees: Int,
    mirrorHorizontal: Boolean,
    roi: NormalizedRect?,
  ): Pair<Bitmap, NormalizedRect?>? {
    val rawBitmap = runCatching { imageProxy.toBitmap() }.getOrNull() ?: return null
    val matrix = Matrix()
    if (rotationDegrees != 0) {
      matrix.postRotate(rotationDegrees.toFloat())
    }
    if (mirrorHorizontal) {
      matrix.postScale(-1f, 1f)
    }
    val upright =
      try {
        if (matrix.isIdentity) {
          rawBitmap
        } else {
          Bitmap.createBitmap(rawBitmap, 0, 0, rawBitmap.width, rawBitmap.height, matrix, false)
            .also { created -> if (created !== rawBitmap) rawBitmap.recycle() }
        }
      } catch (_: Throwable) {
        rawBitmap.recycle()
        return null
      }

    if (roi == null || (roi.width > 0.78f && roi.height > 0.78f)) {
      return upright to null
    }

    val w = upright.width
    val h = upright.height
    val cropLeft = (roi.left * w).toInt().coerceIn(0, (w - 32).coerceAtLeast(0))
    val cropTop = (roi.top * h).toInt().coerceIn(0, (h - 32).coerceAtLeast(0))
    val cropRight = (roi.right * w).toInt().coerceIn(cropLeft + 32, w)
    val cropBottom = (roi.bottom * h).toInt().coerceIn(cropTop + 32, h)
    val cropW = (cropRight - cropLeft).coerceAtLeast(32).coerceAtMost(w - cropLeft)
    val cropH = (cropBottom - cropTop).coerceAtLeast(32).coerceAtMost(h - cropTop)

    return try {
      val cropped = Bitmap.createBitmap(upright, cropLeft, cropTop, cropW, cropH)
      if (cropped !== upright) upright.recycle()
      val actualRoi =
        NormalizedRect(
          left = cropLeft.toFloat() / w,
          top = cropTop.toFloat() / h,
          right = (cropLeft + cropW).toFloat() / w,
          bottom = (cropTop + cropH).toFloat() / h,
        )
      cropped to actualRoi
    } catch (_: Throwable) {
      upright to null
    }
  }
}

/**
 * Zero-GC-stall pooled Bitmap transformer.
 * Copies CameraX RGBA_8888 native buffers into a cached raw Bitmap and draws upright (rotated +
 * optionally mirrored) into a fixed-dimension pooled Bitmap for MediaPipe RunningMode.VIDEO and
 * ML Kit Face/Pose without per-frame Bitmap heap churn.
 */
class PooledUprightExtractor {
  private var rawPoolBitmap: Bitmap? = null
  private var uprightPoolBitmap: Bitmap? = null
  private var packedRgbaScratch: ByteArray? = null
  private var packedRgbaBuffer: java.nio.ByteBuffer? = null
  private var uprightCanvas: android.graphics.Canvas? = null
  private val transformMatrix = Matrix()
  private val drawPaint = android.graphics.Paint(android.graphics.Paint.FILTER_BITMAP_FLAG)

  @Synchronized
  fun acquireUprightBitmap(
    imageProxy: ImageProxy,
    rotationDegrees: Int,
    mirrorHorizontal: Boolean,
  ): Bitmap? {
    val srcW = imageProxy.width
    val srcH = imageProxy.height
    if (srcW <= 0 || srcH <= 0) return null

    val rawBitmap = copyImageProxyIntoRawPool(imageProxy, srcW, srcH) ?: return null
    val swapAxes = rotationDegrees == 90 || rotationDegrees == 270
    val dstW = if (swapAxes) srcH else srcW
    val dstH = if (swapAxes) srcW else srcH

    val existingUpright = uprightPoolBitmap
    val upright =
      if (
        existingUpright != null &&
          !existingUpright.isRecycled &&
          existingUpright.width == dstW &&
          existingUpright.height == dstH
      ) {
        existingUpright
      } else {
        existingUpright?.recycle()
        Bitmap.createBitmap(dstW, dstH, Bitmap.Config.ARGB_8888).also {
          uprightPoolBitmap = it
          uprightCanvas = android.graphics.Canvas(it)
        }
      }

    val canvas = uprightCanvas ?: android.graphics.Canvas(upright).also { uprightCanvas = it }
    transformMatrix.reset()
    transformMatrix.postTranslate(-srcW * 0.5f, -srcH * 0.5f)
    if (rotationDegrees != 0) {
      transformMatrix.postRotate(rotationDegrees.toFloat())
    }
    if (mirrorHorizontal) {
      transformMatrix.postScale(-1f, 1f)
    }
    transformMatrix.postTranslate(dstW * 0.5f, dstH * 0.5f)

    canvas.drawBitmap(rawBitmap, transformMatrix, drawPaint)
    return upright
  }

  private fun copyImageProxyIntoRawPool(
    imageProxy: ImageProxy,
    srcW: Int,
    srcH: Int,
  ): Bitmap? {
    val planes = imageProxy.planes
    val isSingleRgba =
      planes.size == 1 || imageProxy.format == android.graphics.PixelFormat.RGBA_8888

    if (!isSingleRgba || planes.isEmpty()) {
      return runCatching { imageProxy.toBitmap() }.getOrNull()?.also { fallbackBmp ->
        rawPoolBitmap?.takeIf { it !== fallbackBmp && !it.isRecycled }?.recycle()
        rawPoolBitmap = fallbackBmp
      }
    }

    val existingRaw = rawPoolBitmap
    val raw =
      if (
        existingRaw != null &&
          !existingRaw.isRecycled &&
          existingRaw.width == srcW &&
          existingRaw.height == srcH
      ) {
        existingRaw
      } else {
        existingRaw?.recycle()
        Bitmap.createBitmap(srcW, srcH, Bitmap.Config.ARGB_8888).also { rawPoolBitmap = it }
      }

    val plane0 = planes[0]
    val buf = plane0.buffer
    val rowStride = plane0.rowStride
    val pixelStride = plane0.pixelStride
    val tightRowBytes = srcW * 4
    val neededBytes = tightRowBytes * srcH

    buf.rewind()
    return try {
      if (pixelStride == 4 && rowStride == tightRowBytes && buf.remaining() >= neededBytes) {
        raw.copyPixelsFromBuffer(buf)
        raw
      } else if (pixelStride == 4 && rowStride >= tightRowBytes) {
        val packed =
          packedRgbaBuffer?.takeIf { it.capacity() >= neededBytes }
            ?: java.nio.ByteBuffer.allocateDirect(neededBytes).also { packedRgbaBuffer = it }
        val rowScratch =
          packedRgbaScratch?.takeIf { it.size >= tightRowBytes }
            ?: ByteArray(tightRowBytes).also { packedRgbaScratch = it }
        packed.clear()
        for (row in 0 until srcH) {
          val rowOffset = row * rowStride
          if (rowOffset + tightRowBytes <= buf.limit()) {
            buf.position(rowOffset)
            buf.get(rowScratch, 0, tightRowBytes)
            packed.put(rowScratch, 0, tightRowBytes)
          }
        }
        packed.rewind()
        raw.copyPixelsFromBuffer(packed)
        raw
      } else {
        runCatching { imageProxy.toBitmap() }.getOrNull()
      }
    } catch (_: Throwable) {
      runCatching { imageProxy.toBitmap() }.getOrNull()
    }
  }

  @Synchronized
  fun recycle() {
    runCatching { rawPoolBitmap?.recycle() }
    runCatching { uprightPoolBitmap?.recycle() }
    rawPoolBitmap = null
    uprightPoolBitmap = null
    uprightCanvas = null
    packedRgbaScratch = null
    packedRgbaBuffer = null
  }
}
