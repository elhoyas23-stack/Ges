package com.example.vision

import android.content.Context
import android.os.SystemClock
import androidx.annotation.OptIn
import androidx.camera.core.ExperimentalGetImage
import androidx.camera.core.ImageAnalysis
import androidx.camera.core.ImageProxy
import com.example.model.AnalogControlMode
import com.example.model.CalibrationSettings
import com.example.model.CustomGestureTemplate
import com.example.model.DetectionSource
import com.example.model.DetectorTelemetry
import com.example.model.DeviceAction
import com.example.model.GestureType
import com.example.model.NormalizedPoint
import com.example.model.NormalizedRect
import com.example.model.PipelineStage
import com.example.model.PointerMode
import com.example.model.SpatioTemporalSample
import com.google.mlkit.vision.common.InputImage
import com.google.mlkit.vision.face.Face
import com.google.mlkit.vision.face.FaceDetection
import com.google.mlkit.vision.face.FaceDetectorOptions
import com.google.mlkit.vision.pose.Pose
import com.google.mlkit.vision.pose.PoseDetection
import com.google.mlkit.vision.pose.PoseLandmark
import com.google.mlkit.vision.pose.defaults.PoseDetectorOptions
import java.util.concurrent.atomic.AtomicBoolean
import java.util.concurrent.atomic.AtomicInteger
import kotlin.math.abs
import kotlin.math.hypot
import kotlin.math.max
import kotlin.math.min

data class RawGestureDetection(
  val gesture: GestureType,
  val source: DetectionSource,
  val confidence: Float,
)

class HybridGestureAnalyzer(
  context: Context,
  private val sensorFusion: SensorFusionMonitor,
  private val lowLightController: LowLightController,
  private val settingsProvider: () -> CalibrationSettings,
  private val customTemplatesProvider: () -> List<CustomGestureTemplate>,
  private val actionForGestureProvider: (GestureType) -> DeviceAction = { DeviceAction.NONE },
  private val onTelemetry: (DetectorTelemetry) -> Unit,
  private val onGestureDetected: (RawGestureDetection) -> Unit,
  private val onCustomGestureDetected: (CustomGestureTemplate, Float) -> Unit,
  private val onAnalogLevelChanged: (AnalogControlMode, Float) -> Unit,
  private val onPointerPositionUpdated: (NormalizedPoint?, PointerMode, Boolean, Boolean) -> Unit =
    { _, _, _, _ -> },
  private val onPointerTap: (NormalizedPoint, PointerMode) -> Unit,
  private val onPointerDragStart: (NormalizedPoint, PointerMode) -> Unit = { _, _ -> },
  private val onPointerDragMove: (NormalizedPoint, PointerMode) -> Unit = { _, _ -> },
  private val onPointerDragEnd: (NormalizedPoint, PointerMode) -> Unit = { _, _ -> },
  private val onLuminanceSampled: (Float) -> Unit,
  private val onRecordingPointsUpdated: (List<NormalizedPoint>, List<SpatioTemporalSample>) -> Unit,
  private val onWakeUnlocked: () -> Unit = {},
) : ImageAnalysis.Analyzer {

  companion object {
    private const val WATCHDOG_INTERVAL_MS = 260L
    private const val WATCHDOG_IDLE_TIMEOUT_MS = 5500L
    private const val WAKE_WINDOW_DURATION_MS = 8500L
    private const val GYRO_SUPPRESSION_RAD_SEC = 0.85f
    private const val PIPELINE_STALL_TIMEOUT_MS = 1200L

    fun normalizeAnalogVerticalLevel(y: Float, minY: Float, maxY: Float): Float {
      val clampedMin = minY.coerceIn(0.05f, 0.55f)
      val clampedMax = maxY.coerceIn(clampedMin + 0.18f, 0.95f)
      val span = (clampedMax - clampedMin).coerceAtLeast(0.18f)
      return (1f - ((y - clampedMin) / span)).coerceIn(0f, 1f)
    }
  }

  private val appContext = context.applicationContext

  private val mediaPipeEngine = MediaPipeHandEngine()
  private val yuvSegmenter = YuvHandSegmenter()
  private val kalmanTracker = KalmanRoiTracker()
  private val uprightExtractor = PooledUprightExtractor()
  private val temporalClassifier = TemporalGestureClassifier()

  private val poseDetector =
    PoseDetection.getClient(
      PoseDetectorOptions.Builder().setDetectorMode(PoseDetectorOptions.STREAM_MODE).build()
    )

  private val faceDetector =
    FaceDetection.getClient(
      FaceDetectorOptions.Builder()
        .setPerformanceMode(FaceDetectorOptions.PERFORMANCE_MODE_FAST)
        .setClassificationMode(FaceDetectorOptions.CLASSIFICATION_MODE_ALL)
        .build()
    )

  private val isPipelineBusy = AtomicBoolean(false)
  @Volatile private var pipelineBusySinceMs = 0L

  private val handXFilter = OneEuroFilter(minCutoff = 1.4f, beta = 3.5f)
  private val handYFilter = OneEuroFilter(minCutoff = 1.4f, beta = 3.5f)
  private val faceYawFilter = OneEuroFilter(minCutoff = 1.2f, beta = 0.08f)
  private val facePitchFilter = OneEuroFilter(minCutoff = 1.2f, beta = 0.08f)
  private val analogFilter = OneEuroFilter(minCutoff = 1.1f, beta = 2.0f)

  private val kinematicsFsm = GestureKinematicsFsm()

  private var lastAnalyzedAtMs = 0L
  private var fpsWindowStartMs = SystemClock.elapsedRealtime()
  private var fpsFrameCount = 0
  private var currentFps = 0

  private var lastPresenceActivityMs = SystemClock.elapsedRealtime()
  private var currentStage = PipelineStage.ACTIVE_TRACKING

  private var lastTriggerAtMs = 0L
  private val perGestureLastTriggerMs = mutableMapOf<GestureType, Long>()
  private var lastCustomTriggerAtMs = 0L

  // Soft-pause (quick mute gestures without dropping camera/service)
  @Volatile private var isUserSoftPaused = false

  // Cover & YUV/Optical fallback wave state
  private var coverStartMs = 0L
  private var coverArmed = true
  private var opticalRefractoryUntilMs = 0L
  private var lastOpticalGesture: GestureType? = null

  // Pinch, Drag & Analog state
  private var pinchWasOpen = false
  private var pinchClosedStartMs = 0L
  private var pinchFired = false
  private var isPointerDragging = false
  private var isPinchClosedVisual = false
  private var latestAnalogLevel = 0.5f
  private var latestAnalogEngaged = false

  // Air Pointer / Head-Pointer / XR Fusion state
  private var latestPointerPos: NormalizedPoint? = null

  // Multi-Feature DTW custom trail buffer & recording state
  private val dtwSampleBuffer = ArrayList<SpatioTemporalSample>(48)
  private var dtwTrailLastMoveMs = 0L
  @Volatile private var isRecordingTrail = false
  private val recordingSampleBuffer = ArrayList<SpatioTemporalSample>(90)

  // Face tracking state
  private var headTurnState = 0
  private var winkStartMs = 0L
  private var winkFired = false

  // Shoulder baseline (from Pose when visible, used to anchor vertical gestures)
  @Volatile private var latestShoulderY = 0.78f
  @Volatile private var latestBodyScale = 0.35f

  // Wake-gesture window
  private var wakeUnlockedUntilMs = 0L

  // Telemetry snapshot fields
  @Volatile private var latestHandPoints: List<NormalizedPoint> = emptyList()
  @Volatile private var latestSecondaryHandPoints: List<NormalizedPoint> = emptyList()
  @Volatile private var latestHandsDetectedCount: Int = 0
  @Volatile private var latestPrimaryHandSide: String? = null
  @Volatile private var latestHandConnections: List<Pair<Int, Int>> = emptyList()
  @Volatile private var latestIsMediaPipeActive = false
  @Volatile private var latestPredictedRoi: NormalizedRect? = null
  @Volatile private var latestYuvCentroid: NormalizedPoint? = null
  @Volatile private var latestYuvFgRatio = 0f
  @Volatile private var latestStaticPoseLabel: String? = null
  @Volatile private var latestTemporalLabel: String? = null
  @Volatile private var latestFingerCount: Int? = null
  @Volatile private var latestWristAngleDeg = 0f
  @Volatile private var latestHandDepthZ = 0f
  @Volatile private var latestFaceCenter: NormalizedPoint? = null
  @Volatile private var latestFaceYaw = 0f
  @Volatile private var latestFacePitch = 0f
  @Volatile private var latestFaceRoll = 0f
  @Volatile private var latestLeftEye: Float? = null
  @Volatile private var latestRightEye: Float? = null
  @Volatile private var latestHoldProgress = 0f
  @Volatile private var latestPinchRatio = 1f
  @Volatile private var latestPinchDistanceCm: Float? = null
  @Volatile private var latestPeakVelocity = 0f
  @Volatile private var latestMeanLuma = 0.5f
  @Volatile private var latestEgoSuppressed = false
  @Volatile private var lastDetectedGesture: GestureType? = null
  @Volatile private var lastCustomName: String? = null
  @Volatile private var lastDetectedTimestamp = 0L

  fun setUserSoftPaused(paused: Boolean) {
    isUserSoftPaused = paused
    if (paused) {
      endActivePointerDrag(settingsProvider().pointerMode)
      currentStage = PipelineStage.SLEEP_USER_PAUSED
      onPointerPositionUpdated(null, PointerMode.OFF, false, false)
    } else {
      currentStage = PipelineStage.ACTIVE_TRACKING
    }
  }

  fun toggleUserSoftPause(): Boolean {
    val next = !isUserSoftPaused
    setUserSoftPaused(next)
    return next
  }

  fun isSoftPaused(): Boolean = isUserSoftPaused

  fun setRecordingMode(recording: Boolean) {
    isRecordingTrail = recording
    if (recording) {
      recordingSampleBuffer.clear()
      onRecordingPointsUpdated(emptyList(), emptyList())
    }
  }

  fun getRecordedTrajectory(): Pair<List<NormalizedPoint>, List<SpatioTemporalSample>> {
    val samples = recordingSampleBuffer.toList()
    return samples.map { NormalizedPoint(it.x, it.y) } to samples
  }

  @OptIn(ExperimentalGetImage::class)
  override fun analyze(imageProxy: ImageProxy) {
    val nowMs = SystemClock.elapsedRealtime()
    val settings = settingsProvider()

    if (!sensorFusion.isScreenInteractive()) {
      currentStage = PipelineStage.SLEEP_SCREEN_OFF
      endActivePointerDrag(settings.pointerMode)
      onPointerPositionUpdated(null, PointerMode.OFF, false, false)
      emitTelemetry(0f, 0f, 0f, 0f, settings, nowMs)
      imageProxy.close()
      return
    }

    // Safety guard in case an async driver callback stalls
    if (isPipelineBusy.get() && nowMs - pipelineBusySinceMs > PIPELINE_STALL_TIMEOUT_MS) {
      isPipelineBusy.set(false)
    }

    val thermalFloor = if (sensorFusion.isThermalThrottled) 105L else 0L
    val targetIntervalMs =
      when {
        isRecordingTrail -> min(settings.fpsMode.intervalMs, 50L)
        isUserSoftPaused -> max(WATCHDOG_INTERVAL_MS, thermalFloor)
        settings.adaptivePowerWatchdog && currentStage == PipelineStage.STANDBY_WATCHDOG ->
          max(WATCHDOG_INTERVAL_MS, thermalFloor)
        else -> max(settings.fpsMode.intervalMs, thermalFloor)
      }

    if (nowMs - lastAnalyzedAtMs < targetIntervalMs) {
      imageProxy.close()
      return
    }
    lastAnalyzedAtMs = nowMs

    fpsFrameCount++
    if (nowMs - fpsWindowStartMs >= 1000L) {
      currentFps = fpsFrameCount
      fpsFrameCount = 0
      fpsWindowStartMs = nowMs
    }

    val egoSuppressed =
      settings.imuCompensationEnabled &&
        sensorFusion.gyroAngularSpeedRadSec > GYRO_SUPPRESSION_RAD_SEC
    latestEgoSuppressed = egoSuppressed

    val rotation = imageProxy.imageInfo.rotationDegrees

    // 1. Chromatic Skin Mask + Adaptive Background Subtraction (RGBA_8888 & YUV_420_888)
    val yuvResult =
      if (
        settings.enableYuvSegmentation ||
          settings.enableOpticalEngine ||
          settings.adaptivePowerWatchdog ||
          settings.adaptiveLowLightEnabled
      ) {
        yuvSegmenter.analyzeImageProxy(
          imageProxy = imageProxy,
          rotationDegrees = rotation,
          mirrorHorizontal = settings.mirrorHorizontal,
          sensitivity = settings.sensitivity,
          enableSkinMask = settings.enableYuvSegmentation,
          hardwareProximityNear = sensorFusion.isNearProximityHardware,
          nowMs = nowMs,
        )
      } else {
        null
      }

    val meanLuma = yuvResult?.meanLuma ?: latestMeanLuma
    latestMeanLuma = meanLuma
    latestYuvCentroid = yuvResult?.foregroundCentroid
    latestYuvFgRatio = yuvResult?.foregroundRatio ?: 0f
    onLuminanceSampled(meanLuma)

    // Proximity cover detection
    var proximityRatio = 0f
    if (yuvResult?.isCovered == true && settings.enableOpticalEngine && !isRecordingTrail) {
      if (coverStartMs == 0L) coverStartMs = nowMs
      val elapsed = nowMs - coverStartMs
      proximityRatio = (elapsed / 300f).coerceIn(0f, 1f)
      if (coverArmed && elapsed >= 260L) {
        coverArmed = false
        tryEmitGesture(
          RawGestureDetection(
            gesture = GestureType.PROXIMITY_COVER,
            source = DetectionSource.YUV_CHROMA,
            confidence = if (sensorFusion.isNearProximityHardware) 0.98f else 0.92f,
          ),
          settings,
          nowMs,
        )
      }
    } else {
      coverStartMs = 0L
      coverArmed = true
    }

    // YUV/Optical wave fallback when neural skeleton does not hold a hand
    if (
      !isUserSoftPaused &&
        yuvResult != null &&
        !yuvResult.isCovered &&
        !egoSuppressed &&
        settings.enableOpticalEngine &&
        !isRecordingTrail &&
        yuvResult.rawCentroidMoved &&
        latestHandPoints.isEmpty() &&
        settings.pointerMode == PointerMode.OFF &&
        yuvResult.motionEnergy > 0.19f
    ) {
      val dx = yuvResult.motionDx
      val dy = yuvResult.motionDy
      val absDx = abs(dx)
      val absDy = abs(dy)
      val waveThreshold = 0.32f - (settings.sensitivity * 0.14f)
      val candidate =
        when {
          absDx > waveThreshold && absDx > absDy * 1.38f ->
            if (dx > 0f) GestureType.SWIPE_RIGHT else GestureType.SWIPE_LEFT
          absDy > waveThreshold && absDy > absDx * 1.38f ->
            if (dy < 0f) GestureType.SWIPE_UP else GestureType.SWIPE_DOWN
          else -> null
        }

      if (candidate != null) {
        val isOppositeReturn =
          nowMs < opticalRefractoryUntilMs && isOppositeGesture(candidate, lastOpticalGesture)
        yuvSegmenter.clearMotionTrail()
        if (!isOppositeReturn) {
          lastOpticalGesture = candidate
          opticalRefractoryUntilMs = nowMs + 500L
          val dispMag = max(absDx, absDy)
          val source =
            if (settings.enableYuvSegmentation) DetectionSource.YUV_CHROMA
            else DetectionSource.OPTICAL_FLOW
          tryEmitGesture(
            RawGestureDetection(
              gesture = candidate,
              source = source,
              confidence = min(0.96f, 0.68f + dispMag),
            ),
            settings,
            nowMs,
          )
        }
      }
    }

    val optDx = yuvResult?.motionDx ?: 0f
    val optDy = yuvResult?.motionDy ?: 0f
    val optEnergy = yuvResult?.motionEnergy ?: 0f

    val hasMotionSignal =
      isRecordingTrail ||
        settings.pointerMode != PointerMode.OFF ||
        settings.analogControlMode != AnalogControlMode.OFF ||
        optEnergy > 0.14f ||
        (yuvResult?.foregroundRatio ?: 0f) > 0.03f ||
        proximityRatio > 0.1f ||
        sensorFusion.isNearProximityHardware

    if (!isUserSoftPaused) {
      if (hasMotionSignal) {
        lastPresenceActivityMs = nowMs
        if (currentStage == PipelineStage.STANDBY_WATCHDOG || currentStage == PipelineStage.SLEEP_USER_PAUSED) {
          currentStage = PipelineStage.ACTIVE_TRACKING
        }
      } else if (
        settings.adaptivePowerWatchdog &&
          latestHandPoints.isEmpty() &&
          latestFaceCenter == null &&
          nowMs - lastPresenceActivityMs > WATCHDOG_IDLE_TIMEOUT_MS
      ) {
        currentStage = PipelineStage.STANDBY_WATCHDOG
      } else if (!settings.adaptivePowerWatchdog && currentStage == PipelineStage.STANDBY_WATCHDOG) {
        currentStage = PipelineStage.ACTIVE_TRACKING
      }
    } else {
      currentStage = PipelineStage.SLEEP_USER_PAUSED
    }

    val mpLoaded = settings.enableMediaPipeEngine && mediaPipeEngine.ensureLoaded(appContext)
    latestIsMediaPipeActive = mpLoaded

    val shouldRunNeural =
      (isUserSoftPaused || currentStage != PipelineStage.STANDBY_WATCHDOG) &&
        (mpLoaded || settings.enablePoseEngine || settings.enableFaceEngine || isRecordingTrail)

    if (!shouldRunNeural || !isPipelineBusy.compareAndSet(false, true)) {
      emitTelemetry(optDx, optDy, optEnergy, proximityRatio, settings, nowMs)
      imageProxy.close()
      return
    }
    pipelineBusySinceMs = nowMs

    // 2. Zero-GC Pooled Upright Bitmap & IMMEDIATE ImageProxy close (frees CameraX queue right away!)
    val uprightBitmap =
      uprightExtractor.acquireUprightBitmap(
        imageProxy = imageProxy,
        rotationDegrees = rotation,
        mirrorHorizontal = settings.mirrorHorizontal,
      )
    imageProxy.close()

    if (uprightBitmap == null) {
      isPipelineBusy.set(false)
      emitTelemetry(optDx, optDy, optEnergy, proximityRatio, settings, nowMs)
      return
    }

    val bitmapInput = InputImage.fromBitmap(uprightBitmap, 0)
    val bmpW = uprightBitmap.width.toFloat()
    val bmpH = uprightBitmap.height.toFloat()

    val runFace =
      !isUserSoftPaused &&
        (settings.enableFaceEngine ||
          settings.pointerMode == PointerMode.HEAD_POINTER ||
          settings.pointerMode == PointerMode.HEAD_HAND_FUSION)

    val runPoseWhenMpMisses =
      !isUserSoftPaused && (settings.enablePoseEngine || (isRecordingTrail && !mpLoaded))

    if (mpLoaded) {
      latestPredictedRoi =
        if (settings.enableKalmanRoi) kalmanTracker.predictNextRoi(nowMs) else null
    } else {
      latestSecondaryHandPoints = emptyList()
      latestHandsDetectedCount = 0
      latestPrimaryHandSide = null
      latestTemporalLabel = null
      latestPredictedRoi =
        if (settings.enableKalmanRoi) {
          yuvResult?.foregroundBounds?.also {
            kalmanTracker.observeHandBounds(it, nowMs, isHighConfidence = false)
          } ?: kalmanTracker.predictNextRoi(nowMs)
        } else {
          null
        }
      latestStaticPoseLabel = null
      latestFingerCount = null
      latestPinchDistanceCm = null
    }

    // Async barrier coordinating MediaPipe LIVE_STREAM + optional Face + optional Pose fallback
    val pendingCount = AtomicInteger(1 + (if (runFace) 1 else 0))

    fun finishStep() {
      if (pendingCount.decrementAndGet() == 0) {
        val currentSettings = settingsProvider()
        val finishMs = SystemClock.elapsedRealtime()
        if (latestHandPoints.isNotEmpty() || latestFaceCenter != null) {
          lastPresenceActivityMs = finishMs
        }
        val pointerVisible =
          !isUserSoftPaused && currentSettings.pointerMode != PointerMode.OFF
        onPointerPositionUpdated(
          if (pointerVisible) latestPointerPos else null,
          currentSettings.pointerMode,
          isPinchClosedVisual,
          isPointerDragging,
        )
        emitTelemetry(optDx, optDy, optEnergy, proximityRatio, currentSettings, finishMs)
        isPipelineBusy.set(false)
      }
    }

    if (runFace) {
      faceDetector.process(bitmapInput).addOnCompleteListener { task ->
        if (task.isSuccessful) {
          val curSettings = settingsProvider()
          processFaceResult(
            faces = task.result,
            width = bmpW,
            height = bmpH,
            preMirrored = curSettings.mirrorHorizontal,
            settings = curSettings,
            nowMs = SystemClock.elapsedRealtime(),
          )
        }
        finishStep()
      }
    }

    val submittedMp =
      if (mpLoaded) {
        mediaPipeEngine.detectAsync(
          uprightBitmap = uprightBitmap,
          nowMs = nowMs,
          enableBimanual = settings.enableBimanualGestures,
          mirrorHorizontal = settings.mirrorHorizontal,
          contextForReinit = appContext,
        ) { mpOutput ->
          val curSettings = settingsProvider()
          val cbMs = SystemClock.elapsedRealtime()
          if (mpOutput != null) {
            lastPresenceActivityMs = cbMs
            if (curSettings.enableKalmanRoi) {
              kalmanTracker.observeHandBounds(mpOutput.analysis.bounds, cbMs, isHighConfidence = true)
              latestPredictedRoi = mpOutput.analysis.bounds
            }
            handleMediaPipeHandOutput(mpOutput, curSettings, cbMs)
            finishStep()
          } else {
            latestSecondaryHandPoints = emptyList()
            latestHandsDetectedCount = 0
            latestPrimaryHandSide = null
            latestTemporalLabel = null
            latestPinchDistanceCm = null
            temporalClassifier.reset()
            if (curSettings.enableKalmanRoi) {
              kalmanTracker.onHandMissed()
              yuvResult?.foregroundBounds?.let { yuvBounds ->
                if (yuvResult.foregroundRatio in 0.03f..0.48f) {
                  kalmanTracker.observeHandBounds(yuvBounds, cbMs, isHighConfidence = false)
                }
              }
            }
            latestStaticPoseLabel = null
            latestFingerCount = null

            if (runPoseWhenMpMisses) {
              poseDetector.process(bitmapInput).addOnCompleteListener { poseTask ->
                if (poseTask.isSuccessful) {
                  val s2 = settingsProvider()
                  processPoseResult(
                    pose = poseTask.result,
                    width = bmpW,
                    height = bmpH,
                    preMirrored = s2.mirrorHorizontal,
                    settings = s2,
                    nowMs = SystemClock.elapsedRealtime(),
                  )
                }
                finishStep()
              }
            } else {
              resetHandTrackingOutputs(curSettings)
              finishStep()
            }
          }
        }
      } else {
        false
      }

    if (!submittedMp) {
      if (runPoseWhenMpMisses) {
        poseDetector.process(bitmapInput).addOnCompleteListener { poseTask ->
          if (poseTask.isSuccessful) {
            val curSettings = settingsProvider()
            processPoseResult(
              pose = poseTask.result,
              width = bmpW,
              height = bmpH,
              preMirrored = curSettings.mirrorHorizontal,
              settings = curSettings,
              nowMs = SystemClock.elapsedRealtime(),
            )
          }
          finishStep()
        }
      } else {
        resetHandTrackingOutputs(settings)
        finishStep()
      }
    }
  }

  private fun resetHandTrackingOutputs(settings: CalibrationSettings) {
    latestHandPoints = emptyList()
    latestSecondaryHandPoints = emptyList()
    latestHandsDetectedCount = 0
    latestPrimaryHandSide = null
    latestHandConnections = emptyList()
    latestPinchDistanceCm = null
    isPinchClosedVisual = false
    endActivePointerDrag(settings.pointerMode)
    if (settings.pointerMode == PointerMode.HAND_POINTER) {
      latestPointerPos = null
    }
  }

  @Synchronized
  private fun handleMediaPipeHandOutput(
    output: MediaPipeFrameOutput,
    settings: CalibrationSettings,
    nowMs: Long,
  ) {
    val analysis = output.analysis
    latestHandPoints = analysis.points21
    latestSecondaryHandPoints = output.secondaryHandPoints
    latestHandsDetectedCount = output.handsDetectedCount
    latestPrimaryHandSide = output.primaryHandSide
    latestHandConnections = MediaPipeHandEngine.HAND_CONNECTIONS
    latestStaticPoseLabel = analysis.staticPoseLabel
    latestFingerCount = analysis.fingerCount
    latestWristAngleDeg = analysis.wristAngleDeg
    latestHandDepthZ = analysis.avgZ
    latestPinchRatio = analysis.pinchRatio
    latestPinchDistanceCm = analysis.pinchDistanceCm

    val smoothX = handXFilter.filter(analysis.primaryIndexTip.x, nowMs)
    val smoothY = handYFilter.filter(analysis.primaryIndexTip.y, nowMs)
    val (vx, vy) = kalmanTracker.currentVelocity()
    val speed = hypot(vx, vy)
    latestPeakVelocity = max(latestPeakVelocity * 0.6f, speed)

    val sample =
      SpatioTemporalSample(
        x = smoothX,
        y = smoothY,
        z = analysis.avgZ,
        pinchOpenness = analysis.pinchRatio,
        wristAngleRad = analysis.wristAngleRad,
        velocity = speed,
      )

    if (isRecordingTrail) {
      val prevRec = recordingSampleBuffer.lastOrNull()
      if (prevRec == null || hypot(smoothX - prevRec.x, smoothY - prevRec.y) > 0.012f) {
        if (recordingSampleBuffer.size < 90) {
          recordingSampleBuffer.add(sample)
          onRecordingPointsUpdated(
            recordingSampleBuffer.map { NormalizedPoint(it.x, it.y) },
            recordingSampleBuffer.toList(),
          )
        }
      }
      return
    }

    // Soft-Pause: only permit static/palm/bimanual gesture if mapped to TOGGLE_DETECTOR_PAUSE
    if (isUserSoftPaused) {
      output.stableStaticGesture?.let { st ->
        tryEmitGesture(
          RawGestureDetection(st, DetectionSource.MEDIAPIPE_21, 0.95f),
          settings,
          nowMs,
        )
      }
      val fsmOut =
        kinematicsFsm.update(
          x = smoothX,
          y = smoothY,
          shoulderY = latestShoulderY,
          bodyScale = latestBodyScale,
          sensitivity = settings.sensitivity,
          holdDurationMs = settings.holdDurationMs,
          nowMs = nowMs,
        )
      latestHoldProgress = if (analysis.fingerCount >= 3) fsmOut.holdProgress else 0f
      fsmOut.detectedGesture?.let { g ->
        tryEmitGesture(
          RawGestureDetection(g, DetectionSource.MEDIAPIPE_21, fsmOut.confidence),
          settings,
          nowMs,
        )
      }
      return
    }

    // XR Gaze + Pinch Fusion Mode: head aims pointer, hand pinch executes tap OR drag-scroll
    if (settings.pointerMode == PointerMode.HEAD_HAND_FUSION) {
      val cursor = latestPointerPos ?: NormalizedPoint(0.5f, 0.5f)
      val isClosed = analysis.isPinched || analysis.pinchRatio < 0.34f
      val isOpen = !analysis.isPinched && analysis.pinchRatio > 0.48f
      updatePointerPinchInteraction(cursor, PointerMode.HEAD_HAND_FUSION, isClosed, isOpen, nowMs)
      return
    }

    // Direct Hand Air Pointer Mode (Tap + Sustained Pinch Drag/Scroll)
    if (settings.pointerMode == PointerMode.HAND_POINTER) {
      val cursorX = ((smoothX - 0.5f) * 1.8f + 0.5f).coerceIn(0.02f, 0.98f)
      val cursorY = ((smoothY - 0.45f) * 1.8f + 0.5f).coerceIn(0.02f, 0.98f)
      val cursor = NormalizedPoint(cursorX, cursorY)
      latestPointerPos = cursor

      val isClosed = analysis.isPinched || analysis.pinchRatio < 0.34f
      val isOpen = !analysis.isPinched && analysis.pinchRatio > 0.48f
      updatePointerPinchInteraction(cursor, PointerMode.HAND_POINTER, isClosed, isOpen, nowMs)
      return
    } else if (settings.pointerMode == PointerMode.OFF) {
      endActivePointerDrag(PointerMode.OFF)
      latestPointerPos = null
      isPinchClosedVisual = false
    }

    // Continuous Analog Modes (Calibratable Height Slider OR 21-Point Wrist Rotary Knob)
    when (settings.analogControlMode) {
      AnalogControlMode.ROTARY_VOLUME -> {
        if (analysis.fingerCount >= 2 || analysis.isPinched) {
          latestAnalogEngaged = true
          val rawKnob = ((analysis.wristAngleDeg + 55f) / 110f).coerceIn(0f, 1f)
          val smoothedKnob = analogFilter.filter(rawKnob, nowMs).coerceIn(0f, 1f)
          latestAnalogLevel = smoothedKnob
          onAnalogLevelChanged(AnalogControlMode.VOLUME, smoothedKnob)
          if (analysis.isPinched) {
            kinematicsFsm.reset()
            return
          }
        } else {
          latestAnalogEngaged = false
        }
      }
      AnalogControlMode.VOLUME,
      AnalogControlMode.BRIGHTNESS -> {
        val inPosture = analysis.isPinched || smoothY < latestShoulderY - 0.08f
        if (inPosture) {
          latestAnalogEngaged = true
          val rawLevel =
            normalizeAnalogVerticalLevel(smoothY, settings.analogMinY, settings.analogMaxY)
          val smoothedLevel = analogFilter.filter(rawLevel, nowMs).coerceIn(0f, 1f)
          latestAnalogLevel = smoothedLevel
          onAnalogLevelChanged(settings.analogControlMode, smoothedLevel)
          if (analysis.isPinched) {
            kinematicsFsm.reset()
            return
          }
        } else {
          latestAnalogEngaged = false
        }
      }
      AnalogControlMode.OFF -> latestAnalogEngaged = false
    }

    // Bimanual 2-Hand Gestures (Spread / Pinch)
    if (output.bimanualGesture != null && settings.enableBimanualGestures) {
      temporalClassifier.reset()
      kinematicsFsm.reset()
      tryEmitGesture(
        RawGestureDetection(
          gesture = output.bimanualGesture,
          source = DetectionSource.BIMANUAL_21,
          confidence = 0.94f,
        ),
        settings,
        nowMs,
      )
      return
    }

    // Pure-Kotlin Temporal Sequence Classifier (WAVE_SHAKE & noise rejection)
    if (settings.enableTemporalClassifier) {
      val temporalResult =
        temporalClassifier.update(
          TemporalGestureClassifier.TemporalFrame(
            timeMs = nowMs,
            x = smoothX,
            y = smoothY,
            z = analysis.avgZ,
            palmSpan = analysis.palmSpan,
            pinchRatio = analysis.pinchRatio,
            wristAngleRad = analysis.wristAngleRad,
            fingerCount = analysis.fingerCount,
          ),
          sensitivity = settings.sensitivity,
        )
      latestTemporalLabel = temporalResult.label
      if (temporalResult.gesture != null) {
        kinematicsFsm.reset()
        dtwSampleBuffer.clear()
        tryEmitGesture(
          RawGestureDetection(
            gesture = temporalResult.gesture,
            source = DetectionSource.TEMPORAL_SEQ,
            confidence = temporalResult.confidence,
          ),
          settings,
          nowMs,
        )
        return
      }
    } else {
      latestTemporalLabel = null
    }

    // Z-Axis Air Push trigger
    if (output.airPushDetected) {
      tryEmitGesture(
        RawGestureDetection(
          gesture = GestureType.AIR_PUSH,
          source = DetectionSource.MEDIAPIPE_21,
          confidence = 0.93f,
        ),
        settings,
        nowMs,
      )
      return
    }

    // Static 21-point 3D micro-gestures (Fist, Peace V, 3 Fingers, OK, Thumbs Up/Down)
    if (output.stableStaticGesture != null && speed < 0.7f) {
      tryEmitGesture(
        RawGestureDetection(
          gesture = output.stableStaticGesture,
          source = DetectionSource.MEDIAPIPE_21,
          confidence = 0.95f,
        ),
        settings,
        nowMs,
      )
      return
    }

    // Multi-Feature Spatio-Temporal DTW buffer
    val templates = customTemplatesProvider()
    if (templates.any { it.enabled }) {
      val prevSample = dtwSampleBuffer.lastOrNull()
      val moved = prevSample == null || hypot(smoothX - prevSample.x, smoothY - prevSample.y) > 0.014f
      if (moved) {
        dtwSampleBuffer.add(sample)
        if (dtwSampleBuffer.size > 48) dtwSampleBuffer.removeAt(0)
        dtwTrailLastMoveMs = nowMs
      } else if (dtwSampleBuffer.size >= 12 && nowMs - dtwTrailLastMoveMs > 190L) {
        if (
          isCurvedCustomShape(dtwSampleBuffer.map { NormalizedPoint(it.x, it.y) }) &&
            nowMs - lastCustomTriggerAtMs > settings.cooldownMs
        ) {
          val match =
            DtwGestureEngine.matchSpatioTemporalTemplate(
              dtwSampleBuffer,
              templates,
              settings.dtwSensitivity,
            )
          if (match != null) {
            dtwSampleBuffer.clear()
            kinematicsFsm.reset()
            lastCustomTriggerAtMs = nowMs
            lastTriggerAtMs = nowMs
            lastDetectedGesture = null
            lastCustomName = match.template.name
            lastDetectedTimestamp = System.currentTimeMillis()
            onCustomGestureDetected(match.template, match.confidence)
            return
          }
        }
        dtwSampleBuffer.clear()
      }
    } else if (dtwSampleBuffer.isNotEmpty()) {
      dtwSampleBuffer.clear()
    }

    // Kinematic FSM for fast directional swipes & open palm hold
    val fsmOutput =
      kinematicsFsm.update(
        x = smoothX,
        y = smoothY,
        shoulderY = latestShoulderY,
        bodyScale = latestBodyScale,
        sensitivity = settings.sensitivity,
        holdDurationMs = settings.holdDurationMs,
        nowMs = nowMs,
      )

    latestHoldProgress = if (analysis.fingerCount >= 3) fsmOutput.holdProgress else 0f
    latestPeakVelocity = fsmOutput.peakVelocity
    currentStage =
      when (fsmOutput.state) {
        GestureKinematicsFsm.State.REFRACTORY_RETURN -> PipelineStage.REFRACTORY
        else -> PipelineStage.ACTIVE_TRACKING
      }

    if (fsmOutput.detectedGesture != null) {
      if (fsmOutput.detectedGesture == GestureType.PALM_HOLD && analysis.fingerCount < 3) {
        // Static Fist / Thumbs gestures handle closed-hand holds cleanly
      } else {
        dtwSampleBuffer.clear()
        tryEmitGesture(
          RawGestureDetection(
            gesture = fsmOutput.detectedGesture,
            source = DetectionSource.MEDIAPIPE_21,
            confidence = fsmOutput.confidence,
          ),
          settings,
          nowMs,
        )
        return
      }
    }

    // Discrete Metric 3D Pinch Tap
    if (fsmOutput.peakVelocity < 0.7f) {
      if (!analysis.isPinched && analysis.pinchRatio > 0.50f) {
        pinchWasOpen = true
        pinchClosedStartMs = 0L
        pinchFired = false
      } else if (pinchWasOpen && analysis.isPinched) {
        if (pinchClosedStartMs == 0L) pinchClosedStartMs = nowMs
        if (!pinchFired && nowMs - pinchClosedStartMs in 75L..480L) {
          pinchFired = true
          pinchWasOpen = false
          tryEmitGesture(
            RawGestureDetection(
              gesture = GestureType.PINCH_TAP,
              source = DetectionSource.MEDIAPIPE_21,
              confidence = if (analysis.pinchDistanceCm != null) 0.96f else 0.94f,
            ),
            settings,
            nowMs,
          )
        }
      }
    }
  }

  private fun updatePointerPinchInteraction(
    cursor: NormalizedPoint,
    pointerMode: PointerMode,
    isClosed: Boolean,
    isOpen: Boolean,
    nowMs: Long,
  ) {
    isPinchClosedVisual = isClosed
    if (isOpen) {
      if (isPointerDragging) {
        isPointerDragging = false
        onPointerDragEnd(cursor, pointerMode)
      } else if (
        pinchWasOpen &&
          pinchClosedStartMs > 0L &&
          !pinchFired &&
          nowMs - pinchClosedStartMs in 60L..350L
      ) {
        pinchFired = true
        onPointerTap(cursor, pointerMode)
      }
      pinchWasOpen = true
      pinchClosedStartMs = 0L
      pinchFired = false
    } else if (isClosed && pinchWasOpen) {
      if (pinchClosedStartMs == 0L) {
        pinchClosedStartMs = nowMs
      } else if (!isPointerDragging && nowMs - pinchClosedStartMs >= 360L) {
        isPointerDragging = true
        pinchFired = true
        onPointerDragStart(cursor, pointerMode)
      } else if (isPointerDragging) {
        onPointerDragMove(cursor, pointerMode)
      }
    } else if (isPointerDragging && isClosed) {
      onPointerDragMove(cursor, pointerMode)
    }
  }

  private fun endActivePointerDrag(pointerMode: PointerMode) {
    if (isPointerDragging) {
      isPointerDragging = false
      val cursor = latestPointerPos ?: NormalizedPoint(0.5f, 0.5f)
      onPointerDragEnd(cursor, pointerMode)
    }
    pinchClosedStartMs = 0L
    pinchFired = false
  }

  @Synchronized
  private fun processPoseResult(
    pose: Pose,
    width: Float,
    height: Float,
    preMirrored: Boolean,
    settings: CalibrationSettings,
    nowMs: Long,
  ) {
    fun norm(landmark: PoseLandmark?): NormalizedPoint? {
      if (landmark == null || landmark.inFrameLikelihood < 0.45f) return null
      val rawX = (landmark.position.x / width).coerceIn(0f, 1f)
      val x = if (preMirrored) rawX else if (settings.mirrorHorizontal) 1f - rawX else rawX
      val y = (landmark.position.y / height).coerceIn(0f, 1f)
      return NormalizedPoint(x, y)
    }

    val leftShoulder = norm(pose.getPoseLandmark(PoseLandmark.LEFT_SHOULDER))
    val rightShoulder = norm(pose.getPoseLandmark(PoseLandmark.RIGHT_SHOULDER))
    if (leftShoulder != null && rightShoulder != null) {
      latestBodyScale = hypot(leftShoulder.x - rightShoulder.x, leftShoulder.y - rightShoulder.y)
    }
    listOfNotNull(leftShoulder?.y, rightShoulder?.y).minOrNull()?.let { latestShoulderY = it }

    val landmarkIds =
      listOf(
        PoseLandmark.LEFT_SHOULDER,
        PoseLandmark.LEFT_ELBOW,
        PoseLandmark.LEFT_WRIST,
        PoseLandmark.LEFT_THUMB,
        PoseLandmark.LEFT_INDEX,
        PoseLandmark.LEFT_PINKY,
        PoseLandmark.RIGHT_SHOULDER,
        PoseLandmark.RIGHT_ELBOW,
        PoseLandmark.RIGHT_WRIST,
        PoseLandmark.RIGHT_THUMB,
        PoseLandmark.RIGHT_INDEX,
        PoseLandmark.RIGHT_PINKY,
      )

    val points = mutableListOf<NormalizedPoint>()
    val indexByType = mutableMapOf<Int, Int>()
    for (id in landmarkIds) {
      val pt = norm(pose.getPoseLandmark(id))
      if (pt != null) {
        indexByType[id] = points.size
        points.add(pt)
      }
    }

    val connectionPairs =
      listOf(
        PoseLandmark.LEFT_SHOULDER to PoseLandmark.LEFT_ELBOW,
        PoseLandmark.LEFT_ELBOW to PoseLandmark.LEFT_WRIST,
        PoseLandmark.LEFT_WRIST to PoseLandmark.LEFT_THUMB,
        PoseLandmark.LEFT_WRIST to PoseLandmark.LEFT_INDEX,
        PoseLandmark.LEFT_WRIST to PoseLandmark.LEFT_PINKY,
        PoseLandmark.RIGHT_SHOULDER to PoseLandmark.RIGHT_ELBOW,
        PoseLandmark.RIGHT_ELBOW to PoseLandmark.RIGHT_WRIST,
        PoseLandmark.RIGHT_WRIST to PoseLandmark.RIGHT_THUMB,
        PoseLandmark.RIGHT_WRIST to PoseLandmark.RIGHT_INDEX,
        PoseLandmark.RIGHT_WRIST to PoseLandmark.RIGHT_PINKY,
      )

    val resolvedConnections =
      connectionPairs.mapNotNull { (a, b) ->
        val ia = indexByType[a]
        val ib = indexByType[b]
        if (ia != null && ib != null) ia to ib else null
      }

    latestHandPoints = points
    latestHandConnections = resolvedConnections

    val leftActive =
      pose.getPoseLandmark(PoseLandmark.LEFT_INDEX)?.takeIf { it.inFrameLikelihood >= 0.55f }
        ?: pose.getPoseLandmark(PoseLandmark.LEFT_WRIST)?.takeIf { it.inFrameLikelihood >= 0.55f }
    val rightActive =
      pose.getPoseLandmark(PoseLandmark.RIGHT_INDEX)?.takeIf { it.inFrameLikelihood >= 0.55f }
        ?: pose.getPoseLandmark(PoseLandmark.RIGHT_WRIST)?.takeIf { it.inFrameLikelihood >= 0.55f }

    val useLeft =
      when {
        leftActive != null && rightActive != null -> leftActive.position.y < rightActive.position.y
        leftActive != null -> true
        else -> false
      }
    val primaryLandmark = if (useLeft) leftActive else rightActive

    if (primaryLandmark == null) {
      kinematicsFsm.reset()
      handXFilter.reset()
      handYFilter.reset()
      latestHoldProgress = 0f
      latestPeakVelocity = 0f
      latestPinchRatio = 1f
      latestAnalogEngaged = false
      pinchWasOpen = false
      pinchFired = false
      isPinchClosedVisual = false
      endActivePointerDrag(settings.pointerMode)
      if (settings.pointerMode == PointerMode.HAND_POINTER) {
        latestPointerPos = null
      }
      if (currentStage == PipelineStage.REFRACTORY) {
        currentStage = PipelineStage.ACTIVE_TRACKING
      }
      return
    }

    val rawPt = norm(primaryLandmark) ?: return
    val smoothX = handXFilter.filter(rawPt.x, nowMs)
    val smoothY = handYFilter.filter(rawPt.y, nowMs)

    val thumbPt =
      norm(pose.getPoseLandmark(if (useLeft) PoseLandmark.LEFT_THUMB else PoseLandmark.RIGHT_THUMB))
    val indexPt =
      norm(pose.getPoseLandmark(if (useLeft) PoseLandmark.LEFT_INDEX else PoseLandmark.RIGHT_INDEX))
    val wristPt =
      norm(pose.getPoseLandmark(if (useLeft) PoseLandmark.LEFT_WRIST else PoseLandmark.RIGHT_WRIST))

    var currentPinchRatio = 1f
    if (thumbPt != null && indexPt != null && wristPt != null) {
      val palmSpan = hypot(wristPt.x - indexPt.x, wristPt.y - indexPt.y).coerceAtLeast(0.045f)
      val thumbIndexDist = hypot(thumbPt.x - indexPt.x, thumbPt.y - indexPt.y)
      currentPinchRatio = (thumbIndexDist / palmSpan).coerceIn(0f, 2f)

      if (settings.enableKalmanRoi) {
        val halfSpan = max(0.10f, palmSpan * 1.15f)
        kalmanTracker.observeHandBounds(
          NormalizedRect(
            left = (smoothX - halfSpan).coerceIn(0f, 1f),
            top = (smoothY - halfSpan).coerceIn(0f, 1f),
            right = (smoothX + halfSpan).coerceIn(0f, 1f),
            bottom = (smoothY + halfSpan).coerceIn(0f, 1f),
          ),
          nowMs = nowMs,
          isHighConfidence = false,
        )
      }
    }
    latestPinchRatio = currentPinchRatio

    val sample = SpatioTemporalSample(x = smoothX, y = smoothY, pinchOpenness = currentPinchRatio)

    if (isRecordingTrail) {
      val prevRec = recordingSampleBuffer.lastOrNull()
      if (prevRec == null || hypot(smoothX - prevRec.x, smoothY - prevRec.y) > 0.012f) {
        if (recordingSampleBuffer.size < 90) {
          recordingSampleBuffer.add(sample)
          onRecordingPointsUpdated(
            recordingSampleBuffer.map { NormalizedPoint(it.x, it.y) },
            recordingSampleBuffer.toList(),
          )
        }
      }
      return
    }

    if (settings.pointerMode == PointerMode.HAND_POINTER) {
      val cursorX = ((smoothX - 0.5f) * 1.8f + 0.5f).coerceIn(0.02f, 0.98f)
      val cursorY = ((smoothY - 0.45f) * 1.8f + 0.5f).coerceIn(0.02f, 0.98f)
      val cursor = NormalizedPoint(cursorX, cursorY)
      latestPointerPos = cursor
      updatePointerPinchInteraction(
        cursor = cursor,
        pointerMode = PointerMode.HAND_POINTER,
        isClosed = currentPinchRatio < 0.36f,
        isOpen = currentPinchRatio > 0.52f,
        nowMs = nowMs,
      )
      return
    } else if (settings.pointerMode == PointerMode.HEAD_HAND_FUSION) {
      val cursor = latestPointerPos ?: NormalizedPoint(0.5f, 0.5f)
      if (thumbPt != null && indexPt != null && wristPt != null) {
        updatePointerPinchInteraction(
          cursor = cursor,
          pointerMode = PointerMode.HEAD_HAND_FUSION,
          isClosed = currentPinchRatio < 0.36f,
          isOpen = currentPinchRatio > 0.52f,
          nowMs = nowMs,
        )
      }
      return
    } else if (settings.pointerMode == PointerMode.OFF) {
      endActivePointerDrag(PointerMode.OFF)
      latestPointerPos = null
      isPinchClosedVisual = false
    }

    if (
      settings.analogControlMode == AnalogControlMode.VOLUME ||
        settings.analogControlMode == AnalogControlMode.BRIGHTNESS
    ) {
      val inAnalogPosture = currentPinchRatio < 0.40f || smoothY < latestShoulderY - 0.08f
      if (inAnalogPosture) {
        latestAnalogEngaged = true
        val rawLevel =
          normalizeAnalogVerticalLevel(smoothY, settings.analogMinY, settings.analogMaxY)
        val smoothedLevel = analogFilter.filter(rawLevel, nowMs).coerceIn(0f, 1f)
        latestAnalogLevel = smoothedLevel
        onAnalogLevelChanged(settings.analogControlMode, smoothedLevel)
        if (currentPinchRatio < 0.40f) {
          kinematicsFsm.reset()
          return
        }
      } else {
        latestAnalogEngaged = false
      }
    } else {
      latestAnalogEngaged = false
    }

    val templates = customTemplatesProvider()
    if (templates.any { it.enabled }) {
      val prevTrail = dtwSampleBuffer.lastOrNull()
      val moved = prevTrail == null || hypot(smoothX - prevTrail.x, smoothY - prevTrail.y) > 0.014f
      if (moved) {
        dtwSampleBuffer.add(sample)
        if (dtwSampleBuffer.size > 48) dtwSampleBuffer.removeAt(0)
        dtwTrailLastMoveMs = nowMs
      } else if (dtwSampleBuffer.size >= 12 && nowMs - dtwTrailLastMoveMs > 190L) {
        if (
          isCurvedCustomShape(dtwSampleBuffer.map { NormalizedPoint(it.x, it.y) }) &&
            nowMs - lastCustomTriggerAtMs > settings.cooldownMs
        ) {
          val match =
            DtwGestureEngine.matchSpatioTemporalTemplate(
              dtwSampleBuffer,
              templates,
              settings.dtwSensitivity,
            )
          if (match != null) {
            dtwSampleBuffer.clear()
            kinematicsFsm.reset()
            lastCustomTriggerAtMs = nowMs
            lastTriggerAtMs = nowMs
            lastDetectedGesture = null
            lastCustomName = match.template.name
            lastDetectedTimestamp = System.currentTimeMillis()
            onCustomGestureDetected(match.template, match.confidence)
            return
          }
        }
        dtwSampleBuffer.clear()
      }
    } else if (dtwSampleBuffer.isNotEmpty()) {
      dtwSampleBuffer.clear()
    }

    val fsmOutput =
      kinematicsFsm.update(
        x = smoothX,
        y = smoothY,
        shoulderY = latestShoulderY,
        bodyScale = latestBodyScale,
        sensitivity = settings.sensitivity,
        holdDurationMs = settings.holdDurationMs,
        nowMs = nowMs,
      )

    latestHoldProgress = fsmOutput.holdProgress
    latestPeakVelocity = fsmOutput.peakVelocity
    currentStage =
      when (fsmOutput.state) {
        GestureKinematicsFsm.State.REFRACTORY_RETURN -> PipelineStage.REFRACTORY
        else -> PipelineStage.ACTIVE_TRACKING
      }

    if (fsmOutput.detectedGesture != null) {
      dtwSampleBuffer.clear()
      tryEmitGesture(
        RawGestureDetection(
          gesture = fsmOutput.detectedGesture,
          source = DetectionSource.POSE_HAND,
          confidence = fsmOutput.confidence,
        ),
        settings,
        nowMs,
      )
      return
    }

    if (thumbPt != null && indexPt != null && wristPt != null && fsmOutput.peakVelocity < 0.7f) {
      if (currentPinchRatio > 0.56f) {
        pinchWasOpen = true
        pinchClosedStartMs = 0L
        pinchFired = false
      } else if (pinchWasOpen && currentPinchRatio < 0.34f) {
        if (pinchClosedStartMs == 0L) pinchClosedStartMs = nowMs
        if (!pinchFired && nowMs - pinchClosedStartMs in 85L..500L) {
          pinchFired = true
          pinchWasOpen = false
          tryEmitGesture(
            RawGestureDetection(
              gesture = GestureType.PINCH_TAP,
              source = DetectionSource.POSE_HAND,
              confidence = 0.88f,
            ),
            settings,
            nowMs,
          )
        }
      }
    }
  }

  private fun isCurvedCustomShape(points: List<NormalizedPoint>): Boolean {
    if (points.size < 10) return false
    var arcLen = 0f
    for (i in 1 until points.size) {
      arcLen += hypot(points[i].x - points[i - 1].x, points[i].y - points[i - 1].y)
    }
    val chord = hypot(points.last().x - points.first().x, points.last().y - points.first().y)
      .coerceAtLeast(0.03f)
    return arcLen >= 0.35f && arcLen / chord >= 1.55f
  }

  @Synchronized
  private fun processFaceResult(
    faces: List<Face>,
    width: Float,
    height: Float,
    preMirrored: Boolean,
    settings: CalibrationSettings,
    nowMs: Long,
  ) {
    val face = faces.maxByOrNull { it.boundingBox.width() * it.boundingBox.height() }
    if (face == null) {
      latestFaceCenter = null
      latestLeftEye = null
      latestRightEye = null
      headTurnState = 0
      winkStartMs = 0L
      winkFired = false
      faceYawFilter.reset()
      facePitchFilter.reset()
      if (
        settings.pointerMode == PointerMode.HEAD_POINTER ||
          settings.pointerMode == PointerMode.HEAD_HAND_FUSION
      ) {
        latestPointerPos = null
      }
      return
    }

    val rawCx = (face.boundingBox.centerX() / width).coerceIn(0f, 1f)
    val cx = if (preMirrored) rawCx else if (settings.mirrorHorizontal) 1f - rawCx else rawCx
    val cy = (face.boundingBox.centerY() / height).coerceIn(0f, 1f)
    latestFaceCenter = NormalizedPoint(cx, cy)

    val rawYaw = if (settings.mirrorHorizontal) -face.headEulerAngleY else face.headEulerAngleY
    val yaw = faceYawFilter.filter(rawYaw, nowMs)
    val pitch = facePitchFilter.filter(face.headEulerAngleX, nowMs)
    latestFaceYaw = yaw
    latestFacePitch = pitch
    latestFaceRoll = face.headEulerAngleZ

    val leftEye = face.leftEyeOpenProbability
    val rightEye = face.rightEyeOpenProbability
    latestLeftEye = leftEye
    latestRightEye = rightEye

    if (
      settings.pointerMode == PointerMode.HEAD_POINTER ||
        settings.pointerMode == PointerMode.HEAD_HAND_FUSION
    ) {
      val cursorX = (0.5f + (yaw / 22f) * 0.48f).coerceIn(0.02f, 0.98f)
      val cursorY = (0.5f - (pitch / 16f) * 0.48f).coerceIn(0.02f, 0.98f)
      val cursor = NormalizedPoint(cursorX, cursorY)
      latestPointerPos = cursor

      if (settings.pointerMode == PointerMode.HEAD_POINTER && leftEye != null && rightEye != null) {
        val isWinking =
          (leftEye < 0.24f && rightEye > 0.60f) || (rightEye < 0.24f && leftEye > 0.60f)
        if (isWinking) {
          if (winkStartMs == 0L) winkStartMs = nowMs
          if (!winkFired && nowMs - winkStartMs >= 240L) {
            winkFired = true
            onPointerTap(cursor, PointerMode.HEAD_POINTER)
          }
        } else {
          winkStartMs = 0L
          winkFired = false
        }
      }
      return
    }

    val yawThreshold = 30f - (settings.sensitivity * 12f)
    if (abs(yaw) < yawThreshold * 0.45f) {
      headTurnState = 0
    } else if (headTurnState == 0 && yaw > yawThreshold) {
      headTurnState = 1
      tryEmitGesture(
        RawGestureDetection(
          gesture = GestureType.HEAD_TURN_RIGHT,
          source = DetectionSource.FACE_HEAD,
          confidence = 0.90f,
        ),
        settings,
        nowMs,
      )
    } else if (headTurnState == 0 && yaw < -yawThreshold) {
      headTurnState = -1
      tryEmitGesture(
        RawGestureDetection(
          gesture = GestureType.HEAD_TURN_LEFT,
          source = DetectionSource.FACE_HEAD,
          confidence = 0.90f,
        ),
        settings,
        nowMs,
      )
    }

    if (leftEye != null && rightEye != null) {
      val isWinking =
        (leftEye < 0.24f && rightEye > 0.62f) || (rightEye < 0.24f && leftEye > 0.62f)
      if (isWinking) {
        if (winkStartMs == 0L) winkStartMs = nowMs
        if (!winkFired && nowMs - winkStartMs >= 260L) {
          winkFired = true
          tryEmitGesture(
            RawGestureDetection(
              gesture = GestureType.BLINK_WINK,
              source = DetectionSource.FACE_HEAD,
              confidence = 0.89f,
            ),
            settings,
            nowMs,
          )
        }
      } else {
        winkStartMs = 0L
        winkFired = false
      }
    }
  }

  @Synchronized
  private fun tryEmitGesture(
    detection: RawGestureDetection,
    settings: CalibrationSettings,
    nowMs: Long,
  ) {
    val resolvedAction = actionForGestureProvider(detection.gesture)
    val isPauseToggle = resolvedAction == DeviceAction.TOGGLE_DETECTOR_PAUSE

    if (isUserSoftPaused && !isPauseToggle) {
      return
    }

    val cooldownFloor = if (isPauseToggle) max(settings.cooldownMs, 1400) else settings.cooldownMs
    val globalElapsed = nowMs - lastTriggerAtMs
    if (globalElapsed < cooldownFloor) return

    val lastForGesture = perGestureLastTriggerMs[detection.gesture] ?: 0L
    if (nowMs - lastForGesture < cooldownFloor) return

    if (settings.wakeGestureGuardEnabled && !isPauseToggle && !isUserSoftPaused) {
      val isUnlocked = nowMs < wakeUnlockedUntilMs
      if (!isUnlocked) {
        if (detection.gesture == GestureType.PALM_HOLD) {
          lastTriggerAtMs = nowMs
          perGestureLastTriggerMs[detection.gesture] = nowMs
          wakeUnlockedUntilMs = nowMs + WAKE_WINDOW_DURATION_MS
          lastDetectedGesture = GestureType.PALM_HOLD
          lastCustomName = null
          lastDetectedTimestamp = System.currentTimeMillis()
          onWakeUnlocked()
        }
        return
      } else {
        wakeUnlockedUntilMs = nowMs + WAKE_WINDOW_DURATION_MS
      }
    }

    lastTriggerAtMs = nowMs
    perGestureLastTriggerMs[detection.gesture] = nowMs
    lastDetectedGesture = detection.gesture
    lastCustomName = null
    lastDetectedTimestamp = System.currentTimeMillis()
    onGestureDetected(detection)
  }

  private fun isOppositeGesture(a: GestureType, b: GestureType?): Boolean =
    when (a) {
      GestureType.SWIPE_LEFT -> b == GestureType.SWIPE_RIGHT
      GestureType.SWIPE_RIGHT -> b == GestureType.SWIPE_LEFT
      GestureType.SWIPE_UP -> b == GestureType.SWIPE_DOWN
      GestureType.SWIPE_DOWN -> b == GestureType.SWIPE_UP
      else -> false
    }

  @Synchronized
  private fun emitTelemetry(
    optDx: Float,
    optDy: Float,
    optEnergy: Float,
    proximityRatio: Float,
    settings: CalibrationSettings,
    nowMs: Long,
  ) {
    val wakeRemaining =
      if (settings.wakeGestureGuardEnabled) {
        max(0L, wakeUnlockedUntilMs - nowMs)
      } else {
        0L
      }
    val wakeLocked = settings.wakeGestureGuardEnabled && wakeRemaining <= 0L

    onTelemetry(
      DetectorTelemetry(
        fps = currentFps,
        handPoints = latestHandPoints,
        secondaryHandPoints = latestSecondaryHandPoints,
        handConnections = latestHandConnections,
        handPoints3dCount = if (latestIsMediaPipeActive && latestHandPoints.size == 21) 21 else 0,
        handsDetectedCount = latestHandsDetectedCount,
        primaryHandSide = latestPrimaryHandSide,
        isMediaPipeActive = latestIsMediaPipeActive,
        predictedRoi = latestPredictedRoi,
        yuvForegroundCentroid = latestYuvCentroid,
        yuvForegroundRatio = latestYuvFgRatio,
        activeStaticHandPose = latestStaticPoseLabel,
        temporalSequenceLabel = latestTemporalLabel,
        fingerCount = latestFingerCount,
        wristAngleDeg = latestWristAngleDeg,
        handDepthZ = latestHandDepthZ,
        faceCenter = latestFaceCenter,
        faceYaw = latestFaceYaw,
        facePitch = latestFacePitch,
        faceRoll = latestFaceRoll,
        leftEyeOpen = latestLeftEye,
        rightEyeOpen = latestRightEye,
        opticalMotionDx = optDx,
        opticalMotionDy = optDy,
        opticalEnergy = optEnergy,
        proximityRatio = proximityRatio,
        holdProgress = latestHoldProgress,
        pinchRatio = latestPinchRatio,
        pinchDistanceCm = latestPinchDistanceCm,
        peakVelocity = latestPeakVelocity,
        meanLuma = latestMeanLuma,
        exposureEv = lowLightController.currentEvIndex,
        isLowLightBoostActive = lowLightController.isLowLightBoostActive,
        pipelineStage = if (isUserSoftPaused) PipelineStage.SLEEP_USER_PAUSED else currentStage,
        egoMotionSuppressed = latestEgoSuppressed,
        thermalThrottled = sensorFusion.isThermalThrottled,
        isWakeLocked = wakeLocked,
        wakeWindowRemainingMs = wakeRemaining,
        isUserSoftPaused = isUserSoftPaused,
        analogLevel = latestAnalogLevel,
        isAnalogEngaged = latestAnalogEngaged,
        pointerPosition = latestPointerPos,
        isPointerDragging = isPointerDragging,
        activeTrail =
          if (isRecordingTrail) recordingSampleBuffer.map { NormalizedPoint(it.x, it.y) }
          else dtwSampleBuffer.map { NormalizedPoint(it.x, it.y) },
        lastDetectedGesture = lastDetectedGesture,
        lastCustomGestureName = lastCustomName,
        lastDetectionTimestamp = lastDetectedTimestamp,
      )
    )
  }

  fun close() {
    endActivePointerDrag(settingsProvider().pointerMode)
    onPointerPositionUpdated(null, PointerMode.OFF, false, false)
    runCatching { uprightExtractor.recycle() }
    runCatching { mediaPipeEngine.close() }
    runCatching { poseDetector.close() }
    runCatching { faceDetector.close() }
  }
}
