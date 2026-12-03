package com.example.service

import com.example.model.AppProfile
import com.example.model.DeviceAction
import com.example.model.GestureType
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow

/**
 * Resolves foreground app package names (from TYPE_WINDOW_STATE_CHANGED) into
 * context-aware gesture profiles without ever inspecting screen content.
 */
object AppProfileMonitor {
  private val _foregroundPackage = MutableStateFlow<String?>(null)
  val foregroundPackage: StateFlow<String?> = _foregroundPackage.asStateFlow()

  private val _detectedProfile = MutableStateFlow(AppProfile.GENERAL)
  val detectedProfile: StateFlow<AppProfile> = _detectedProfile.asStateFlow()

  fun onForegroundPackageChanged(packageName: String?) {
    if (packageName.isNullOrBlank()) return
    // Ignore transient system overlays / own package so profile persists meaningfully
    if (
      packageName == "com.android.systemui" ||
        packageName == "com.aistudio.gestocam.vnxrkq" ||
        packageName == "com.example"
    ) {
      return
    }
    _foregroundPackage.value = packageName
    _detectedProfile.value = classifyPackage(packageName)
  }

  fun classifyPackage(pkg: String): AppProfile {
    val lower = pkg.lowercase()
    return when {
      lower.contains("tiktok") ||
        lower.contains("musically") ||
        lower.contains("ugc.trill") ||
        lower.contains("instagram") ||
        lower.contains("youtube") && !lower.contains("music") -> AppProfile.SHORT_VIDEO

      lower.contains("spotify") ||
        lower.contains("youtube.music") ||
        lower.contains("apple.android.music") ||
        lower.contains("deezer") ||
        lower.contains("soundcloud") ||
        lower.contains("audible") ||
        lower.contains("podcast") -> AppProfile.MUSIC

      lower.contains("kindle") ||
        lower.contains("chrome") ||
        lower.contains("firefox") ||
        lower.contains("browser") ||
        lower.contains("acrobat") ||
        lower.contains("docs") ||
        lower.contains("ebook") -> AppProfile.READER

      lower.contains("camera") || lower.contains("opencamera") -> AppProfile.CAMERA
      else -> AppProfile.GENERAL
    }
  }

  fun profileActionFor(profile: AppProfile, gesture: GestureType): DeviceAction? {
    return when (profile) {
      AppProfile.GENERAL -> null // Use user's general mappings
      AppProfile.SHORT_VIDEO ->
        when (gesture) {
          GestureType.SWIPE_UP -> DeviceAction.TOUCH_SCROLL_DOWN
          GestureType.SWIPE_DOWN -> DeviceAction.TOUCH_SCROLL_UP
          GestureType.SWIPE_LEFT -> DeviceAction.GLOBAL_BACK
          GestureType.SWIPE_RIGHT -> DeviceAction.TOUCH_SWIPE_LEFT
          GestureType.PALM_HOLD -> DeviceAction.TOUCH_CENTER_TAP
          GestureType.PINCH_TAP -> DeviceAction.TOUCH_CENTER_TAP
          GestureType.AIR_PUSH -> DeviceAction.TOUCH_CENTER_TAP
          GestureType.WAVE_SHAKE -> DeviceAction.GLOBAL_BACK
          GestureType.BIMANUAL_SPREAD -> DeviceAction.VOLUME_UP
          GestureType.BIMANUAL_PINCH -> DeviceAction.VOLUME_DOWN
          GestureType.FIST_GRAB -> DeviceAction.MEDIA_PLAY_PAUSE
          GestureType.PEACE_V -> DeviceAction.GLOBAL_SCREENSHOT
          GestureType.THUMBS_UP -> DeviceAction.VOLUME_UP
          GestureType.THUMBS_DOWN -> DeviceAction.VOLUME_DOWN
          GestureType.OK_SIGN -> DeviceAction.TOUCH_CENTER_TAP
          GestureType.PROXIMITY_COVER -> DeviceAction.GLOBAL_HOME
          GestureType.HEAD_TURN_LEFT -> DeviceAction.VOLUME_DOWN
          GestureType.HEAD_TURN_RIGHT -> DeviceAction.VOLUME_UP
          GestureType.BLINK_WINK -> DeviceAction.NONE
          else -> null
        }
      AppProfile.MUSIC ->
        when (gesture) {
          GestureType.SWIPE_LEFT -> DeviceAction.MEDIA_PREVIOUS
          GestureType.SWIPE_RIGHT -> DeviceAction.MEDIA_NEXT
          GestureType.SWIPE_UP -> DeviceAction.VOLUME_UP
          GestureType.SWIPE_DOWN -> DeviceAction.VOLUME_DOWN
          GestureType.PALM_HOLD -> DeviceAction.MEDIA_PLAY_PAUSE
          GestureType.PINCH_TAP -> DeviceAction.MEDIA_PLAY_PAUSE
          GestureType.FIST_GRAB -> DeviceAction.MEDIA_PLAY_PAUSE
          GestureType.PEACE_V -> DeviceAction.MEDIA_NEXT
          GestureType.THREE_FINGERS -> DeviceAction.MEDIA_PREVIOUS
          GestureType.THUMBS_UP -> DeviceAction.VOLUME_UP
          GestureType.THUMBS_DOWN -> DeviceAction.VOLUME_DOWN
          GestureType.AIR_PUSH -> DeviceAction.MEDIA_PLAY_PAUSE
          GestureType.WAVE_SHAKE -> DeviceAction.VOLUME_MUTE
          GestureType.BIMANUAL_SPREAD -> DeviceAction.VOLUME_UP
          GestureType.BIMANUAL_PINCH -> DeviceAction.VOLUME_DOWN
          GestureType.PROXIMITY_COVER -> DeviceAction.VOLUME_MUTE
          GestureType.HEAD_TURN_LEFT -> DeviceAction.MEDIA_PREVIOUS
          GestureType.HEAD_TURN_RIGHT -> DeviceAction.MEDIA_NEXT
          GestureType.BLINK_WINK -> DeviceAction.NONE
          else -> null
        }
      AppProfile.READER ->
        when (gesture) {
          GestureType.SWIPE_LEFT -> DeviceAction.TOUCH_SWIPE_LEFT
          GestureType.SWIPE_RIGHT -> DeviceAction.TOUCH_SWIPE_RIGHT
          GestureType.SWIPE_UP -> DeviceAction.TOUCH_SCROLL_DOWN
          GestureType.SWIPE_DOWN -> DeviceAction.TOUCH_SCROLL_UP
          GestureType.PALM_HOLD -> DeviceAction.GLOBAL_BACK
          GestureType.PINCH_TAP -> DeviceAction.TOUCH_CENTER_TAP
          GestureType.PEACE_V -> DeviceAction.TOUCH_SWIPE_RIGHT
          GestureType.THUMBS_UP -> DeviceAction.TOUCH_SCROLL_UP
          GestureType.THUMBS_DOWN -> DeviceAction.TOUCH_SCROLL_DOWN
          GestureType.WAVE_SHAKE -> DeviceAction.GLOBAL_BACK
          GestureType.BIMANUAL_SPREAD -> DeviceAction.VOLUME_UP
          GestureType.BIMANUAL_PINCH -> DeviceAction.VOLUME_DOWN
          GestureType.PROXIMITY_COVER -> DeviceAction.GLOBAL_HOME
          GestureType.HEAD_TURN_LEFT -> DeviceAction.TOUCH_SWIPE_RIGHT
          GestureType.HEAD_TURN_RIGHT -> DeviceAction.TOUCH_SWIPE_LEFT
          GestureType.BLINK_WINK -> DeviceAction.TOUCH_SCROLL_DOWN
          else -> null
        }
      AppProfile.CAMERA ->
        when (gesture) {
          GestureType.PALM_HOLD -> DeviceAction.VOLUME_UP // Shutter key in Android Camera apps
          GestureType.PINCH_TAP -> DeviceAction.VOLUME_UP
          GestureType.PEACE_V -> DeviceAction.VOLUME_UP // V-sign remote shutter
          GestureType.OK_SIGN -> DeviceAction.VOLUME_UP
          GestureType.AIR_PUSH -> DeviceAction.VOLUME_UP
          GestureType.WAVE_SHAKE -> DeviceAction.GLOBAL_BACK
          GestureType.BIMANUAL_SPREAD -> DeviceAction.VOLUME_UP
          GestureType.BIMANUAL_PINCH -> DeviceAction.VOLUME_DOWN
          GestureType.SWIPE_LEFT -> DeviceAction.GLOBAL_BACK
          GestureType.PROXIMITY_COVER -> DeviceAction.GLOBAL_HOME
          else -> null
        }
    }
  }
}
