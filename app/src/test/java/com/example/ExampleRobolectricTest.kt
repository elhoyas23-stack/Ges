package com.example

import android.content.Context
import androidx.test.core.app.ApplicationProvider
import com.example.data.GesturePreferencesRepository
import com.example.model.DeviceAction
import com.example.model.GestureType
import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test
import org.junit.runner.RunWith
import org.robolectric.RobolectricTestRunner
import org.robolectric.annotation.Config

@RunWith(RobolectricTestRunner::class)
@Config(sdk = [36])
class ExampleRobolectricTest {

  @Test
  fun `read string from context`() {
    val context = ApplicationProvider.getApplicationContext<Context>()
    val appName = context.getString(R.string.app_name)
    assertEquals("GestoCam", appName)
  }

  @Test
  fun `default gesture mappings provide core navigation and media actions`() {
    assertEquals(
      DeviceAction.GLOBAL_BACK,
      GesturePreferencesRepository.defaultActionFor(GestureType.SWIPE_LEFT),
    )
    assertEquals(
      DeviceAction.MEDIA_PLAY_PAUSE,
      GesturePreferencesRepository.defaultActionFor(GestureType.PALM_HOLD),
    )
    assertTrue(GesturePreferencesRepository.defaultEnabledFor(GestureType.SWIPE_DOWN))
  }
}
