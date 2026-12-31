package com.docscanai.v2.detection

import android.content.Context
import android.hardware.Sensor
import android.hardware.SensorEvent
import android.hardware.SensorEventListener
import android.hardware.SensorManager
import android.os.Handler
import android.os.HandlerThread
import android.os.SystemClock
import com.docscanai.v2.core.util.Diag
import java.util.concurrent.atomic.AtomicLong
import kotlin.math.sqrt

/**
 * Lightweight hardware motion gate backed by `TYPE_GYROSCOPE` + `TYPE_LINEAR_ACCELERATION`.
 *
 * Marks [isMoving] true whenever angular speed exceeds [GYRO_THRESHOLD_RAD_S] or linear
 * acceleration exceeds [ACCEL_THRESHOLD_MS2], keeping a [HOLD_TAIL_MS] tail after motion settles.
 * Degrades safely to `isMoving == false` when sensors are absent.
 */
class ImuMotionMonitor(
    context: Context,
    private val gyroThresholdRadS: Float = GYRO_THRESHOLD_RAD_S,
    private val accelThresholdMs2: Float = ACCEL_THRESHOLD_MS2,
    private val holdTailMs: Long = HOLD_TAIL_MS
) : SensorEventListener {

    private val sensorManager = context.applicationContext.getSystemService(Context.SENSOR_SERVICE) as? SensorManager
    private val gyroSensor: Sensor? = sensorManager?.getDefaultSensor(Sensor.TYPE_GYROSCOPE)
    private val accelSensor: Sensor? = sensorManager?.getDefaultSensor(Sensor.TYPE_LINEAR_ACCELERATION)

    private val lastMotionAtMs = AtomicLong(0L)
    private val lastUnsteadyAtMs = AtomicLong(0L)
    @Volatile private var started = false
    private var sensorThread: HandlerThread? = null
    private var sensorHandler: Handler? = null

    val isMoving: Boolean
        get() {
            val last = lastMotionAtMs.get()
            if (last <= 0L) return false
            return (SystemClock.elapsedRealtime() - last) <= holdTailMs
        }

    /** Stricter stillness gate for auto-capture: requires [STILL_SETTLE_MS] without gentle framing drift. */
    val isStill: Boolean
        get() {
            val last = lastUnsteadyAtMs.get()
            if (last <= 0L) return true
            return (SystemClock.elapsedRealtime() - last) > STILL_SETTLE_MS
        }

    fun start() {
        if (started || sensorManager == null) return
        started = true
        lastMotionAtMs.set(0L)
        lastUnsteadyAtMs.set(0L)
        val thread = HandlerThread("docscan-imu").apply { start() }
        val handler = Handler(thread.looper)
        sensorThread = thread
        sensorHandler = handler
        val okGyro = gyroSensor?.let {
            sensorManager.registerListener(this, it, SensorManager.SENSOR_DELAY_GAME, handler)
        } ?: false
        val okAccel = accelSensor?.let {
            sensorManager.registerListener(this, it, SensorManager.SENSOR_DELAY_GAME, handler)
        } ?: false
        Diag.log(TAG, "IMU started gyro=$okGyro accel=$okAccel (bg thread)")
    }

    fun stop() {
        if (!started) return
        started = false
        runCatching { sensorManager?.unregisterListener(this) }
        sensorThread?.let { runCatching { it.quitSafely() } }
        sensorThread = null
        sensorHandler = null
        lastMotionAtMs.set(0L)
        lastUnsteadyAtMs.set(0L)
    }

    override fun onSensorChanged(event: SensorEvent?) {
        val values = event?.values ?: return
        if (values.size < 3) return
        val x = values[0]
        val y = values[1]
        val z = values[2]
        val norm = sqrt((x * x + y * y + z * z).toDouble()).toFloat()
        val now = SystemClock.elapsedRealtime()
        when (event.sensor.type) {
            Sensor.TYPE_GYROSCOPE -> {
                if (norm > gyroThresholdRadS) lastMotionAtMs.set(now)
                if (norm > STILL_GYRO_RAD_S) lastUnsteadyAtMs.set(now)
            }
            Sensor.TYPE_LINEAR_ACCELERATION -> {
                if (norm > accelThresholdMs2) lastMotionAtMs.set(now)
                if (norm > STILL_ACCEL_MS2) lastUnsteadyAtMs.set(now)
            }
        }
    }

    override fun onAccuracyChanged(sensor: Sensor?, accuracy: Int) = Unit

    companion object {
        private const val TAG = "IMU"
        const val GYRO_THRESHOLD_RAD_S = 0.35f
        const val ACCEL_THRESHOLD_MS2 = 0.65f
        const val HOLD_TAIL_MS = 120L
        const val STILL_GYRO_RAD_S = 0.25f
        const val STILL_ACCEL_MS2 = 0.55f
        const val STILL_SETTLE_MS = 180L
    }
}
