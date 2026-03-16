package com.example.receptionist

import android.Manifest
import android.content.pm.PackageManager
import android.graphics.Bitmap
import android.graphics.Color
import android.os.Bundle
import android.os.Handler
import android.os.Looper
import android.util.Log
import androidx.appcompat.app.AppCompatActivity
import androidx.core.app.ActivityCompat
import androidx.core.content.ContextCompat
import androidx.palette.graphics.Palette
import com.google.mlkit.vision.common.InputImage
import com.google.mlkit.vision.objects.ObjectDetection
import com.google.mlkit.vision.objects.defaults.ObjectDetectorOptions
import com.robotemi.sdk.Robot
import com.robotemi.sdk.TtsRequest
import com.robotemi.sdk.Robot.AsrListener
import com.robotemi.sdk.Robot.TtsListener
import com.robotemi.sdk.listeners.OnRobotReadyListener
import com.robotemi.sdk.listeners.OnConversationStatusChangedListener
import com.robotemi.sdk.listeners.OnGoToLocationStatusChangedListener
import com.robotemi.sdk.SttLanguage
import org.tensorflow.lite.task.audio.classifier.AudioClassifier
import java.util.*
import kotlin.concurrent.scheduleAtFixedRate
import kotlin.math.pow

class MainActivity : AppCompatActivity(),
    OnRobotReadyListener,
    AsrListener,
    TtsListener,
    OnConversationStatusChangedListener,
    OnGoToLocationStatusChangedListener {

    private lateinit var robot: Robot

    // YAMNet variables
    private var classifier: AudioClassifier? = null
    private var audioRecord: android.media.AudioRecord? = null
    private var classificationTimer: Timer? = null

    // Cooldown variables
    private var lastDoorbellTime: Long = 0
    private val DOORBELL_COOLDOWN_MS = 5000

    private val REQUEST_RECORD_AUDIO = 1337
    private val MODEL_FILE = "yamnet.tflite"
    private val DOORBELL_CLASSES = listOf("Doorbell", "Ding-dong", "Chime", "Knock", "Ding", "Buzzer")

    // ML Kit Object Detector
    private val options = ObjectDetectorOptions.Builder()
        .setDetectorMode(ObjectDetectorOptions.SINGLE_IMAGE_MODE)
        .enableMultipleObjects()
        .build()
    private val objectDetector = ObjectDetection.getClient(options)

    data class Guest(
        var name: String = "",
        var drink: String = "",
        var visualAttribute: String = ""
    )

    private enum class ConversationState {
        ASKING_NAME,
        ASKING_DRINK,
        WAITING_FOR_BAG,
        PLACING_BAG,
        IDLE
    }

    private var guest1 = Guest()
    private var userName: String = ""
    private var userDrink: String = ""
    private var currentState = ConversationState.IDLE
    private val mainHandler = Handler(Looper.getMainLooper())

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        setContentView(R.layout.activity_main)

        robot = Robot.getInstance()

        if (ContextCompat.checkSelfPermission(this, Manifest.permission.RECORD_AUDIO)
            != PackageManager.PERMISSION_GRANTED) {
            ActivityCompat.requestPermissions(this, arrayOf(Manifest.permission.RECORD_AUDIO), REQUEST_RECORD_AUDIO)
        } else {
            startAudioClassification()
        }
    }

    override fun onStart() {
        super.onStart()
        robot.addOnRobotReadyListener(this)
        robot.addAsrListener(this)
        robot.addTtsListener(this)
        robot.addOnConversationStatusChangedListener(this)
        robot.addOnGoToLocationStatusChangedListener(this)
    }

    override fun onStop() {
        robot.removeOnRobotReadyListener(this)
        robot.removeAsrListener(this)
        robot.removeTtsListener(this)
        robot.removeOnConversationStatusChangedListener(this)
        robot.removeOnGoToLocationStatusChangedListener(this)
        stopAudioClassification()
        super.onStop()
    }

    override fun onRobotReady(isReady: Boolean) {
        if (isReady) {
            robot.hideTopBar()
            Log.d("RobotLocations", "Available: ${robot.locations}")

            val doorLocation = "door"
            if (robot.locations.any { it.equals(doorLocation, ignoreCase = true) }) {
                Log.d("Navigation", "Going to door immediately on ready")
                robot.goTo(doorLocation)
            } else {
                Log.e("Navigation", "Location 'door' not found. Starting conversation as fallback.")
                currentState = ConversationState.ASKING_NAME
                robot.askQuestion("Hi there, what is your name?")
            }
        }
    }

    override fun onGoToLocationStatusChanged(
        location: String,
        status: String,
        descriptionId: Int,
        description: String
    ) {
        Log.d("GoToStatus", "Location: $location, Status: $status")

        if (status == OnGoToLocationStatusChangedListener.COMPLETE) {
            when {
                location.equals("door", ignoreCase = true) -> {
                    // Removed the 500ms delay here
                    currentState = ConversationState.ASKING_NAME
                    robot.askQuestion("Hi there, what is your name?")
                }
                location.equals("living room 2", ignoreCase = true) -> {
                    robot.speak(TtsRequest.create("We are at the living room. I will take you to an available seat.", false))
                    val seatLocation = "seat 1"
                    if (robot.locations.any { it.equals(seatLocation, ignoreCase = true) }) {
                        robot.goTo(seatLocation)
                    } else {
                        Log.e("Navigation", "Location '$seatLocation' not found.")
                    }
                }
                location.equals("seat 1", ignoreCase = true) -> {
                    Log.d("Navigation", "Successfully arrived at seat 1")
                    robot.speak(TtsRequest.create("Please take a seat.", true))
                }
            }
        }
    }

    override fun onAsrResult(asrResult: String, sttLanguage: SttLanguage) {
        Log.d("ASR_Result", "Heard: $asrResult")

        when (currentState) {
            ConversationState.ASKING_NAME -> {
                userName = asrResult
                guest1.name = userName
                currentState = ConversationState.ASKING_DRINK
                robot.askQuestion("Nice to meet you, $userName. What is your favourite drink?")
            }
            ConversationState.ASKING_DRINK -> {
                userDrink = asrResult
                guest1.drink = userDrink

                robot.finishConversation()

                // Removed the 100ms delay here
                currentState = ConversationState.WAITING_FOR_BAG
                val request = TtsRequest.create("Got it! Your name is $userName, and your favourite drink is $userDrink.", true)
                robot.speak(request)
            }
            ConversationState.PLACING_BAG -> {
                robot.finishConversation()

                // Removed the 100ms delay here
                currentState = ConversationState.IDLE
                robot.speak(TtsRequest.create("Thank you. I will take you to the living room now.", true))

                val currentFrame = getCurrentCameraFrame()

                extractGuestAttribute(currentFrame) { colorString ->
                    guest1.visualAttribute = colorString

                    val destination = "living room 2"
                    if (robot.locations.any { it.equals(destination, ignoreCase = true) }) {
                        robot.goTo(destination)
                    } else {
                        Log.e("Navigation", "Location 'Living Room 2' not found.")
                    }
                }
            }
            else -> {}
        }
    }

    override fun onTtsStatusChanged(ttsRequest: TtsRequest) {
        if (ttsRequest.status == TtsRequest.Status.COMPLETED && currentState == ConversationState.WAITING_FOR_BAG) {
            // Removed the 10-second bagTimerRunnable delay here.
            // Temi will now immediately ask the next question after finishing the previous sentence.
            currentState = ConversationState.PLACING_BAG
            robot.askQuestion("Place the bag on the tray and let me know when you have finished.")
        }
    }

    override fun onConversationStatusChanged(status: Int, text: String) {
        if (status == OnConversationStatusChangedListener.IDLE) {
            if (currentState == ConversationState.ASKING_NAME ||
                currentState == ConversationState.ASKING_DRINK ||
                currentState == ConversationState.PLACING_BAG) {

                // Kept the 2000ms delay here as this is a fallback timeout (preventing the robot from instantly spamming the question if the user is silent), not a conversation delay.
                mainHandler.postDelayed({
                    when (currentState) {
                        ConversationState.ASKING_NAME -> robot.askQuestion("I'm still listening. What is your name?")
                        ConversationState.ASKING_DRINK -> robot.askQuestion("I missed that. What is your favourite drink?")
                        ConversationState.PLACING_BAG -> robot.askQuestion("Please let me know when you have finished placing your bag.")
                        else -> {}
                    }
                }, 2000)
            }
        }
    }

    // --- Vision Logic ---
    private fun extractGuestAttribute(cameraFrame: Bitmap, onResult: (String) -> Unit) {
        val image = InputImage.fromBitmap(cameraFrame, 0)

        objectDetector.process(image)
            .addOnSuccessListener { detectedObjects ->
                if (detectedObjects.isNotEmpty()) {
                    val boundingBox = detectedObjects[0].boundingBox

                    val left = boundingBox.left.coerceAtLeast(0)
                    val top = (boundingBox.top + (boundingBox.height() / 4)).coerceAtLeast(0)
                    val width = boundingBox.width().coerceAtMost(cameraFrame.width - left)
                    val height = (boundingBox.height() / 2).coerceAtMost(cameraFrame.height - top)

                    if (width > 0 && height > 0) {
                        val torsoBitmap = Bitmap.createBitmap(cameraFrame, left, top, width, height)

                        Palette.from(torsoBitmap).generate { palette ->
                            val dominantSwatch = palette?.dominantSwatch
                            val rgbColor = dominantSwatch?.rgb ?: Color.BLACK

                            val colorName = getColorNameFromRgb(rgbColor)
                            onResult(colorName)
                        }
                    } else {
                        onResult("unknown colour")
                    }
                } else {
                    onResult("unknown colour")
                }
            }
            .addOnFailureListener {
                Log.e("Vision", "Object detection failed", it)
                onResult("unknown colour")
            }
    }

    private fun getColorNameFromRgb(color: Int): String {
        val r = (color shr 16) and 0xFF
        val g = (color shr 8) and 0xFF
        val b = color and 0xFF

        val colors = mapOf(
            "red" to intArrayOf(255, 0, 0),
            "green" to intArrayOf(0, 255, 0),
            "blue" to intArrayOf(0, 0, 255),
            "black" to intArrayOf(0, 0, 0),
            "white" to intArrayOf(255, 255, 255),
            "yellow" to intArrayOf(255, 255, 0),
            "orange" to intArrayOf(255, 165, 0),
            "purple" to intArrayOf(128, 0, 128)
        )

        var closestColorName = "unknown colour"
        var minDistance = Double.MAX_VALUE

        for ((name, rgb) in colors) {
            val dist = (r - rgb[0]).toDouble().pow(2.0) +
                    (g - rgb[1]).toDouble().pow(2.0) +
                    (b - rgb[2]).toDouble().pow(2.0)
            if (dist < minDistance) {
                minDistance = dist
                closestColorName = name
            }
        }
        return closestColorName
    }

    private fun getCurrentCameraFrame(): Bitmap {
        val fallbackBitmap = Bitmap.createBitmap(100, 100, Bitmap.Config.ARGB_8888)
        fallbackBitmap.eraseColor(Color.RED)
        return fallbackBitmap
    }

    // --- YAMNet Doorbell Logic ---
    private fun startAudioClassification() {
        if (classifier != null) return
        try {
            classifier = AudioClassifier.createFromFile(this, MODEL_FILE)
            val record = classifier!!.createAudioRecord()
            record.startRecording()
            audioRecord = record
            val audioTensor = classifier!!.createInputTensorAudio()

            classificationTimer = Timer()
            classificationTimer?.scheduleAtFixedRate(0, 500) {
                audioTensor.load(audioRecord)
                val results = classifier!!.classify(audioTensor)
                val topDoorbell = results[0].categories.find {
                    it.label in DOORBELL_CLASSES && it.score > 0.3f
                }
                if (topDoorbell != null) {
                    val currentTime = System.currentTimeMillis()
                    if (currentTime - lastDoorbellTime > DOORBELL_COOLDOWN_MS) {
                        lastDoorbellTime = currentTime

                        runOnUiThread {
                            // Removed the cancellation of bagTimerRunnable here as the timer no longer exists

                            robot.finishConversation()
                            currentState = ConversationState.IDLE

                            robot.speak(TtsRequest.create("Excuse me, someone is at the door.", false))

                            val doorLocation = "door"
                            if (robot.locations.any { it.equals(doorLocation, ignoreCase = true) }) {
                                Log.d("DoorbellEvent", "Navigating to $doorLocation")
                                robot.goTo(doorLocation)
                            } else {
                                Log.e("Navigation", "Location '$doorLocation' not found.")
                                robot.speak(TtsRequest.create("I heard the doorbell, but I don't know where the door is.", false))
                            }
                        }
                    }
                }
            }
        } catch (e: Exception) {
            Log.e("AudioClassification", "Error", e)
        }
    }

    private fun stopAudioClassification() {
        classificationTimer?.cancel()
        audioRecord?.stop()
        audioRecord?.release()
        classifier?.close()
    }

    override fun onRequestPermissionsResult(requestCode: Int, permissions: Array<out String>, grantResults: IntArray) {
        super.onRequestPermissionsResult(requestCode, permissions, grantResults)
        if (requestCode == REQUEST_RECORD_AUDIO && grantResults.isNotEmpty() && grantResults[0] == PackageManager.PERMISSION_GRANTED) {
            startAudioClassification()
        }
    }
}