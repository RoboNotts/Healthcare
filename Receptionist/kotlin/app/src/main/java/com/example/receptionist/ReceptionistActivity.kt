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

open class ReceptionistActivity : AppCompatActivity(),
    OnRobotReadyListener,
    AsrListener,
    TtsListener,
    OnConversationStatusChangedListener,
    OnGoToLocationStatusChangedListener {

    protected lateinit var robot: Robot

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
        IDLE,
        FINISHED
    }

    private var guest1 = Guest()
    private var guest2 = Guest()
    private var currentGuestNumber = 1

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
            val homeLocation = "home base"
            if (robot.locations.any { it.equals(homeLocation, ignoreCase = true) }) {
                robot.goTo(homeLocation)
            }
            currentState = ConversationState.IDLE
            currentGuestNumber = 1
        }
    }

    override fun onGoToLocationStatusChanged(
        location: String,
        status: String,
        descriptionId: Int,
        description: String
    ) {
        if (status == OnGoToLocationStatusChangedListener.COMPLETE) {
            when {
                location.equals("home base", ignoreCase = true) -> {
                    if (currentState != ConversationState.FINISHED) {
                        currentState = ConversationState.IDLE
                    }
                }
                location.equals("door", ignoreCase = true) -> {
                    currentState = ConversationState.ASKING_NAME
                    robot.askQuestion("Hi there, what is your name?")
                }
                location.equals("living room 2", ignoreCase = true) -> {
                    robot.speak(TtsRequest.create("We are at the living room. I will take you to your seat.", false))
                    val seatLocation = if (currentGuestNumber == 1) "seat 1" else "seat 2"
                    if (robot.locations.any { it.equals(seatLocation, ignoreCase = true) }) {
                        robot.goTo(seatLocation)
                    }
                }
                location.equals("seat 1", ignoreCase = true) || location.equals("seat 2", ignoreCase = true) -> {
                    robot.speak(TtsRequest.create("Please take a seat.", false))

                    if (currentGuestNumber == 1) {
                        // Prepare for Guest 2
                        currentGuestNumber = 2
                        robot.goTo("home base")
                    } else {
                        // Sequence complete
                        currentState = ConversationState.FINISHED
                        robot.speak(TtsRequest.create("All guests are seated. Returning to base.", false))
                        robot.goTo("home base")
                    }
                }
            }
        }
    }

    override fun onAsrResult(asrResult: String, sttLanguage: SttLanguage) {
        when (currentState) {
            ConversationState.ASKING_NAME -> {
                var spokenText = asrResult.lowercase()
                val prefixes = listOf("my name is ", "i am ", "i'm ", "call me ", "it is ", "it's ")
                for (prefix in prefixes) {
                    if (spokenText.startsWith(prefix)) {
                        spokenText = spokenText.removePrefix(prefix).trim()
                        break
                    }
                }
                userName = spokenText.replaceFirstChar { it.uppercase() }

                if (currentGuestNumber == 1) guest1.name = userName else guest2.name = userName

                currentState = ConversationState.ASKING_DRINK
                robot.askQuestion("Nice to meet you, $userName. What is your favourite drink?")
            }
            ConversationState.ASKING_DRINK -> {
                userDrink = asrResult
                robot.finishConversation()

                if (currentGuestNumber == 1) {
                    guest1.drink = userDrink
                    robot.speak(TtsRequest.create("Got it! Your favourite drink is $userDrink. I will take you to the living room now.", true))
                    startNavigationToLivingRoom(guest1)
                } else {
                    guest2.drink = userDrink
                    currentState = ConversationState.WAITING_FOR_BAG
                    val request = TtsRequest.create("Got it! Your name is $userName, and your favourite drink is $userDrink.", true)
                    robot.speak(request)
                }
            }
            ConversationState.PLACING_BAG -> {
                robot.finishConversation()
                robot.speak(TtsRequest.create("Thank you. I will take you to the living room now.", true))
                startNavigationToLivingRoom(guest2)
            }
            else -> {}
        }
    }

    override fun onTtsStatusChanged(ttsRequest: TtsRequest) {
        if (ttsRequest.status == TtsRequest.Status.COMPLETED && currentState == ConversationState.WAITING_FOR_BAG) {
            currentState = ConversationState.PLACING_BAG
            robot.askQuestion("Place the bag on the tray and let me know when you have finished.")
        }
    }

    override fun onConversationStatusChanged(status: Int, text: String) {
        if (status == OnConversationStatusChangedListener.IDLE) {
            if (currentState == ConversationState.ASKING_NAME ||
                currentState == ConversationState.ASKING_DRINK ||
                currentState == ConversationState.PLACING_BAG) {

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
                            if (currentState == ConversationState.IDLE) {
                                robot.finishConversation()
                                robot.speak(TtsRequest.create("Excuse me, I hear the doorbell.", false))
                                val doorLocation = "door"
                                if (robot.locations.any { it.equals(doorLocation, ignoreCase = true) }) {
                                    robot.goTo(doorLocation)
                                }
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

    private fun startNavigationToLivingRoom(guest: Guest) {
        val currentFrame = getCurrentCameraFrame()
        extractGuestAttribute(currentFrame) { colorString ->
            guest.visualAttribute = colorString
            val destination = "living room 2"
            if (robot.locations.any { it.equals(destination, ignoreCase = true) }) {
                robot.goTo(destination)
            }
        }
    }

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
}