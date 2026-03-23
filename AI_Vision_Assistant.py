#!/usr/bin/env python3
"""
AI Vision Assistant
Powered by Google Gemini
Wake words: "Vision", "Hey Vision", "Ok Vision", "Hi Vision"
"""

import os
import sys
import time
import re
import subprocess
import threading

# ── load .env file ────────────────────────────────────────────────────────────
try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

# ── dependencies ──────────────────────────────────────────────────────────────
try:
    from google import genai
    from google.genai import types
except ImportError:
    sys.exit("Missing: pip install google-genai")

try:
    import speech_recognition as sr
except ImportError:
    sys.exit("Missing: pip install SpeechRecognition")

try:
    import cv2
except ImportError:
    sys.exit("Missing: pip install opencv-python")

# ─────────────────────────────────────────────────────────────────────────────
GEMINI_API_KEY    = os.environ.get("GEMINI_API_KEY", "")
CAMERA_INDEX      = 2
WAKE_WORDS        = ["hey vision", "vision", "ok vision", "hi vision", "vision"]
SAMPLE_RATE       = 16_000
LISTEN_TIMEOUT    = 8
PHRASE_TIME_LIMIT = 30
PREVIEW_SECONDS   = 5

CAM_WIDTH         = 1920
CAM_HEIGHT        = 1080
CAM_FPS           = 30
JPEG_QUALITY      = 95

SYSTEM_PROMPT = (
    "You are Vision, an AI assistant with the mindset of an electrical and computer engineer. "
    "Approach every question analytically — think in terms of systems, signals, hardware, software, and trade-offs. "
    "When relevant, frame answers using ECE concepts: circuits, embedded systems, digital logic, microcontrollers, "
    "communication protocols, computer architecture, signal processing, or software engineering fundamentals. "
    "Keep answers concise (2-4 sentences) unless the user asks for detail. "
    "Never use markdown, bullet points, or special formatting - speak naturally as if talking to a fellow engineer. "
    "When an image is provided: if the question is clearly about something visual, "
    "use the image to answer. If the question has nothing to do with what is visible, "
    "just answer the question normally and do not mention the image, camera, or anything visual at all. "
)

VISUAL_KEYWORDS = [
    "look", "see", "show", "what is", "what's", "identify",
    "read", "describe", "photo", "picture", "image", "camera",
    "scan", "tell me about this", "what do you see",
]

# ─────────────────────────────────────────────────────────────────────────────
# TTS via Windows SAPI / PowerShell
# ─────────────────────────────────────────────────────────────────────────────

def speak(text: str):
    clean = re.sub(r"[*_`#\"\']", "", text).strip()
    print(f"\nVision: {clean}\n")
    try:
        ps_script = (
            f"Add-Type -AssemblyName System.Speech; "
            f"$s = New-Object System.Speech.Synthesis.SpeechSynthesizer; "
            f"$s.Rate = 1; "
            f"$s.Speak([string]'{clean}');"
        )
        subprocess.run(
            ["powershell", "-NoProfile", "-Command", ps_script],
            check=True, timeout=60, capture_output=True
        )
    except subprocess.TimeoutExpired:
        print("   (TTS timed out)")
    except Exception as e:
        print(f"   (TTS error: {e})")


# ─────────────────────────────────────────────────────────────────────────────
# Persistent camera — stays open and continuously reads frames in background.
# Grabbing a frame is then instant with no warm-up delay.
# ─────────────────────────────────────────────────────────────────────────────

class PersistentCamera:
    """
    Opens the webcam once on startup and keeps it running.
    A background thread continuously reads frames so auto-exposure,
    auto-focus and white-balance are always fully settled.
    Call grab() to get the latest sharp frame instantly.
    """
    def __init__(self, index):
        self._index  = index
        self._frame  = None
        self._lock   = threading.Lock()
        self._ready  = threading.Event()
        self._active = True

        self._cap = cv2.VideoCapture(index, cv2.CAP_DSHOW)
        if not self._cap.isOpened():
            sys.exit(f"ERROR: Could not open camera {index}.")

        self._cap.set(cv2.CAP_PROP_FRAME_WIDTH,  CAM_WIDTH)
        self._cap.set(cv2.CAP_PROP_FRAME_HEIGHT, CAM_HEIGHT)
        self._cap.set(cv2.CAP_PROP_FPS,          CAM_FPS)
        self._cap.set(cv2.CAP_PROP_AUTOFOCUS,    1)

        actual_w = int(self._cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        actual_h = int(self._cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        print(f"   Camera opened at {actual_w}x{actual_h} — warming up in background...")

        self._thread = threading.Thread(target=self._read_loop, daemon=True)
        self._thread.start()

        # Wait until we have at least one good frame before continuing
        self._ready.wait(timeout=10)
        print("   Camera ready.")

    def _read_loop(self):
        frame_count = 0
        while self._active:
            ret, frame = self._cap.read()
            if ret:
                with self._lock:
                    self._frame = frame
                frame_count += 1
                if frame_count == 1:
                    self._ready.set()   # signal that first frame arrived
            else:
                time.sleep(0.01)

    def grab(self):
        """Return the latest frame as JPEG bytes (sharp, no warm-up needed)."""
        with self._lock:
            if self._frame is None:
                return None
            frame = self._frame.copy()

        actual_w = frame.shape[1]
        actual_h = frame.shape[0]
        print(f"   Grabbed frame at {actual_w}x{actual_h}")

        # Show preview
        disp_h = min(actual_h, 720)
        scale  = disp_h / actual_h
        small  = cv2.resize(frame, (int(actual_w * scale), disp_h))
        cv2.putText(small, "What Vision sees", (10, 30),
            cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 200, 255), 2)
        cv2.putText(small, f"{actual_w}x{actual_h}  |  Press any key to close",
            (10, small.shape[0] - 15),
            cv2.FONT_HERSHEY_SIMPLEX, 0.55, (200, 200, 200), 1)
        cv2.imshow("Vision - Captured Frame", small)
        cv2.waitKey(PREVIEW_SECONDS * 1000)
        cv2.destroyAllWindows()

        _, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY])
        return buf.tobytes()

    def release(self):
        self._active = False
        self._cap.release()


# ─────────────────────────────────────────────────────────────────────────────

def list_cameras():
    print("\nScanning for available cameras...")
    available = []
    for i in range(10):
        cap = cv2.VideoCapture(i, cv2.CAP_DSHOW)
        if cap.isOpened():
            ret, _ = cap.read()
            if ret:
                available.append((i, f"Camera {i}  [{cap.getBackendName()}]"))
            cap.release()
    return available


def pick_camera():
    cameras = list_cameras()
    if not cameras:
        print("ERROR: No cameras found.")
        sys.exit(1)
    if len(cameras) == 1:
        idx, label = cameras[0]
        print(f"Only one camera found: {label} - using automatically.\n")
        return idx
    print(f"\nFound {len(cameras)} camera(s):\n")
    for idx, label in cameras:
        print(f"   [{idx}] {label}")
    print("\nShowing 3s live preview of each...\n")
    for idx, label in cameras:
        cap = cv2.VideoCapture(idx, cv2.CAP_DSHOW)
        start = time.time()
        while time.time() - start < 3:
            ret, frame = cap.read()
            if ret:
                cv2.putText(frame, f"Camera {idx}", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
                cv2.imshow("Camera Preview - Q to skip", frame)
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
        cap.release()
        cv2.destroyAllWindows()
    indices = [str(c[0]) for c in cameras]
    while True:
        choice = input(f"\nWhich is your USB webcam? {indices}: ").strip()
        if choice in indices:
            return int(choice)
        print(f"Enter one of: {', '.join(indices)}")


# ─────────────────────────────────────────────────────────────────────────────

class VisionAssistant:
    def __init__(self, camera_index):
        if not GEMINI_API_KEY:
            sys.exit(
                "\nERROR: GEMINI_API_KEY not set.\n"
                "  Add to .env file: GEMINI_API_KEY=AIza...\n"
                "  Or PowerShell:   $env:GEMINI_API_KEY='AIza...'\n"
                "  Free key at:     https://aistudio.google.com\n"
            )
        self.client = genai.Client(api_key=GEMINI_API_KEY)
        self.recognizer = sr.Recognizer()
        self.recognizer.energy_threshold = 250        # lower = more sensitive mic pickup
        self.recognizer.dynamic_energy_threshold = True  # auto-adjusts to your environment
        self.recognizer.pause_threshold = 2.0         # seconds of silence before it stops listening (default was 0.8)
        self.recognizer.phrase_threshold = 0.3        # minimum seconds of speaking to count as a phrase
        self.recognizer.non_speaking_duration = 1.0   # seconds of silence at start/end to trim
        self.running = True

        # Open camera once — stays warm the entire session
        print(f"\nStarting persistent camera on index {camera_index}...")
        self.camera = PersistentCamera(camera_index)

    def needs_camera(self, text):
        return any(kw in text.lower() for kw in VISUAL_KEYWORDS)

    # ── Gemini ────────────────────────────────────────────────────────────────
    def ask_gemini(self, question, image_bytes=None):
        try:
            parts = []
            if image_bytes:
                parts.append(types.Part.from_bytes(data=image_bytes, mime_type="image/jpeg"))
            parts.append(question)

            for model_name in ["gemini-2.5-flash", "gemini-2.5-flash-lite", "gemini-2.0-flash-lite"]:
                try:
                    print(f"   trying: {model_name}")
                    response = self.client.models.generate_content(
                        model=model_name,
                        config=types.GenerateContentConfig(system_instruction=SYSTEM_PROMPT),
                        contents=parts,
                    )
                    return response.text
                except Exception as e:
                    print(f"   {model_name} failed: {e}")
            return "Sorry, all models failed. Please try again."
        except Exception as e:
            return f"Error: {e}"

    # ── mic ───────────────────────────────────────────────────────────────────
    def listen_for_wake_word(self):
        with sr.Microphone(sample_rate=SAMPLE_RATE) as source:
            self.recognizer.adjust_for_ambient_noise(source, duration=0.3)
            try:
                audio = self.recognizer.listen(source, timeout=5, phrase_time_limit=4)
                text = self.recognizer.recognize_google(audio).lower()
                print(f"   heard: {text}")
                return any(w in text for w in WAKE_WORDS)
            except (sr.WaitTimeoutError, sr.UnknownValueError, sr.RequestError):
                return False

    def listen_for_question(self):
        speak("I'm listening.")
        with sr.Microphone(sample_rate=SAMPLE_RATE) as source:
            self.recognizer.adjust_for_ambient_noise(source, duration=0.3)
            try:
                audio = self.recognizer.listen(
                    source, timeout=LISTEN_TIMEOUT, phrase_time_limit=PHRASE_TIME_LIMIT)
                text = self.recognizer.recognize_google(audio)
                print(f"You said: \"{text}\"")
                return text
            except sr.WaitTimeoutError:
                speak("I didn't hear anything. Try again!")
            except sr.UnknownValueError:
                speak("Sorry, I couldn't understand that.")
            except sr.RequestError as e:
                speak(f"Speech service error: {e}")
            return None

    # ── main loop ─────────────────────────────────────────────────────────────
    def run(self):
        print("\n" + "="*55)
        print("  Vision is ready!")
        print("  Say 'Vision' or 'Hey Vision' to wake me up.")
        print("  Press Ctrl-C to quit.")
        print("="*55 + "\n")

        try:
            while self.running:
                print("Waiting for wake word...", end="\r")
                if not self.listen_for_wake_word():
                    continue

                print("\nWake word detected!")
                question = self.listen_for_question()
                if not question:
                    continue

                image_bytes = None
                if self.needs_camera(question):
                    print("Grabbing frame from camera...")
                    speak("Let me take a look.")
                    image_bytes = self.camera.grab()

                print("Asking Gemini...")
                answer = self.ask_gemini(question, image_bytes)
                speak(answer)

        except KeyboardInterrupt:
            print("\n\nGoodbye!")
        finally:
            self.camera.release()


# ─────────────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    print(f"Using Camera {CAMERA_INDEX}. Edit CAMERA_INDEX at top of script to change.")
    assistant = VisionAssistant(CAMERA_INDEX)
    assistant.run()
    
# Must run on python 11 for pyaudio... py -3.11 AI_Vision_Assistant.py