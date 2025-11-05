#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Dual-Hand Gesture Recognition — Word Builder + Reliable Continuous Speech
------------------------------------------------------------------------
- Detects gestures at intervals (CAPTURE_INTERVAL).
- Uses "space" gesture (label "space") to separate words.
- Finalizes a word when no hands are seen for WORD_TIMEOUT seconds.
- Speaks every finalized word (non-blocking).
- Robust handling of model outputs (scalar or vector).
"""

import cv2 as cv
import mediapipe as mp
import numpy as np
import csv
import time
import threading
import pyttsx3
from collections import deque
from utils import CvFpsCalc
from model import KeyPointClassifier

# --- Configuration ---
USE_LSTM = False
LSTM_SEQUENCE_LENGTH = 30
CAPTURE_INTERVAL = 2      # seconds between gesture captures
WORD_TIMEOUT = 4          # seconds of idle to finalize and speak word
SPEECH_REPEAT_GAP = 1.0   # seconds: minimal gap to avoid immediate duplicate speaks

# --- TTS setup (pyttsx3) ---
tts_engine = pyttsx3.init()
tts_engine.setProperty("rate", 170)
tts_engine.setProperty("volume", 1.0)

def speak_text_async(text: str):
    """Speak text on a background thread so main loop doesn't block."""
    if not text or not text.strip():
        return

    def _speak(t):
        try:
            tts_engine.say(t)
            tts_engine.runAndWait()
        except Exception as e:
            print(f"[TTS ERROR] {e}")

    thr = threading.Thread(target=_speak, args=(text,), daemon=True)
    thr.start()
    print(f"🗣️ Speaking (async): {text}")


def safe_get_label_from_pred(pred, labels):
    """
    pred may be:
      - numpy array of probabilities/logits -> return argmax and confidence
      - scalar index (int) -> return that index and confidence 1.0
      - other -> return (-1, 0.0)
    """
    try:
        arr = np.squeeze(pred)
        if np.isscalar(arr):
            idx = int(arr)
            return idx, 1.0
        arr = np.asarray(arr, dtype=float)
        idx = int(np.argmax(arr))
        conf = float(np.max(arr))
        return idx, conf
    except Exception:
        return -1, 0.0


def calc_landmark_list(image, landmarks):
    h, w = image.shape[:2]
    return [[min(int(lm.x * w), w - 1), min(int(lm.y * h), h - 1)] for lm in landmarks.landmark]


def pre_process_landmark(landmark_list):
    temp = np.array(landmark_list, dtype=np.float32)
    base = temp[0]
    temp -= base
    temp = temp.flatten()
    max_val = np.max(np.abs(temp))
    if max_val != 0:
        temp /= max_val
    return temp.tolist()


def draw_text_box(frame, text, org):
    font = cv.FONT_HERSHEY_SIMPLEX
    scale = 1.0
    thickness = 2
    (text_w, text_h), _ = cv.getTextSize(text, font, scale, thickness)
    x, y = org
    pad = 10
    # Ensure box stays inside frame
    x = max(5, x)
    y = min(frame.shape[0] - 5, y)
    cv.rectangle(frame, (x - pad, y - text_h - pad),
                 (x + text_w + pad, y + pad), (0, 0, 0), -1)
    cv.putText(frame, text, (x, y),
               font, scale, (255, 255, 255), thickness, cv.LINE_AA)


def run_gesture_word_builder(camera_index: int = 0):
    print("🚀 Dual-Hand Gesture Word Builder Started")

    # Camera
    cap = cv.VideoCapture(camera_index, cv.CAP_DSHOW)
    cap.set(cv.CAP_PROP_FRAME_WIDTH, 960)
    cap.set(cv.CAP_PROP_FRAME_HEIGHT, 540)
    if not cap.isOpened():
        print(f"❌ ERROR: Cannot open camera index {camera_index}.")
        return
    print(f"✅ Camera {camera_index} opened successfully!")

    # Mediapipe
    mp_hands = mp.solutions.hands
    hands = mp_hands.Hands(static_image_mode=False,
                           max_num_hands=2,
                           min_detection_confidence=0.7,
                           min_tracking_confidence=0.5)
    mp_draw = mp.solutions.drawing_utils

    # Classifier + labels
    classifier = KeyPointClassifier("model/keypoint_classifier/keypoint_classifier.tflite")
    with open("model/keypoint_classifier/keypoint_classifier_label.csv", encoding="utf-8-sig") as f:
        labels = [row[0] for row in csv.reader(f)]

    # runtime variables
    last_hand_time = time.time()
    last_capture_time = 0.0
    word_buffer = []
    current_display_word = ""
    cvFpsCalc = CvFpsCalc(buffer_len=10)
    last_spoken_word = ""         # last word that was spoken
    last_spoken_time = 0.0        # timestamp of last spoken to avoid immediate duplicates

    print("✅ Ready to detect gestures... (Press 'Q' or ESC to quit)")

    try:
        while True:
            fps = cvFpsCalc.get()
            ret, frame = cap.read()
            if not ret:
                print("⚠️ Frame not received, retrying...")
                time.sleep(0.05)
                continue

            frame = cv.flip(frame, 1)
            rgb = cv.cvtColor(frame, cv.COLOR_BGR2RGB)
            results = hands.process(rgb)
            current_time = time.time()
            hands_detected = results.multi_hand_landmarks is not None

            if hands_detected:
                last_hand_time = current_time
                # iterate through detected hands
                for hand_landmarks in results.multi_hand_landmarks:
                    lm_list = calc_landmark_list(frame, hand_landmarks)
                    pre = pre_process_landmark(lm_list)

                    pred = classifier(pre)  # classifier may return vector or scalar
                    gesture_id, confidence = safe_get_label_from_pred(pred, labels)
                    label_text = labels[gesture_id] if 0 <= gesture_id < len(labels) else "Unknown"

                    # Draw landmarks and bounding box + label
                    mp_draw.draw_landmarks(frame, hand_landmarks, mp_hands.HAND_CONNECTIONS)
                    x_coords = [p[0] for p in lm_list]
                    y_coords = [p[1] for p in lm_list]
                    x_min, x_max = min(x_coords), max(x_coords)
                    y_min, y_max = min(y_coords), max(y_coords)
                    cv.rectangle(frame, (x_min - 10, y_min - 10),
                                 (x_max + 10, y_max + 10), (0, 255, 0), 2)
                    display_text = "[SPACE]" if label_text.lower() == "space" else label_text
                    cv.putText(frame, f"{display_text} {confidence:.2f}", (x_min, y_min - 20),
                               cv.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2, cv.LINE_AA)

                    # record letter every CAPTURE_INTERVAL
                    if (current_time - last_capture_time) >= CAPTURE_INTERVAL and label_text != "Unknown":
                        if label_text.lower() == "space":
                            if not word_buffer or word_buffer[-1] != " ":
                                word_buffer.append(" ")
                                print("⬜ Added space (gesture)")
                        else:
                            word_buffer.append(label_text)
                            print(f"✋ Added letter: {label_text}")

                        current_display_word = "".join(word_buffer)
                        last_capture_time = current_time

            # Idle detection -> finalize word
            idle_time = current_time - last_hand_time
            if idle_time >= WORD_TIMEOUT and len(word_buffer) > 0:
                final_word = "".join(word_buffer).strip()
                if final_word:
                    # Avoid immediate duplicate speaks within SPEECH_REPEAT_GAP seconds
                    if final_word != last_spoken_word or (current_time - last_spoken_time) > SPEECH_REPEAT_GAP:
                        print(f"\n✅ Final Word: {final_word}\n")
                        speak_text_async(final_word)
                        last_spoken_word = final_word
                        last_spoken_time = current_time
                # clear buffers for next word
                word_buffer.clear()
                current_display_word = ""
                # don't block the loop with sleep

            # overlay current word
            if current_display_word:
                draw_text_box(frame, current_display_word, (20, frame.shape[0] - 50))

            # fps overlay
            cv.putText(frame, f"FPS: {fps}", (10, 30), cv.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

            cv.imshow("🖐 Dual-Hand Gesture Recognition", frame)

            key = cv.waitKey(1) & 0xFF
            if key == 27 or key == ord('q'):
                print("👋 Exiting gracefully...")
                break

    except KeyboardInterrupt:
        print("Interrupted by user")

    finally:
        cap.release()
        cv.destroyAllWindows()
        print("🛑 Stopped gesture detection.")

if __name__ == "__main__":
    run_gesture_word_builder(camera_index=0)
