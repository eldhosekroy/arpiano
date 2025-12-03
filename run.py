CAM_SRC = "https://10.140.217.200:8080/video"  # change to your IP stream or camera index if needed

import cv2
import mediapipe as mp
import numpy as np
import simpleaudio as sa
import time

# -----------------------
# Configuration
# -----------------------
SAMPLE_RATE = 44100
DURATION = 0.35           # seconds for each note
VOLUME = 0.35             # 0.0 .. 1.0
MIN_TRIGGER_SEP = 0.18    # min seconds between retriggers for same note
EMA_ALPHA = 0.45          # smoothing for fingertip x (0..1) — higher = less smoothing

# If True -> only detect the first hand found and ignore any other hands
SINGLE_HAND_ONLY = True

# Visual/key area config
INSTR_BAR_HEIGHT = 36     # top instruction bar height
KEY_AREA_HEIGHT = 250     # height of the white keys band under the instruction bar
KEY_FILL_COLOR = (255, 255, 255)
KEY_LINE_COLOR = (30, 30, 30)
KEY_HIGHLIGHT_COLOR = (200, 230, 255)  # light blue when active
KEY_LABEL_COLOR = (30, 30, 30)

# Frequencies for C major scale (C4 -> C5)
NOTES = [
    261.63,  # C4 (Sa)
    293.66,  # D4 (Re)
    329.63,  # E4 (Ga)
    349.23,  # F4 (Ma)
    392.00,  # G4 (Pa)
    440.00,  # A4 (Dha)
    493.88,  # B4 (Ni)
    523.25,  # C5 (Sa)
]
NOTE_LABELS = ["Sa", "Re", "Ga", "Ma", "Pa", "Dha", "Ni", "Sa'"]

# -----------------------
# Utility: generate sine wave bytes
# -----------------------
def make_sine_wave(frequency, duration=DURATION, sample_rate=SAMPLE_RATE, volume=VOLUME):
    t = np.linspace(0, duration, int(sample_rate * duration), False)
    wave = np.sin(frequency * t * 2 * np.pi)
    audio = (wave * (32767 * volume)).astype(np.int16)
    return audio.tobytes()

# Pre-generate audio WaveObjects so play() is cheap
NOTE_WAV_BYTES = [make_sine_wave(f) for f in NOTES]
NOTE_WAVEOBJECTS = []
for b in NOTE_WAV_BYTES:
    try:
        NOTE_WAVEOBJECTS.append(sa.WaveObject(b, 1, 2, SAMPLE_RATE))
    except Exception:
        NOTE_WAVEOBJECTS.append(None)

# -----------------------
# MediaPipe setup
# -----------------------
mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils
hands_detector = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=2,  # still allow detector to find two but we will only use the first
    min_detection_confidence=0.6,
    min_tracking_confidence=0.6
)

# -----------------------
# State for debounce & smoothing (single-hand)
# -----------------------
single_state = {
    'ema_x': None,
    'last_note_time': {},   # per-note last trigger time
    'last_seen': 0.0,
    'last_note': None
}

# Helper: map normalized x (0..1) to note index 0..7
def x_to_note_index(x_norm):
    x = min(max(x_norm, 0.0), 0.999)
    zone = int(x * len(NOTES))
    if zone >= len(NOTES):
        zone = len(NOTES) - 1
    return zone

# Helper: check if index finger is extended
def is_index_extended(landmarks):
    tip_y = landmarks[8].y
    pip_y = landmarks[6].y
    return tip_y < pip_y - 0.01

# Trigger note with debounce
def trigger_note_single(note_idx):
    now = time.time()
    last_time = single_state['last_note_time'].get(note_idx, 0)
    if (now - last_time) < MIN_TRIGGER_SEP:
        return
    single_state['last_note_time'][note_idx] = now
    single_state['last_note'] = note_idx
    try:
        wave_obj = NOTE_WAVEOBJECTS[note_idx]
        if wave_obj is not None:
            wave_obj.play()
    except Exception as e:
        print("Audio play error:", e)

# -----------------------
# OpenCV loop
# -----------------------
cap = cv2.VideoCapture(CAM_SRC)
if not cap.isOpened():
    # fallback to local camera
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        raise RuntimeError("Could not open webcam or stream. Check CAM_SRC.")

frame_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 640)
frame_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 360)

print("Starting single-finger mode with keys — press 'q' to quit. Press 'd' to toggle debug landmarks.")

debug_draw = False
last_cleanup = time.time()

while True:
    ret, frame = cap.read()
    if not ret or frame is None:
        break
    frame = cv2.flip(frame, 1)   # mirror so user's left/right matches screen
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = hands_detector.process(rgb)

    # Recompute dims (in case stream/res changed)
    frame_h, frame_w = frame.shape[:2]

    # top instruction bar
    cv2.rectangle(frame, (0, 0), (frame_w, INSTR_BAR_HEIGHT), (0, 0, 0), -1)
    cv2.putText(frame, "Move index finger left→right to play Sa Re Ga Ma Pa Dha Ni Sa", (8, 22),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)

    # Draw white keys area (below instruction bar)
    key_y0 = INSTR_BAR_HEIGHT
    key_y1 = min(INSTR_BAR_HEIGHT + KEY_AREA_HEIGHT, frame_h - 100)  # ensure keys don't overlap bottom labels
    key_h = key_y1 - key_y0
    key_w = frame_w // len(NOTES)

    # Draw keys: fill white + separator lines
    for i in range(len(NOTES)):
        x0 = i * key_w
        x1 = (i + 1) * key_w if i < len(NOTES) - 1 else frame_w
        # default fill
        cv2.rectangle(frame, (x0, key_y0), (x1, key_y1), KEY_FILL_COLOR, -1)
        # outline
        cv2.rectangle(frame, (x0, key_y0), (x1, key_y1), KEY_LINE_COLOR, 1)

    # draw thin separators (overrides outline to be crisp)
    for i in range(1, len(NOTES)):
        x = int(frame_w * (i / len(NOTES)))
        cv2.line(frame, (x, key_y0), (x, key_y1), KEY_LINE_COLOR, 2)

    now = time.time()
    # cleanup if no activity for long
    if now - last_cleanup > 2.0:
        if now - single_state.get('last_seen', 0) > 2.5:
            single_state['ema_x'] = None
            single_state['last_note'] = None
            single_state['last_note_time'].clear()
        last_cleanup = now

    active_key = None  # highlighted key index (if any)

    # Process only first detected hand (if any)
    if results.multi_hand_landmarks:
        hand_landmarks = results.multi_hand_landmarks[0]  # <-- only first hand
        # fingertip normalized
        tip = hand_landmarks.landmark[8]
        tip_px = (int(tip.x * frame_w), int(tip.y * frame_h))

        # maintain EMA of x to reduce boundary jitter
        if single_state['ema_x'] is None:
            single_state['ema_x'] = tip.x
        else:
            single_state['ema_x'] = EMA_ALPHA * tip.x + (1 - EMA_ALPHA) * single_state['ema_x']
        single_state['last_seen'] = now

        # draw fingertip (on top of keys)
        cv2.circle(frame, tip_px, 10, (0, 180, 255), -1)
        cv2.circle(frame, tip_px, 12, (255, 255, 255), 2)

        extended = is_index_extended(hand_landmarks.landmark)
        # determine if fingertip is inside key vertical band
        if key_y0 <= tip_px[1] <= key_y1 and extended:
            # compute which key (use EMA x)
            key_idx = x_to_note_index(single_state['ema_x'])
            active_key = key_idx
            # highlight key rectangle
            x0 = key_idx * key_w
            x1 = (key_idx + 1) * key_w if key_idx < len(NOTES) - 1 else frame_w
            cv2.rectangle(frame, (x0, key_y0), (x1, key_y1), KEY_HIGHLIGHT_COLOR, -1)
            # redraw separator lines on top of highlight
            for i in range(1, len(NOTES)):
                x = int(frame_w * (i / len(NOTES)))
                cv2.line(frame, (x, key_y0), (x, key_y1), KEY_LINE_COLOR, 2)
            # label on key
            cv2.putText(frame, NOTE_LABELS[key_idx], (x0 + 8, key_y0 + key_h//2 + 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.9, KEY_LABEL_COLOR, 2, cv2.LINE_AA)
            # trigger note only when finger is in the key area and extended
            trigger_note_single(key_idx)
        else:
            # when finger is above/below keys or not extended, show hint near fingertip
            if extended:
                cv2.putText(frame, "Move down onto keys to play", (tip_px[0]-80, tip_px[1]-30),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (240,240,240), 1, cv2.LINE_AA)
            single_state['last_note'] = None

        if debug_draw:
            mp_drawing.draw_landmarks(frame, hand_landmarks, mp_hands.HAND_CONNECTIONS)

    # bottom zone labels (below everything)
    for i, lbl in enumerate(NOTE_LABELS):
        x = int((i + 0.5) * frame_w / len(NOTES))
        cv2.putText(frame, lbl, (x - 20, frame_h - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (230, 230, 230), 1, cv2.LINE_AA)

    # Optionally overlay which key is active (top-right)
    if active_key is not None:
        cv2.putText(frame, f"Key: {NOTE_LABELS[active_key]}", (frame_w - 160, 22),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (220, 220, 220), 1, cv2.LINE_AA)

    cv2.imshow("Finger Scale - Single Finger Keys (press q to quit)", frame)
    key = cv2.waitKey(1) & 0xFF
    if key == ord('q'):
        break
    elif key == ord('d'):
        debug_draw = not debug_draw

cap.release()
cv2.destroyAllWindows()

