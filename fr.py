import cv2
import mediapipe as mp
import numpy as np
import simpleaudio as sa
import time

# ---------------- CONFIG ----------------
CAM_SRC = "https://10.140.217.200:8080/video"  # change to your IP stream if needed
SAMPLE_RATE = 44100
NOTE_DURATION = 0.8
ATTACK = 0.01
RELEASE = 0.12
WINDOW_NAME = "Air Piano"
DEBUG_WINDOW = "Camera Debug"
# ----------------------------------------

# ---------------- MediaPipe init ----------------
mp_hands = mp.solutions.hands
hands = mp_hands.Hands(
    max_num_hands=2,                 # allow two hands
    min_detection_confidence=0.5,
    min_tracking_confidence=0.3,
    model_complexity=1
)

# ---------------- Audio: generate note buffers ----------------
C4 = 261.6255653005986
semitone = lambda n: C4 * (2 ** (n / 12.0))

note_offsets = list(range(12))
note_names = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]
frequencies = [semitone(n) for n in note_offsets]

def make_tone(freq, duration=NOTE_DURATION, sr=SAMPLE_RATE):
    t = np.linspace(0, duration, int(sr * duration), False)
    tone = np.sin(2 * np.pi * freq * t)
    env = np.ones_like(tone)
    a_len = int(sr * ATTACK)
    r_len = int(sr * RELEASE)
    if a_len > 0:
        env[:a_len] = np.linspace(0.0, 1.0, a_len)
    if r_len > 0:
        env[-r_len:] = np.linspace(1.0, 0.0, r_len)
    tone = tone * env
    audio = (tone * 32767 * 0.7).astype(np.int16)
    return audio.tobytes()

note_wave_objs = [sa.WaveObject(make_tone(f), 1, 2, SAMPLE_RATE) for f in frequencies]

# ---------------- UI geometry helpers ----------------
def layout_keys(frame_w, frame_h, top_margin=40):
    left = int(frame_w * 0.06)
    right = int(frame_w * 0.94)
    width = right - left
    white_count = 7
    white_w = width / white_count
    white_h = int(frame_h * 0.35)
    top = top_margin

    white_order = [0, 2, 4, 5, 7, 9, 11]
    whites = []
    for i, sem in enumerate(white_order):
        x1 = int(left + i * white_w)
        x2 = int(left + (i + 1) * white_w)
        rect = (x1, top, x2, top + white_h)
        whites.append({"rect": rect, "semitone": sem, "i": i})

    black_w = int(white_w * 0.62)
    black_h = int(white_h * 0.62)
    blacks = []
    black_pairs = [0, 1, 3, 4, 5]
    black_semitones = [1, 3, 6, 8, 10]
    for j, left_white_idx in enumerate(black_pairs):
        left_rect = whites[left_white_idx]["rect"]
        x1_left = left_rect[0]
        x2_right = whites[left_white_idx + 1]["rect"][2]
        cx = int((x1_left + x2_right) / 2)
        bx1 = cx - black_w // 2
        bx2 = bx1 + black_w
        by1 = top
        by2 = top + black_h
        rect = (bx1, by1, bx2, by2)
        blacks.append({"rect": rect, "semitone": black_semitones[j], "i": j})

    return whites, blacks

def point_in_rect(pt, rect):
    x, y = pt
    x1, y1, x2, y2 = rect
    return (x >= x1 and x <= x2 and y >= y1 and y <= y2)

def hit_test_extended(pt, whites, blacks):
    """
    Checks black keys first but *extends* their vertical hit area to cover full white-key height.
    This prevents fingers horizontally over sharps from triggering the white key beneath.
    """
    # compute full white vertical span (top..bottom)
    white_top = whites[0]["rect"][1]
    white_bottom = whites[0]["rect"][3]

    # check blacks using extended vertical range (x-range same, y-range = full white height)
    for b in blacks:
        bx1, by1, bx2, by2 = b["rect"]
        extended_rect = (bx1, white_top, bx2, white_bottom)
        if point_in_rect(pt, extended_rect):
            return b["semitone"], 'black', b

    # otherwise, check whites normally
    for w in whites:
        if point_in_rect(pt, w["rect"]):
            return w["semitone"], 'white', w

    return None, None, None

# ---------------- Main loop ----------------
cap = cv2.VideoCapture(CAM_SRC)
ret, frame = cap.read()
if not ret:
    raise SystemExit("Cannot open camera. Change CAM_SRC to your camera or IP stream.")

H, W = frame.shape[:2]
whites, blacks = layout_keys(W, H)

pressed_state = {n: False for n in range(12)}
last_play_time = {n: 0.0 for n in range(12)}
min_note_gap = 0.12  # seconds

# fingertip indices to use for all fingers
TIP_INDICES = [4, 8, 12, 16, 20]

print("Air Piano (two hands, 5 fingers each). Press ESC to quit.")

while True:
    ret, cam = cap.read()
    if not ret:
        break

    cam = cv2.flip(cam, 1)
    background = cam.copy()
    overlay = background.copy()

    # board at top
    board_h = int(H * 0.40)
    board_w = int(W * 0.88)
    board_x = int(W * 0.06)
    board_y = 20
    cv2.rectangle(overlay, (board_x, board_y), (board_x + board_w, board_y + board_h), (245, 245, 245), -1)
    cv2.rectangle(overlay, (board_x, board_y), (board_x + board_w, board_y + board_h), (200, 200, 200), 2)

    # draw white keys
    for wkey in whites:
        x1, y1, x2, y2 = wkey["rect"]
        cv2.rectangle(overlay, (x1, y1), (x2, y2), (255, 255, 255), -1)
        cv2.rectangle(overlay, (x1, y1), (x2, y2), (200, 200, 200), 1)
        cx = int((x1 + x2) / 2)
        label = note_names[wkey["semitone"]]
        cv2.putText(overlay, label, (cx - 14, y2 - 18), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (50, 50, 50), 2)

    # draw black keys
    for bkey in blacks:
        x1, y1, x2, y2 = bkey["rect"]
        cv2.rectangle(overlay, (x1, y1), (x2, y2), (30, 30, 30), -1)
        cv2.rectangle(overlay, (x1, y1), (x2, y2), (60, 60, 60), 1)

    # Hand detection and collect all fingertip points
    rgb = cv2.cvtColor(cam, cv2.COLOR_BGR2RGB)
    results = hands.process(rgb)
    fingertip_points = []  # list of (x,y) for all finger tips detected

    if results.multi_hand_landmarks:
        for hand_idx, hand_landmarks in enumerate(results.multi_hand_landmarks):
            for tip_idx in TIP_INDICES:
                lm = hand_landmarks.landmark[tip_idx]
                fx, fy = int(lm.x * W), int(lm.y * H)
                fingertip_points.append((fx, fy))
                # draw fingertip marker on overlay
                cv2.circle(overlay, (fx, fy), 10, (0, 0, 210), -1)
                cv2.circle(overlay, (fx, fy), 14, (120, 160, 255), 1)

    # For each fingertip, test hits (blacks extended first so no fall-through)
    # We'll mark pressed_state True for semitones with active fingers
    active_semitones = set()
    for pt in fingertip_points:
        sem, kind, meta = hit_test_extended(pt, whites, blacks)
        if sem is not None:
            active_semitones.add(sem)
            # visual immediate highlight for this finger's key
            x1, y1, x2, y2 = meta["rect"]
            if kind == 'black':
                cv2.rectangle(overlay, (x1, y1), (x2, y2), (55, 55, 150), -1)
            else:
                cv2.rectangle(overlay, (x1, y1), (x2, y2), (170, 215, 245), -1)
                cv2.rectangle(overlay, (x1, y1), (x2, y2), (200, 200, 200), 1)

    # handle presses: for every semitone active now, trigger if not already pressed (debounce)
    now = time.time()
    for sem in active_semitones:
        if not pressed_state[sem] and now - last_play_time[sem] > min_note_gap:
            try:
                note_wave_objs[sem].play()
            except Exception:
                pass
            pressed_state[sem] = True
            last_play_time[sem] = now

    # release semitones that are not active currently
    for sem_idx in range(12):
        if sem_idx not in active_semitones:
            pressed_state[sem_idx] = False

    # persistent pressed overlays for semitones (stronger color)
    for sem_idx, pressed in pressed_state.items():
        if pressed:
            if sem_idx in {1, 3, 6, 8, 10}:  # black
                for b in blacks:
                    if b["semitone"] == sem_idx:
                        x1, y1, x2, y2 = b["rect"]
                        cv2.rectangle(overlay, (x1, y1), (x2, y2), (40, 40, 160), -1)
            else:
                for w in whites:
                    if w["semitone"] == sem_idx:
                        x1, y1, x2, y2 = w["rect"]
                        cv2.rectangle(overlay, (x1, y1), (x2, y2), (180, 230, 255), -1)

    # title
    cv2.putText(overlay, "Air Piano — 2 hands, all fingertips (sharps take precedence)", (20, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (40, 40, 40), 2)

    # blend overlay with camera background
    alpha_ui = 0.9
    frame_out = cv2.addWeighted(overlay, alpha_ui, background, 1 - alpha_ui, 0)

    cv2.imshow(WINDOW_NAME, frame_out)
    cv2.imshow(DEBUG_WINDOW, cam)

    key = cv2.waitKey(1) & 0xFF
    if key == 27:
        break

cap.release()
cv2.destroyAllWindows()

