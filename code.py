# gaze_2d_calibrated.py - FULL 2D EYE CONTROL
import cv2
import mediapipe as mp
import numpy as np
import pyttsx3
import time

# ========================================
# 1. INITIALIZE
# ========================================
engine = pyttsx3.init()
engine.setProperty('rate', 130)

mp_face_mesh = mp.solutions.face_mesh
face_mesh = mp_face_mesh.FaceMesh(
    max_num_faces=1,
    refine_landmarks=True,
    min_detection_confidence=0.7,
    min_tracking_confidence=0.7
)

# ========================================
# 2. CALIBRATION
# ========================================
calib_points = [
    ("TOP-LEFT",     200, 150),
    ("TOP-RIGHT",   1080, 150),
    ("BOTTOM-LEFT",  200, 570),
    ("BOTTOM-RIGHT",1080, 570)
]
calib_data = {}
current_idx = 0
calibrating = True

# Main text
main_text = "Look at HELLO. Then WORLD. Then TEST. Eyes only — head still!"
main_words = main_text.split()
main_boxes = []

# ========================================
# 3. LANDMARKS
# ========================================
LEFT_EYE = [33, 133]
RIGHT_EYE = [362, 263]
IRIS_LEFT = 468
IRIS_RIGHT = 473

# ========================================
# 4. STATE
# ========================================
prev_gaze = None
alpha = 0.7
last_spoken = ""
fixation_start = 0
fixation_threshold = 1.2

# ========================================
# 5. WEBCAM
# ========================================
cap = cv2.VideoCapture(0)
cap.set(3, 1280)
cap.set(4, 720)

# ========================================
# 6. GAZE RATIO (X and Y)
# ========================================
def get_gaze_ratio_2d(eye_points, iris_center, frame):
    eye_region = np.array([(lm.x * frame.shape[1], lm.y * frame.shape[0]) for lm in eye_points])
    iris = np.array([iris_center.x * frame.shape[1], iris_center.y * frame.shape[0]])
    eye_center = np.mean(eye_region, axis=0)
    gaze_vec = iris - eye_center
    eye_width = np.linalg.norm(eye_region[0] - eye_region[1])
    eye_height = np.linalg.norm(eye_region[0] - eye_region[2]) if len(eye_region) > 2 else eye_width
    ratio_x = gaze_vec[0] / (eye_width / 2)
    ratio_y = gaze_vec[1] / (eye_height / 2)
    return np.clip(ratio_x, -1, 1), np.clip(ratio_y, -1, 1)

# ========================================
# 7. BUILD MAIN LAYOUT
# ========================================
def build_main_layout(w, h):
    global main_boxes
    main_boxes = []
    x = 100
    y = h - 200
    font_scale = 1.8
    thickness = 3
    for word in main_words:
        (tw, th), _ = cv2.getTextSize(word, cv2.FONT_HERSHEY_SIMPLEX, font_scale, thickness)
        if x + tw > w - 100:
            x = 100
            y += 80
        main_boxes.append((word, x, y, tw, th))
        x += tw + 40

# ========================================
# 8. MAIN LOOP
# ========================================
print("2D CALIBRATION: Look at each corner → press SPACE")

while True:
    ret, frame = cap.read()
    if not ret: break
    frame = cv2.flip(frame, 1)
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = face_mesh.process(rgb)
    h, w, _ = frame.shape

    overlay = frame.copy()

    if calibrating:
        name, tx, ty = calib_points[current_idx]
        cv2.circle(overlay, (tx, ty), 40, (0, 255, 0), -1)
        cv2.putText(overlay, name, (tx - 100, ty - 60), cv2.FONT_HERSHEY_SIMPLEX, 1, (0,255,0), 3)
        cv2.putText(overlay, "Look here → Press SPACE", (50, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0,0,255), 2)

        if results.multi_face_landmarks:
            lm = results.multi_face_landmarks[0]
            left_eye = [lm.landmark[i] for i in LEFT_EYE]
            right_eye = [lm.landmark[i] for i in RIGHT_EYE]
            iris_l = lm.landmark[IRIS_LEFT]
            iris_r = lm.landmark[IRIS_RIGHT]

            rx_l, ry_l = get_gaze_ratio_2d(left_eye, iris_l, frame)
            rx_r, ry_r = get_gaze_ratio_2d(right_eye, iris_r, frame)
            ratio_x = (rx_l + rx_r) / 2
            ratio_y = (ry_l + ry_r) / 2

            # Draw iris
            cv2.circle(overlay, (int(iris_l.x * w), int(iris_l.y * h)), 8, (255, 0, 0), -1)
            cv2.circle(overlay, (int(iris_r.x * w), int(iris_r.y * h)), 8, (255, 0, 0), -1)

            if cv2.waitKey(1) == 32:  # SPACE
                calib_data[name] = (ratio_x, ratio_y)
                current_idx += 1
                print(f"{name} calibrated: {ratio_x:.2f}, {ratio_y:.2f}")
                if current_idx >= len(calib_points):
                    calibrating = False
                    build_main_layout(w, h)
                    print("CALIBRATION COMPLETE! Now use eyes only.")

    else:
        # NORMAL MODE
        build_main_layout(w, h)
        for word, x, y, tw, th in main_boxes:
            cv2.putText(overlay, word, (x, y + th), cv2.FONT_HERSHEY_SIMPLEX, 1.8,
                        (50, 50, 50), 3, cv2.LINE_AA)

        if results.multi_face_landmarks and len(calib_data) == 4:
            lm = results.multi_face_landmarks[0]
            left_eye = [lm.landmark[i] for i in LEFT_EYE]
            right_eye = [lm.landmark[i] for i in RIGHT_EYE]
            iris_l = lm.landmark[IRIS_LEFT]
            iris_r = lm.landmark[IRIS_RIGHT]

            rx_l, ry_l = get_gaze_ratio_2d(left_eye, iris_l, frame)
            rx_r, ry_r = get_gaze_ratio_2d(right_eye, iris_r, frame)
            raw_x = (rx_l + rx_r) / 2
            raw_y = (ry_l + ry_r) / 2

            # INTERPOLATE USING 4 CALIBRATION POINTS
            tl_x, tl_y = calib_data["TOP-LEFT"]
            tr_x, tr_y = calib_data["TOP-RIGHT"]
            bl_x, bl_y = calib_data["BOTTOM-LEFT"]
            br_x, br_y = calib_data["BOTTOM-RIGHT"]

            # Bilinear interpolation
            x_norm = (raw_x - tl_x) / (tr_x - tl_x) if tr_x != tl_x else 0.5
            y_norm = (raw_y - tl_y) / (bl_y - tl_y) if bl_y != tl_y else 0.5
            x_norm = np.clip(x_norm, 0, 1)
            y_norm = np.clip(y_norm, 0, 1)

            gaze_x = int(100 + x_norm * (w - 200))
            gaze_y = int(100 + y_norm * (h - 200))

            if prev_gaze:
                gaze_x = int(alpha * prev_gaze[0] + (1 - alpha) * gaze_x)
                gaze_y = int(alpha * prev_gaze[1] + (1 - alpha) * gaze_y)
            prev_gaze = (gaze_x, gaze_y)

            # Draw gaze
            cv2.circle(overlay, (gaze_x, gaze_y), 35, (0, 255, 255), -1)
            cv2.circle(overlay, (gaze_x, gaze_y), 35, (0, 0, 0), 5)

            # Word selection
            for word, wx, wy, ww, wh in main_boxes:
                if wx <= gaze_x <= wx + ww and wy <= gaze_y <= wy + wh + 20:
                    cv2.rectangle(overlay, (wx, wy), (wx + ww, wy + wh + 20), (50, 205, 50), -1)
                    cv2.putText(overlay, word, (wx, wy + wh), cv2.FONT_HERSHEY_SIMPLEX, 1.8,
                                (255, 255, 255), 4)
                    if word != last_spoken:
                        fixation_start = time.time()
                    elif time.time() - fixation_start > fixation_threshold:
                        engine.say(word)
                        engine.runAndWait()
                        last_spoken = word
                        fixation_start = time.time()
                    break
            else:
                last_spoken = ""
                fixation_start = 0

        cv2.putText(overlay, "CALIBRATED! Use eyes only.", (50, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0,255,0), 2)

    cv2.imshow("2D HEAD-FREE GAZE - Eyes Only", overlay)
    if cv2.waitKey(1) == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
engine.stop()
